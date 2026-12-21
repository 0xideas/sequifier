"""Authored and resolved model interface schemas shared by execution and training."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from functools import cached_property
from typing import Any, Literal, Optional

from pydantic import (
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)

from sequifier.config.column_names import validate_column_names
from sequifier.config.components import (
    BackboneComponentConfig,
    BranchDecodingConfig,
    CategoricalHashingConfig,
    DecoderComponentConfig,
    FeatureLayoutRegistryModel,
    ImageEncoderConfig,
    IngestionComponentConfig,
    JointTargetsConfig,
    horizontal_length,
)
from sequifier.config.identifiers import identifier as _identifier
from sequifier.config.image_config import image_views, ingestion_leaves
from sequifier.config.metadata import (
    DatasetMetadata,
    FeatureMetadata,
    FeatureSelection,
    RawInputMetadata,
    TensorPayloadKind,
)
from sequifier.config.naming import ConfigModel
from sequifier.config.policy_config import PolicyBinding
from sequifier.config.prediction_config import PredictionDistributionConfig
from sequifier.diagnostics import InputError, brief
from sequifier.helpers import ModelWindowView, StoredWindowLayout, resolve_window_view
from sequifier.special_tokens import SPECIAL_TOKEN_NAMES
from sequifier.typechecking import beartype

GenerationInput = Literal["prediction", "hold_last", "observed_history"]
PredictionLink = Literal["log", "logit", "signed_logit"]


def validate_generation_inputs(
    inputs: Collection[str],
    targets: Collection[str],
    behaviors: Mapping[str, GenerationInput],
) -> None:
    missing = {
        name
        for name in inputs
        if behaviors.get(name, "prediction") == "prediction" and name not in targets
    }
    if missing:
        raise InputError(
            f"Prediction feedback requires matching targets. Missing targets: {brief(sorted(missing))}. "
            "Set hold_last or observed_history for observed inputs."
        )


@beartype
def _unique_columns(value: list[str], usage: str) -> list[str]:
    if len(value) != len(set(value)):
        raise ValueError(f"{usage} cannot contain duplicate columns.")
    return value


class StaticConditioningConfig(ConfigModel):
    columns: list[str] = Field(min_length=1)
    total_embedding_dim: int | None = Field(default=None, gt=0)
    feature_embedding_dims: dict[str, int] | None = None

    @field_validator("columns")
    @classmethod
    def validate_columns(cls, columns: list[str]) -> list[str]:
        validate_column_names(columns, "static_conditioning.columns")
        return _unique_columns(columns, "static_conditioning.columns")

    @model_validator(mode="after")
    def validate_embedding_dims(self):
        dims = self.feature_embedding_dims
        if dims is None:
            return self
        if set(dims) != set(self.columns):
            raise ValueError(
                "static_conditioning.feature_embedding_dims must name "
                "exactly the configured static columns"
            )
        if any(dim <= 0 for dim in dims.values()):
            raise ValueError("Static feature embedding dimensions must be positive")
        if (
            self.total_embedding_dim is not None
            and sum(dims.values()) != self.total_embedding_dim
        ):
            raise ValueError(
                "Static feature embedding dimensions must sum to total_embedding_dim"
            )
        return self


class ModelInterfaceSpecModel(ConfigModel):
    """Architecture and selected-column contract for one named model route."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    input_columns: list[str] = Field(default_factory=list)
    generation_inputs: dict[str, GenerationInput] = Field(default_factory=dict)
    prediction_distributions: dict[str, PredictionDistributionConfig] = Field(
        default_factory=dict
    )
    static_conditioning: StaticConditioningConfig | None = None
    preconditioning_image_encoder: ImageEncoderConfig | None = None
    target_columns: list[str] = Field(..., min_length=1)
    categorical_hashing: dict[str, CategoricalHashingConfig] = Field(
        default_factory=dict
    )
    categorical_decoder_special_tokens: dict[
        str, list[Literal["unknown", "other", "mask"]]
    ] = Field(default_factory=dict)
    feature_layout: Optional[FeatureLayoutRegistryModel] = None
    ingestion: IngestionComponentConfig
    decoder: DecoderComponentConfig

    @property
    def tokens_per_item(self) -> int:
        return len(self.ingestion.groups) if self.ingestion.type == "horizontal" else 1

    @property
    def decoder_support_tokens(self) -> int:
        groups = self.tokens_per_item if self.decoder.support_groups == "all" else 1
        return self.decoder.support_length * groups

    def backbone_length(self, context_length: int, bert: bool) -> int:
        prefix = (
            self.static_conditioning is not None
            or self.preconditioning_image_encoder is not None
        )
        return horizontal_length(context_length, self.tokens_per_item, bert) + int(
            prefix
        )

    def validate_backbone_capacity(
        self, context_length: int, bert: bool, max_context_length: int
    ) -> None:
        required = self.backbone_length(context_length, bert)
        if required > max_context_length:
            raise ValueError(
                f"Input context and prediction prefix require {required} tokens "
                f"including any static prefix, exceeding backbone max_context_length "
                f"({max_context_length})"
            )

    @property
    def decoder_branches(
        self,
    ) -> Mapping[str, BranchDecodingConfig | JointTargetsConfig]:
        if self.decoder.type == "composite":
            return self.decoder.branches
        return {"default": self.decoder}

    @property
    def static_target_columns(self) -> list[str]:
        return [
            name
            for branch in self.decoder_branches.values()
            if branch.type == "static_readout"
            for name in (branch.target_columns or self.target_columns)
        ]

    @property
    def feature_selection(self) -> FeatureSelection:
        return FeatureSelection(
            self.input_columns,
            self.target_columns,
            (self.static_conditioning.columns if self.static_conditioning else [])
            + self.static_target_columns,
            image_views(self.ingestion),
            self.preconditioning_image_encoder is not None,
        )

    @field_validator("input_columns", "target_columns")
    @classmethod
    @beartype
    def validate_columns(cls, value: list[str], info):
        validate_column_names(
            value,
            info.field_name,
            allowed=("__policy_return", "__policy_previous_action")
            if info.field_name == "input_columns"
            else (),
        )
        if any(
            column.startswith("__image:")
            or column.startswith("__image_mask:")
            or column == "__preconditioning_image"
            for column in value
        ):
            raise ValueError("Image tensor key prefixes are reserved")
        return _unique_columns(value, info.field_name)

    @field_validator("categorical_decoder_special_tokens")
    @classmethod
    @beartype
    def validate_decoder_tokens(cls, value):
        if any(len(tokens) != len(set(tokens)) for tokens in value.values()):
            raise ValueError(
                "categorical_decoder_special_tokens cannot contain duplicate tokens"
            )
        return {
            column: [name for name in SPECIAL_TOKEN_NAMES if name in tokens]
            for column, tokens in value.items()
        }

    @model_validator(mode="after")
    @beartype
    def validate_interface_contract(self):
        if self.prediction_distributions.keys() - set(self.target_columns):
            raise ValueError("prediction_distributions must name model targets")
        input_columns = set(self.input_columns)
        views = image_views(self.ingestion)
        if unknown := self.generation_inputs.keys() - (input_columns | views):
            raise InputError(f"Unknown generation_inputs: {brief(sorted(unknown))}")
        if self.generation_inputs.keys() & input_columns & views:
            raise ValueError(
                "generation_inputs names must distinguish image views and columns"
            )
        for name, behavior in self.generation_inputs.items():
            if behavior == "prediction" and name not in self.target_columns:
                raise ValueError(
                    f"{name}: prediction feedback requires a matching target"
                )
        if image_targets := set(self.target_columns) & views:
            raise InputError(
                f"Image views cannot be target columns: {brief(sorted(image_targets))}"
            )
        if self.static_conditioning is not None:
            static_columns = set(self.static_conditioning.columns)
            if any(
                column.startswith("__image:")
                or column.startswith("__image_mask:")
                or column == "__preconditioning_image"
                for column in static_columns
            ):
                raise ValueError("Image tensor key prefixes are reserved")
            if static_columns & (input_columns | set(self.target_columns)):
                raise ValueError(
                    "Static conditioning columns must be separate from temporal "
                    "inputs and targets"
                )
        if set(self.static_target_columns).intersection(input_columns):
            raise ValueError("Static targets cannot also be temporal inputs")
        auxiliary_columns = set(self.ingestion.auxiliary_input_columns)
        if missing := auxiliary_columns - input_columns:
            raise InputError(
                "ingestion.auxiliary_input_columns references unknown input "
                f"columns: {brief(sorted(missing))}"
            )
        if self.feature_layout is not None:
            image_cells = {
                name
                for leaf in ingestion_leaves(self.ingestion)
                if leaf.type == "structured"
                for name in leaf.image_cells
            }
            if image_cells & (input_columns | set(self.target_columns)):
                raise ValueError(
                    "Structured image cell names must differ from tabular columns"
                )
            for layout_name, layout in self.feature_layout.items():
                if missing := set(layout.columns) - input_columns - image_cells:
                    raise InputError(
                        f"feature_layout {layout_name!r} references unknown "
                        f"columns outside input_columns: {brief(sorted(missing))}"
                    )
        for branch_name, branch in self.decoder_branches.items():
            if branch.type != "autoregressive_transformer":
                continue
            nonfinal_hashed_targets = [
                target
                for target in branch.target_columns[:-1]
                if target in self.categorical_hashing
            ]
            if nonfinal_hashed_targets:
                raise ValueError(
                    "Hashed targets must be last in their autoregressive_transformer "
                    f"decoder branch; branch {branch_name!r} has non-final hashed "
                    f"targets {nonfinal_hashed_targets!r}."
                )
        return self


class ModelSpecModel(ConfigModel):
    """One shared backbone and one or more named interfaces."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    backbone: BackboneComponentConfig
    interfaces: dict[str, ModelInterfaceSpecModel] = Field(..., min_length=1)

    @field_validator("interfaces")
    @classmethod
    @beartype
    def validate_interface_names(cls, value):
        for name in value:
            _identifier(name, "Model interface name")
        return value


class ResolvedInterfaceStorage(RawInputMetadata):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    tensor_payload_kind: TensorPayloadKind
    tensor_payload_version: int = Field(strict=True)
    split_names: list[str] = Field(default_factory=list)
    split_paths: list[str] = Field(default_factory=list)
    mask_exempt_columns: list[str] = Field(default_factory=list)
    arrival_action_columns: list[str] = Field(default_factory=list)
    prediction_aligned_splits: list[int] = Field(default_factory=list)
    prediction_alignment_steps: int = 1
    window_lengths: Optional[list[int]] = None
    prediction_length: Optional[int] = None
    target_offset: Optional[int] = None
    static_features_path: str | None = None
    storage_layout: StoredWindowLayout

    @model_serializer(mode="wrap")
    def serialize_storage(self, handler):
        # Keep resume settings unchanged for datasets without recorded feedback.
        values = handler(self)
        if not self.mask_exempt_columns:
            values.pop("mask_exempt_columns", None)
        if not self.arrival_action_columns:
            values.pop("arrival_action_columns", None)
        return values

    def validate_view(self, view: ModelWindowView) -> None:
        layout = self.storage_layout
        if view.objective == "policy" and layout.max_target_offset == 0:
            # History-only storage supplies policy inputs. The episode supplies
            # the arrival label separately.
            if view.context_length > layout.window_length:
                raise ValueError("Policy history exceeds the stored window length")
        else:
            resolve_window_view(layout, view)

    def portable(self, project):
        from sequifier.planning.settings import portable_settings

        paths = self.model_dump(include={"split_paths", "static_features_path"})
        return self.model_copy(update=portable_settings(paths, project))

    @classmethod
    def from_metadata(
        cls, metadata: DatasetMetadata, layout: StoredWindowLayout | None = None
    ) -> ResolvedInterfaceStorage:
        values = {name: getattr(metadata, name) for name in cls.model_fields}
        values["storage_layout"] = layout or metadata.storage_layout
        return cls(**values)


class ResolvedModelInterface(ModelInterfaceSpecModel, FeatureMetadata):
    prediction_links: dict[str, PredictionLink] = Field(default_factory=dict)
    column_data_types: dict[str, str] = Field(...)
    n_classes: dict[str, int] = Field(...)
    id_maps: dict[str, dict[str | int, int]] = Field(...)
    special_token_ids: dict[str, int] = Field(...)
    policy: PolicyBinding | None = None
    name: str
    static_categorical_columns: list[str] = Field(default_factory=list)
    static_real_columns: list[str] = Field(default_factory=list)
    categorical_hash_contracts: dict[str, dict[str, Any]] = Field(default_factory=dict)
    target_column_types: dict[str, str]
    categorical_columns: list[str]
    real_columns: list[str]
    target_decoder_ids: dict[str, list[int]]
    window_view: ModelWindowView

    @model_validator(mode="after")
    def validate_decoder_vocabulary(self):
        if self.target_column_types.keys() != set(self.target_columns):
            raise ValueError("target_column_types must cover exactly the model targets")
        targets = {
            name
            for name, kind in self.target_column_types.items()
            if kind == "categorical"
        }
        if self.target_decoder_ids.keys() != targets:
            raise ValueError(
                "target_decoder_ids must cover exactly the categorical targets"
            )
        for name, ids in self.target_decoder_ids.items():
            size = self.n_classes.get(name, 0)
            if (
                not ids
                or len(ids) != len(set(ids))
                or any(i < 0 or i >= size for i in ids)
            ):
                raise ValueError(
                    f"{name}: decoder IDs must be nonempty, distinct and within the global vocabulary"
                )
        return self

    @cached_property
    def target_n_classes(self) -> dict[str, int]:
        return {name: len(ids) for name, ids in self.target_decoder_ids.items()}

    @cached_property
    def target_global_to_decoder(self) -> dict[str, list[int]]:
        result = {}
        for name, ids in self.target_decoder_ids.items():
            inverse = [-1] * self.n_classes[name]
            for local, global_id in enumerate(ids):
                inverse[global_id] = local
            result[name] = inverse
        return result

    @field_validator("name")
    @classmethod
    def validate_name(cls, name):
        return _identifier(name, "Model interface name")

    def validate_normalization(self, declaration, *, required_columns=()):
        """Compare an authored assertion with the transform actually applied to inputs."""
        real_inputs = set(self.real_columns + self.static_real_columns)
        expected = declaration.statistics
        identity = {"mean": 0.0, "std": 1.0}
        if declaration.source == "identity":
            expected = dict.fromkeys(real_inputs, identity)
        if unknown := expected.keys() - real_inputs:
            raise InputError(
                f"{self.name}: normalization references non-real inputs {brief(sorted(unknown))}"
            )
        if missing := (real_inputs.intersection(required_columns) - expected.keys()):
            raise InputError(
                f"{self.name}: missing normalization for {brief(sorted(missing))}"
            )
        for column, values in expected.items():
            effective = (
                self.selected_columns_statistics.get(column)
                if self.normalize_real_columns
                else identity
            )
            if effective != values:
                raise ValueError(
                    f"{self.name}: normalization for {column!r} differs from the effective input transform"
                )

    def preprocessing_metadata(
        self, storage: ResolvedInterfaceStorage, *, raw: bool = False
    ) -> DatasetMetadata:
        """Recover the fitted transforms and the layout for the selected input."""
        layout = storage.storage_layout
        values = {
            **self.feature_values(),
            "static_columns": self.feature_selection.static,
            "window_length": layout.window_length,
            "max_target_offset": layout.max_target_offset,
        }
        if raw:
            columns = self.feature_selection.columns
            values.update(storage.raw_input_contract(columns))
            for role in ("mask_exempt_columns", "arrival_action_columns"):
                values[role] = [c for c in getattr(storage, role) if c in columns]
            if self.policy is not None and not values["arrival_action_columns"]:
                # A policy may be attached after fitting. A same-named observation
                # still requires a separate column for the recorded action.
                observations = set(self.input_columns) - self.policy.feedback.keys()
                values["arrival_action_columns"] = sorted(
                    (self.policy.actions.keys() & set(columns)) - observations
                )
            values["image_sources"] = {
                name: source.compatibility_signature()
                for name, source in self.image_sources.items()
            }
            if prefix := self.preconditioning_image:
                values["preconditioning_image"] = prefix.model_copy(
                    update={"paths": None, "view_names": sorted(prefix.views)}
                )
            return DatasetMetadata.model_validate(values)

        values.update(storage.model_dump(exclude={"storage_layout"}))
        if storage.window_lengths:
            values["window_length"] = storage.window_lengths[0]
        return DatasetMetadata.model_validate(
            values, context={"projected_depth_layouts": True}
        )

    @model_validator(mode="after")
    def validate_prediction_targets(self):
        for name in self.prediction_links:
            if self.target_column_types.get(name) != "real":
                raise ValueError(
                    f"{name}: prediction links require a real model target"
                )
        for name in self.prediction_distributions:
            if (
                name not in self.target_columns
                or self.target_column_types.get(name) != "real"
            ):
                raise ValueError(
                    f"{name}: prediction_distributions requires a real model target"
                )
        return self
