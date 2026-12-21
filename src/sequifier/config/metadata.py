"""Typed preprocessing metadata used during config resolution."""

from __future__ import annotations

import json
from collections.abc import Collection
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import (
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from sequifier.config.depth_layout import DepthLayoutRegistryModel
from sequifier.config.discretization import DiscretizationRule
from sequifier.config.image_config import ImageSourceConfig, PreconditioningImageConfig
from sequifier.config.naming import ConfigModel
from sequifier.contract_versions import ContractVersions, require_contract_version
from sequifier.diagnostics import InputError, brief
from sequifier.helpers import (
    StoredWindowLayout,
    canonicalize_polars_dtype_name,
    is_integer_dtype_name,
    normalize_path,
)
from sequifier.io.categorical import category_maps
from sequifier.io.values import DomainValue
from sequifier.special_tokens import SPECIAL_TOKEN_IDS, validate_special_token_ids
from sequifier.typechecking import beartype

T = TypeVar("T")

TensorPayloadKind = Literal["tabular", "depth"]

_TENSOR_PAYLOAD_VERSIONS: dict[TensorPayloadKind, int] = {
    "tabular": ContractVersions.DATASET_TENSOR_METADATA,
    "depth": ContractVersions.DEPTH_TENSOR_METADATA,
}


def dataset_tensor_kind(depth_layouts) -> TensorPayloadKind:
    return "depth" if depth_layouts else "tabular"


def dataset_tensor_version(kind: TensorPayloadKind) -> int:
    return _TENSOR_PAYLOAD_VERSIONS[kind]


def validate_tensor_payload_contract(kind, version, depth_layouts, *, projected=False):
    expected_kind = dataset_tensor_kind(depth_layouts)
    # A shallow model interface may come from a dataset that has depth columns.
    allowed = (
        ("tabular", "depth") if projected and not depth_layouts else (expected_kind,)
    )
    if kind not in allowed:
        raise ValueError(
            f"tensor_payload_kind must be one of {allowed!r}, got {kind!r}"
        )
    require_contract_version(
        f"{kind} dataset tensor metadata", version, dataset_tensor_version(kind)
    )


def validate_persisted_metadata_versions(values: dict) -> None:
    if not isinstance(values, dict):
        raise ValueError("Dataset metadata must contain a mapping")
    validate_tensor_payload_contract(
        values.get("tensor_payload_kind"),
        values.get("tensor_payload_version"),
        values.get("depth_layouts"),
    )


class FeatureTransforms(ConfigModel):
    """Fitted categorical and numeric transforms for model inputs."""

    column_data_types: dict[str, str] = Field(default_factory=dict)
    discretization_config: dict[str, DiscretizationRule] = Field(default_factory=dict)
    categorical_label_types: dict[str, Literal["bool", "int", "float", "str"]] = Field(
        default_factory=dict
    )
    n_classes: dict[str, int] = Field(default_factory=dict)
    id_maps: dict[str, dict[str | int, int]] = Field(default_factory=dict)
    selected_columns_statistics: dict[str, dict[str, float]] = Field(
        default_factory=dict
    )
    normalize_real_columns: bool = True

    def resolve_labels(self, column, labels):
        """Pair labels with their IDs using the fitted key type."""
        label_type = self.categorical_label_types.get(column)
        mapping, _ = category_maps(
            self.id_maps[column].items(), label_type, column=column
        )
        for label in labels:
            token = mapping.get(label)
            # Older datasets can lack the type hint for serialized numeric keys.
            if token is None and not label_type and not isinstance(label, str):
                token = mapping.get(str(label))
            yield label, token

    def label_id(self, column: str, label: str | int | float) -> int | None:
        return next(self.resolve_labels(column, (label,)))[1]

    @model_validator(mode="after")
    def validate_discretized_features(self):
        for name, rule in self.discretization_config.items():
            rule.validate_output(name, self.column_data_types.get(name))
            if (
                self.id_maps.get(name) != rule.id_map()
                or self.n_classes.get(name)
                != SPECIAL_TOKEN_IDS.user_start + len(rule.thresholds) + 1
                or self.categorical_label_types.get(name) != "str"
                or name in self.selected_columns_statistics
                or name in getattr(self, "cardinality_config", {})
            ):
                raise ValueError(f"{name}: inconsistent discretization metadata")
        return self


class FeatureMetadata(FeatureTransforms):
    special_token_ids: dict[str, int] = Field(
        default_factory=lambda: dict(SPECIAL_TOKEN_IDS.ids_by_label)
    )
    depth_layouts: DepthLayoutRegistryModel = Field(
        default_factory=DepthLayoutRegistryModel
    )
    image_sources: dict[str, ImageSourceConfig] = Field(default_factory=dict)
    preconditioning_image: PreconditioningImageConfig | None = None

    def split_columns(self, columns: Collection[str]) -> tuple[list[str], list[str]]:
        categorical, real = [], []
        for name in columns:
            if is_integer_dtype_name(self.column_data_types[name]):
                categorical.append(name)
            else:
                real.append(name)
        return categorical, real

    def feature_values(self):
        return {key: getattr(self, key) for key in FeatureMetadata.model_fields}

    @property
    def active_statistics(self):
        """Return the statistics used by the current feature transform."""
        return self.selected_columns_statistics if self.normalize_real_columns else {}

    def signature(self):
        values = self.feature_values()
        values["selected_columns_statistics"] = self.active_statistics
        # JSON dataset snapshots spell numeric labels as strings.
        values["id_maps"] = {
            name: {str(label): code for label, code in mapping.items()}
            if self.categorical_label_types.get(name) in {"bool", "int", "float"}
            else mapping
            for name, mapping in self.id_maps.items()
        }
        values["depth_layouts"] = self.depth_layouts.compatibility_signature(
            self.column_data_types
        )
        values["image_sources"] = {
            name: image.compatibility_signature()
            for name, image in self.image_sources.items()
        }
        if self.preconditioning_image:
            values["preconditioning_image"] = (
                self.preconditioning_image.compatibility_signature()
            )
        return values

    def select_media(self, names: Collection[str], use_prefix: bool) -> dict[str, Any]:
        if missing := set(names) - self.image_sources.keys():
            raise InputError(f"Metadata lacks image views: {brief(sorted(missing))}")
        if use_prefix and self.preconditioning_image is None:
            raise ValueError(
                "Metadata lacks the configured preconditioning image source"
            )
        return {
            "image_sources": {name: self.image_sources[name] for name in sorted(names)},
            "preconditioning_image": self.preconditioning_image if use_prefix else None,
        }

    def select_features(
        self,
        columns: Collection[str],
        image_names: Collection[str],
        use_prefix: bool,
        *,
        model_inputs: Collection[str] | None = None,
    ) -> FeatureMetadata:
        def selected(mapping: dict[str, T], names=columns) -> dict[str, T]:
            return {name: mapping[name] for name in names if name in mapping}

        categorical, real = (
            (columns, columns) if model_inputs is None else self.split_columns(columns)
        )

        return FeatureMetadata(
            column_data_types={
                name: dtype
                if dtype.startswith(("Date", "Time", "Duration"))
                else canonicalize_polars_dtype_name(dtype)
                for name, dtype in selected(self.column_data_types).items()
            },
            id_maps=selected(self.id_maps, categorical),
            discretization_config=selected(self.discretization_config, categorical),
            categorical_label_types=selected(self.categorical_label_types, categorical),
            n_classes=selected(self.n_classes, categorical),
            selected_columns_statistics=selected(
                self.selected_columns_statistics, real
            ),
            special_token_ids=self.special_token_ids,
            normalize_real_columns=self.normalize_real_columns,
            depth_layouts=self.depth_layouts.relevant_layouts(
                columns if model_inputs is None else model_inputs
            ),
            **self.select_media(image_names, use_prefix),
        )


@dataclass(frozen=True)
class FeatureSelection:
    """Ordered model roles and media selected from a preprocessing contract."""

    inputs: list[str]
    targets: list[str]
    static: list[str]
    images: set[str]
    use_prefix: bool

    @property
    def columns(self) -> list[str]:
        return list(dict.fromkeys([*self.inputs, *self.targets, *self.static]))

    def resolve(self, metadata: DatasetMetadata) -> FeatureMetadata:
        columns = self.columns
        if missing := set(columns) - metadata.column_data_types.keys():
            raise InputError(
                f"Metadata lacks selected columns: {brief(sorted(missing))}"
            )
        if missing := set(self.static) - set(metadata.static_columns):
            raise InputError(
                f"Metadata lacks static features: {brief(sorted(missing))}"
            )
        if image_targets := set(self.targets).intersection(self.images):
            raise InputError(
                f"Image views cannot be target columns: {brief(sorted(image_targets))}"
            )

        return metadata.select_features(
            columns,
            self.images,
            self.use_prefix,
            model_inputs=self.inputs + self.targets,
        )


class RawInputMetadata(ConfigModel):
    cardinality_config: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # Feedback is in action units. None selects the model's zero or mask token.
    feedback_initial_values: dict[str, DomainValue | None] = Field(default_factory=dict)
    raw_mask_column: str | None = None
    time_alignment_column: str | None = None

    def resolve_mask_column(self, requested: str | None) -> str | None:
        if self.raw_mask_column and requested not in (None, self.raw_mask_column):
            raise InputError(
                "mask_column differs from the original preprocessing metadata"
            )
        return requested or self.raw_mask_column

    def raw_input_contract(self, columns):
        return {
            "cardinality_config": {
                name: self.cardinality_config[name]
                for name in columns
                if name in self.cardinality_config
            },
            "feedback_initial_values": {
                name: self.feedback_initial_values[name]
                for name in columns
                if name in self.feedback_initial_values
            },
            "raw_mask_column": self.raw_mask_column,
            "time_alignment_column": self.time_alignment_column,
        }


class DatasetMetadata(FeatureMetadata, RawInputMetadata):
    """The stable subset of preprocessing metadata consumed by other commands."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    @model_validator(mode="before")
    @classmethod
    def normalize_inline_metadata(cls, values: Any) -> Any:
        if isinstance(values, dict) and {
            "window_strides",
            "window_placement",
            "split_context",
        } & set(values):
            raise ValueError(
                "Preprocessing metadata uses obsolete placement settings; re-run preprocessing"
            )
        if isinstance(values, dict):
            kind = dataset_tensor_kind(values.get("depth_layouts"))
            values = {
                "tensor_payload_kind": kind,
                "tensor_payload_version": dataset_tensor_version(kind),
                **values,
            }
            if actions := values.get("provenance", {}).get("action_columns"):
                values["arrival_action_columns"] = list(actions.values())
        return values

    tensor_payload_kind: TensorPayloadKind
    tensor_payload_version: int = Field(strict=True)
    split_names: list[str] = Field(default_factory=list)
    split_paths: list[str] = Field(default_factory=list)
    split_index: int | None = Field(default=None, ge=0)
    static_columns: list[str] = Field(default_factory=list)
    # Temporal fields retained on a row whose observations were discarded.
    mask_exempt_columns: list[str] = Field(default_factory=list)
    # Row zero supplies history only, even when a seed provides an action.
    arrival_action_columns: list[str] = Field(default_factory=list)
    # Derived from indexed provenance. The episode reader still uses physical names.
    recorded_action_columns: dict[str, str] = Field(default_factory=dict, exclude=True)
    static_features_path: str | None = None
    indexed_views: list[str] = Field(default_factory=list)
    indexed_inline_media: bool = False
    indexed_derived_features: list[str] = Field(default_factory=list)
    indexed_column_aliases: dict[str, str] = Field(default_factory=dict)
    indexed_passthrough: list[str] = Field(default_factory=list)
    fit_split_indices: list[int] = Field(default_factory=list)
    normalize_on_all_data: bool = False
    prediction_aligned_splits: list[int] = Field(default_factory=list)
    prediction_alignment_steps: int = Field(default=1, gt=0)
    prediction_length: int | None = Field(default=None, gt=0)
    target_offset: int | None = Field(default=None, ge=0)
    window_length: int = Field(gt=0)
    window_lengths: list[int] | None = None
    max_target_offset: int = Field(default=1, ge=0)

    def for_policy_targets(self, selection: FeatureSelection, overrides=None):
        """Bind fitted action transforms to the actor's logical target names."""
        columns = self.recorded_action_columns | (overrides or {})
        aliases = {
            name: column
            for name, column in columns.items()
            if name != column
            and name in selection.targets
            and column in self.column_data_types
            # A shared input/target already has its own fitted feedback vocabulary.
            and not (name in selection.inputs and name in self.column_data_types)
        }
        if not aliases:
            return self

        # Read all fields from the original maps so permutations cannot overwrite
        # another action's codec or leave statistics attached to a categorical ID.
        def rekey(mapping):
            return {k: v for k, v in mapping.items() if k not in aliases} | {
                name: mapping[column]
                for name, column in aliases.items()
                if column in mapping
            }

        return self.model_copy(
            update={
                key: rekey(getattr(self, key))
                for key in (
                    "column_data_types",
                    "categorical_label_types",
                    "n_classes",
                    "id_maps",
                    "selected_columns_statistics",
                    "discretization_config",
                    "cardinality_config",
                )
            }
        )

    def named_split_index(self, name):
        names = self.split_names
        if name not in names:
            raise InputError(
                f"Unknown metadata split {name!r}. Available splits: {brief(names) or 'none'}"
            )
        return names.index(name)

    def split_index_for_path(self, path: str, project_root: str) -> int | None:
        """Match a stored split independently of how its path was spelled."""
        selected = Path(normalize_path(path, project_root)).resolve()
        for index, candidate in enumerate(self.split_paths):
            if Path(normalize_path(candidate, project_root)).resolve() == selected:
                return index
        return None

    @model_validator(mode="after")
    def validate_layout_metadata(self, info: ValidationInfo):
        if len(self.split_names) != len(set(self.split_names)) or len(
            self.split_names
        ) != len(self.split_paths):
            raise ValueError("Metadata must provide one distinct split name per path")
        validate_tensor_payload_contract(
            self.tensor_payload_kind,
            self.tensor_payload_version,
            self.depth_layouts,
            projected=(info.context or {}).get("projected_depth_layouts", False),
        )
        if self.window_lengths is not None and (
            (self.split_paths and len(self.window_lengths) != len(self.split_paths))
            or (
                self.split_index is not None
                and self.split_index >= len(self.window_lengths)
            )
            or any(width <= self.max_target_offset for width in self.window_lengths)
        ):
            raise ValueError(
                "Metadata window_lengths must contain one valid width per split"
            )
        if self.window_lengths is not None:
            expected_width = self.width_for_split(self.split_index or 0)
            if self.window_length != expected_width:
                raise ValueError(
                    "Metadata window_length does not match selected split width"
                )
        if self.prediction_aligned_splits:
            if self.prediction_length is None or self.target_offset is None:
                raise ValueError(
                    "Aligned metadata requires prediction_length and target_offset"
                )
            if self.target_offset != self.max_target_offset:
                raise ValueError(
                    "Aligned metadata requires target_offset == max_target_offset"
                )
            if len(self.prediction_aligned_splits) != len(
                set(self.prediction_aligned_splits)
            ) or any(
                isinstance(i, bool)
                or i < 0
                or (self.split_paths and i >= len(self.split_paths))
                or (self.window_lengths is not None and i >= len(self.window_lengths))
                for i in self.prediction_aligned_splits
            ):
                raise ValueError("Aligned metadata has invalid split indices")
            if any(
                self.prediction_alignment_steps * self.prediction_length
                > self.width_for_split(i) - self.max_target_offset
                for i in self.prediction_aligned_splits
            ):
                raise ValueError(
                    "Aligned metadata window width cannot hold all prediction steps"
                )
        if (
            self.split_index is not None
            and self.split_paths
            and self.split_index >= len(self.split_paths)
        ):
            raise ValueError("Metadata split_index is outside split_paths")
        if self.indexed_views:
            expected = [str(index) for index in range(len(self.split_paths))]
            if self.indexed_views not in (expected, ["predict"]) or (
                len(self.indexed_views) != len(self.split_paths)
            ):
                raise ValueError("Indexed metadata requires one named view per split")
            if set(self.fit_split_indices) - set(range(len(self.split_paths))):
                raise ValueError("Indexed metadata names an unknown fitting split")
            if set(self.indexed_derived_features) - self.column_data_types.keys():
                raise ValueError("Indexed derived features require declared dtypes")
        return self

    @model_serializer(mode="wrap")
    def serialize_metadata(self, handler):
        values = handler(self)
        if not self.indexed_views:
            for field in (
                "indexed_views",
                "indexed_inline_media",
                "indexed_derived_features",
                "indexed_column_aliases",
                "indexed_passthrough",
                "fit_split_indices",
            ):
                values.pop(field, None)
        if not self.indexed_column_aliases:
            values.pop("indexed_column_aliases", None)
        if not self.mask_exempt_columns:
            values.pop("mask_exempt_columns", None)
        if not self.arrival_action_columns:
            values.pop("arrival_action_columns", None)
        return values

    def feature_contract(self, columns, image_names, use_prefix, *, raw_inputs=False):
        contract = self.select_features(columns, image_names, use_prefix).signature()
        if raw_inputs:
            contract.update(self.raw_input_contract(columns))
        return contract

    def window_contract(self):
        return {
            "storage_layout": self.storage_layout,
            "prediction_aligned_splits": self.prediction_aligned_splits,
            "prediction_alignment_steps": self.prediction_alignment_steps,
            "window_lengths": self.window_lengths,
            "prediction_length": self.prediction_length,
            "target_offset": self.target_offset,
        }

    def width_for_split(self, index: int) -> int:
        return (
            self.window_lengths[index]
            if self.window_lengths is not None
            else self.window_length
        )

    def layout_for_split(self, index: int) -> StoredWindowLayout:
        return StoredWindowLayout(
            self.width_for_split(index),
            self.max_target_offset,
        )

    def indexed_layout(self, index, window_view) -> StoredWindowLayout:
        """Indexed windows can grow to fit the requested context and horizon."""
        from sequifier.io.window_placement import PredictionAlignment

        offset = max(self.max_target_offset, window_view.target_offset)
        width = window_view.context_length + offset
        if alignment := PredictionAlignment.for_split(self, index):
            width = alignment.required_width(window_view.context_length, offset)
        return StoredWindowLayout(max(width, self.width_for_split(index)), offset)

    @field_validator("special_token_ids")
    @classmethod
    @beartype
    def validate_token_ids(cls, value: dict[str, int]) -> dict[str, int]:
        return validate_special_token_ids(value, source="dataset metadata")

    @property
    @beartype
    def storage_layout(self) -> StoredWindowLayout:
        return StoredWindowLayout(
            window_length=self.window_length,
            max_target_offset=self.max_target_offset,
        )


INDEXED_DATASET_FORMAT = "sequifier.indexed-sequences"


def indexed_reference(path):
    """Separate an indexed JSON manifest from its optional named view."""
    path = Path(path)
    name, separator, split = path.name.partition("#")
    if separator and name.endswith(".json"):
        if not split:
            raise ValueError(f"{path}: expected a named indexed split after '#'")
        return path.with_name(name), split
    return path, None


def indexed_split_fields(splits, path):
    names = list(splits)
    return {
        "split_names": names,
        "split_paths": [f"{path.name}#{name}" for name in names],
        "indexed_views": ["predict"]
        if splits == {"predict": None}
        else list(map(str, range(len(names)))),
    }


def indexed_metadata(manifest, path):
    require_contract_version(
        INDEXED_DATASET_FORMAT,
        manifest.get("version"),
        ContractVersions.INDEXED_SEQUENCES,
    )
    values = deepcopy(manifest["metadata"])
    if actions := manifest.get("provenance", {}).get("action_columns"):
        values["arrival_action_columns"] = list(actions.values())
        values["recorded_action_columns"] = actions
    values.update(indexed_split_fields(manifest["splits"], path))
    return values


@beartype
def load_dataset_metadata(
    path: str, *, contents: bytes | None = None
) -> DatasetMetadata:
    """Load and validate one preprocessing metadata JSON file."""

    manifest, _ = indexed_reference(path)
    values = json.loads(manifest.read_bytes() if contents is None else contents)
    if not isinstance(values, dict):
        raise ValueError(f"Metadata config '{path}' must contain a JSON object.")
    if values.get("format") == INDEXED_DATASET_FORMAT:
        values = indexed_metadata(values, manifest)
    return resolve_dataset_metadata(values, manifest)


def resolve_dataset_metadata(values, path):
    validate_persisted_metadata_versions(values)
    if values.get("indexed_views"):
        root = Path(path).absolute().parent
        values["split_paths"] = [str(root / name) for name in values["split_paths"]]
        if values.get("static_features_path"):
            values["static_features_path"] = str(root / values["static_features_path"])
        for source in values.get("image_sources", {}).values():
            if source.get("path"):
                source["path"] = str(root / source["path"])
            if source.get("time_index_path"):
                source["time_index_path"] = str(root / source["time_index_path"])
            paths = source.get("video_index_paths", {})
            source["video_index_paths"] = {
                sequence: str(root / name) for sequence, name in paths.items()
            }
        prefix = values.get("preconditioning_image")
        if prefix and prefix.get("paths"):
            prefix["paths"] = {
                name: str(root / location) for name, location in prefix["paths"].items()
            }
    return DatasetMetadata.model_validate(values)


def validate_authored_metadata(values: dict) -> None:
    layout = values.get("storage_layout")
    if (
        "tensor_payload_version" in values
        or "stored_window_layout_version" in values
        or (isinstance(layout, dict) and "version" in layout)
    ):
        raise ValueError("Inline metadata cannot declare internal storage versions")
