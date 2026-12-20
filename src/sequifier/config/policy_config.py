"""Policy alignment and standard model-component configuration."""

import math
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from sequifier.config.column_names import (
    INCOMING_ACTION_PRESENT,
    TRANSITION_COLUMNS,
    validate_column_names,
)
from sequifier.config.metadata import FeatureTransforms, RawInputMetadata
from sequifier.config.naming import ConfigModel
from sequifier.diagnostics import InputError, brief, mapping_diff
from sequifier.io.categorical import is_hash_bucket_label
from sequifier.io.values import DomainValue, numeric_scalar
from sequifier.model.execution_schema import ExecutionSchema
from sequifier.special_tokens import (
    SPECIAL_TOKEN_ID_VALUES,
    SPECIAL_TOKEN_IDS,
    SPECIAL_TOKEN_LABELS,
)

NonemptyStr = Annotated[str, Field(min_length=1)]


def is_reserved_action_label(value):
    return value in SPECIAL_TOKEN_LABELS or is_hash_bucket_label(value)


class PolicyConfigBase(ConfigModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class ReturnDefinition(PolicyConfigBase):
    gamma: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)
    scale: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    finite_horizon: int | None = Field(default=None, gt=0)


class FixedActionScale(PolicyConfigBase):
    fixed: float = Field(gt=0)


class ActionFieldConfig(PolicyConfigBase):
    """Task-specific action support and selection of model or fixed scale."""

    type: Literal["categorical", "real"]
    values: list[DomainValue] = Field(default_factory=list)
    scale: Literal["model"] | FixedActionScale | None = None
    location_space: Literal["target", "latent"] = "target"
    lower: float | None = None
    upper: float | None = None
    active_when: dict[str, list[DomainValue]] = Field(default_factory=dict)
    inactive_value: DomainValue = 0.0
    atoms: dict[float, float] = Field(default_factory=dict)

    def within_bounds(self, value: float) -> bool:
        return (self.lower is None or value >= self.lower) and (
            self.upper is None or value <= self.upper
        )

    @model_validator(mode="after")
    def validate_distribution(self):
        if self.type == "real":
            if self.active_when:
                numeric_scalar(self.inactive_value, "inactive_value")
            if (
                self.location_space == "latent"
                and self.lower is None
                and self.upper is None
            ):
                raise ValueError("latent location_space requires a bounded real action")
            if self.values:
                raise ValueError("real actions cannot declare categorical values")
            if self.scale is None:
                raise ValueError(
                    "real actions require scale: model or scale: {fixed: ...}"
                )
        elif (
            self.location_space != "target"
            or self.scale is not None
            or self.lower is not None
            or self.upper is not None
            or self.atoms
        ):
            raise ValueError(
                "categorical actions cannot configure a real location, scale, bounds, or atoms"
            )
        if len({type(value) for value in self.values}) > 1:
            raise ValueError("categorical action values must all have the same type")
        if len(set(self.values)) != len(self.values):
            raise ValueError("action labels must be unique")
        if any(is_reserved_action_label(value) for value in self.values):
            raise ValueError(
                "categorical actions cannot use reserved tokens or hash buckets"
            )
        if (
            self.lower is not None
            and self.upper is not None
            and self.lower >= self.upper
        ):
            raise ValueError("action lower bound must be below upper bound")
        if (
            any(
                not math.isfinite(value)
                or not math.isfinite(probability)
                or probability <= 0
                for value, probability in self.atoms.items()
            )
            or sum(self.atoms.values()) >= 1
        ):
            raise ValueError(
                "atom probabilities must be positive and sum to less than one"
            )
        if any(not self.within_bounds(value) for value in self.atoms):
            raise ValueError("point masses must lie within the declared action domain")
        return self

    def fitted_action_ids(self, name, transforms) -> list[int] | None:
        """Resolve every executable label in a fitted target or feedback vocabulary."""
        expected = transforms.categorical_label_types.get(name)
        if self.values and expected and type(self.values[0]).__name__ != expected:
            raise ValueError(
                f"{name}: action label {self.values[0]!r} must have type {expected}"
            )
        if self.type != "categorical" or name not in transforms.id_maps:
            return None
        ids = []
        for label, token in transforms.resolve_labels(name, self.values):
            if token is None:
                raise InputError(
                    f"{name}: action label {label!r} is absent from the model codec"
                )
            if token in SPECIAL_TOKEN_ID_VALUES:
                raise InputError(f"{name}: reserved tokens cannot be policy actions")
            ids.append(token)
        if len(set(ids)) != len(ids):
            raise InputError(f"{name}: categorical actions need distinct IDs")
        return ids


class ActionFeedback(PolicyConfigBase):
    action: NonemptyStr
    initial: DomainValue | None = None


class PolicyBinding(PolicyConfigBase):
    """A task attached to named targets of an ordinary model interface."""

    actions: dict[str, ActionFieldConfig] = Field(min_length=1)
    decision_position: int = Field(default=-1, le=-1)
    feedback: dict[str, ActionFeedback] = Field(default_factory=dict)
    return_conditioned: bool = False
    initial_desired_return: float | None = Field(default=None, allow_inf_nan=False)
    returns: ReturnDefinition = Field(default_factory=ReturnDefinition)
    units: dict[str, str] = Field(default_factory=dict)

    @field_validator("actions", "feedback")
    @classmethod
    def validate_column_names(cls, values, info):
        validate_column_names(
            values,
            info.field_name,
            allowed=("__policy_previous_action",)
            if info.field_name == "feedback"
            else (),
        )
        if conflicts := set(values).intersection(TRANSITION_COLUMNS):
            raise InputError(
                f"{info.field_name} uses reserved transition columns: {brief(sorted(conflicts))}"
            )
        return values

    def validate_source_units(self, units):
        if units is not None and units != self.units:
            raise InputError(
                f"Source units differ from policy units: {mapping_diff(self.units, units)}"
            )

    @property
    def previous_action_inputs(self):
        return {column: feedback.action for column, feedback in self.feedback.items()}

    @property
    def initial_inputs(self):
        return {
            column: feedback.initial
            for column, feedback in self.feedback.items()
            if feedback.initial is not None
        }

    @property
    def episode_horizon(self) -> int | None:
        return self.returns.finite_horizon if self.return_conditioned else None

    def categorical_id_maps(self) -> dict[str, dict[str | int, int]]:
        """Build target and feedback vocabularies in declared action order."""
        maps: dict[str, dict[str | int, int]] = {}
        for name, action in self.actions.items():
            if action.type == "categorical":
                if not action.values:
                    raise ValueError(
                        f"{name}: fresh categorical targets need values or metadata"
                    )
                mapping: dict[str | int, int] = {
                    str(label): index
                    for index, label in enumerate(
                        action.values, SPECIAL_TOKEN_IDS.user_start
                    )
                }
                if len(mapping) != len(action.values):
                    raise ValueError(
                        f"{name}: action labels must have distinct serialized keys"
                    )
                maps[name] = mapping

        feedback = {}
        for column, action_name in self.previous_action_inputs.items():
            if action_name in maps:
                mapping = maps[action_name].copy()
                initial = self.initial_inputs.get(column)
                if (
                    initial is not None
                    and initial not in self.actions[action_name].values
                ):
                    key = str(initial)
                    mapping.setdefault(
                        key,
                        SPECIAL_TOKEN_IDS.ids_by_label.get(
                            key, SPECIAL_TOKEN_IDS.user_start + len(mapping)
                        ),
                    )
                feedback[column] = mapping
        return maps | feedback

    @model_validator(mode="after")
    def validate_input_bindings(self):
        if any(not name for name in self.actions):
            raise ValueError("actions require nonempty target names")
        for name, field in self.actions.items():
            if (
                field.active_when
                and field.values
                and field.inactive_value not in field.values
            ):
                raise ValueError(
                    f"{name}: inactive categorical value must be executable"
                )
            for parent, labels in field.active_when.items():
                if parent not in self.actions:
                    raise ValueError(f"{name}: unknown active_when action {parent!r}")
                source = self.actions[parent]
                if source.type == "real":
                    for label in labels:
                        numeric_scalar(label, f"{name}.active_when.{parent}")
                elif source.values and any(
                    label not in source.values for label in labels
                ):
                    raise ValueError(
                        f"{name}: activity condition uses an unknown category of {parent!r}"
                    )
        for column, feedback in self.feedback.items():
            if feedback.action not in self.actions:
                raise ValueError("feedback entries must reference declared actions")
            if feedback.initial is None:
                continue
            action = self.actions[feedback.action]
            name = f"feedback.{column}.initial"
            if action.type == "real":
                numeric_scalar(feedback.initial, name)
            elif action.values and not isinstance(
                feedback.initial, type(action.values[0])
            ):
                raise ValueError(
                    f"{name} must have type {type(action.values[0]).__name__} "
                    f"to match action {feedback.action!r}"
                )
        return self


class ResolvedPolicyBinding(PolicyBinding):
    """Executable view of a task with its model-owned input schema and transforms."""

    context_length: int = Field(gt=0)
    interface_name: NonemptyStr
    observation_columns: list[str] = Field(default_factory=list)
    static_columns: list[str] = Field(default_factory=list)
    action_order: list[str] = Field(default_factory=list)
    input_schema: ExecutionSchema | None = None
    transforms: FeatureTransforms = Field(default_factory=FeatureTransforms)
    raw_inputs: RawInputMetadata | None = None
    input_encoding: Literal["raw", "model"] = "raw"

    @field_validator("input_schema", mode="before")
    @classmethod
    def read_schema(cls, value):
        return ExecutionSchema.from_dict(value) if isinstance(value, dict) else value

    @property
    def task_binding(self) -> PolicyBinding:
        # These fields were validated together and belong to the same attached task.
        return PolicyBinding.model_construct(
            **{name: getattr(self, name) for name in PolicyBinding.model_fields}
        )

    @property
    def raw_mask_column(self):
        return self.raw_inputs.raw_mask_column if self.raw_inputs else None

    @property
    def uses_incoming_actions(self):
        return bool(self.feedback) or (
            self.input_schema is not None
            and any(
                field.key == INCOMING_ACTION_PRESENT
                for field in self.input_schema.inputs
            )
        )

    @property
    def id_maps(self):
        return self.transforms.id_maps

    @property
    def action_columns(self):
        return self.action_order or list(self.actions)

    @property
    def categorical_n_classes(self):
        return self.transforms.n_classes
