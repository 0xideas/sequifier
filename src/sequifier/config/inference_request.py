"""Public inference requests, compiled to the model and storage resolver's inputs."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter, field_validator, model_validator

from sequifier.config.column_names import normalize_column_dtypes, validate_column_names
from sequifier.config.command_ownership import InferenceRunSettings
from sequifier.config.image_config import MediaPath
from sequifier.config.naming import ConfigModel
from sequifier.config.policy_infer_config import PolicyRolloutConfig
from sequifier.config.rollout_config import RolloutConfig


class ArtifactSelection(ConfigModel):
    paths: list[str] = Field(min_length=1, max_length=1)
    interface: str | None = None


class TrainingRoute(ConfigModel):
    config_path: str
    dataset: str | None = None
    view: str | None = None


class InferenceInput(ConfigModel):
    training_route: TrainingRoute | None = None
    read_format: Literal["csv", "parquet", "pt", "sequence"] | None = None
    path: str | None = None
    split: str | None = None
    layout: Literal["auto", "raw", "indexed"] = "auto"
    static_data_path: str | None = None
    mask_column: str | None = None
    image_paths: MediaPath = None
    preconditioning_image_paths: MediaPath = None

    @field_validator("mask_column")
    @classmethod
    def validate_mask(cls, value):
        if value:
            validate_column_names([value], "input.mask_column")
        return value

    @model_validator(mode="after")
    def select_split(self):
        if self.mask_column is not None and self.layout != "raw":
            raise ValueError("input.mask_column requires input.layout: raw")
        if self.read_format == "sequence" and self.layout != "raw":
            raise ValueError("Sequence manifest input requires input.layout: raw")
        if self.split is not None and (
            self.path or self.layout == "raw" or self.training_route is not None
        ):
            raise ValueError(
                "input.split selects a model-recorded split and requires omitting input.path and input.training_route"
            )
        return self


class PredictionInput(InferenceInput):
    static_features_path: str | None = None
    window_stride: int | None = Field(default=None, gt=0)
    fresh_prediction_positions: Literal["right_edge", "observed"] | None = None


class PolicyInput(InferenceInput):
    action_columns: dict[str, str] = Field(default_factory=dict)
    desired_return_column: str = "desired_return"

    @model_validator(mode="after")
    def validate_columns(self):
        validate_column_names(self.action_columns, "action_columns actions")
        validate_column_names(self.action_columns.values(), "action_columns inputs")
        validate_column_names([self.desired_return_column], "desired_return_column")
        return self


class ContractAssertions(ConfigModel):
    input_columns: list[str] | None = None
    static_columns: list[str] | None = None
    target_columns: list[str] | None = None
    column_data_types: dict[str, str] | None = None
    target_column_types: dict[str, str] | None = None
    training_objective: str | None = None
    context_length: int | None = Field(default=None, gt=0)
    target_offset: int | None = Field(default=None, ge=0)
    prediction_length: int | None = Field(default=None, gt=0)
    decoder_support_length: int | None = Field(default=None, gt=0)

    @field_validator(
        "input_columns",
        "target_columns",
        "static_columns",
        "column_data_types",
        "target_column_types",
    )
    @classmethod
    def validate_columns(cls, values, info):
        validate_column_names(
            values or (),
            info.field_name,
            allowed=("__policy_return", "__policy_previous_action"),
        )
        return values


class ForecastAssertions(ContractAssertions):
    prediction_alignment_steps: int | None = Field(default=None, gt=0)


class TableOutput(ConfigModel):
    shard_size: int | None = Field(default=None, gt=0)
    path: str | None = None
    write_format: Literal["csv", "parquet"] = "csv"


class PredictionOutput(TableOutput):
    output_probabilities: bool = False


class ForecastOutput(PredictionOutput):
    decode_categories: bool = True


class InferenceRequest(ConfigModel):
    artifact: ArtifactSelection
    run: InferenceRunSettings = Field(default_factory=InferenceRunSettings)

    def effective_request(self):
        values = self.model_dump(mode="json", exclude_none=True)
        if "rollout" not in values and "output" not in values:
            output_type = {
                "forecast": ForecastOutput,
                "policy": PredictionOutput,
                "embedding": TableOutput,
            }[values["task"]]
            values["output"] = output_type().model_dump(exclude_none=True)
        return values

    def resolver_values(self):
        values = self.effective_request()
        artifact = values.pop("artifact")
        values["model_paths"] = artifact["paths"]
        if "interface" in artifact:
            values["model_interface"] = artifact["interface"]
        values.update(values.pop("assertions", {}))
        inputs = values.pop("input")
        route = inputs.pop("training_route", {})
        for old, new in (
            ("config_path", "training_config_path"),
            ("dataset", "dataset"),
            ("view", "part"),
        ):
            if old in route:
                values[new] = route[old]
        for old, new in (
            ("path", "data_path"),
            ("layout", "input_layout"),
        ):
            if old in inputs:
                inputs[new] = inputs.pop(old)
        values.update(inputs)
        output = values.pop("output", {})
        if "path" in output:
            values["output_path"] = output.pop("path")
        values.update(output)
        return values


class PredictionRequest(InferenceRequest):
    input: PredictionInput
    assertions: ForecastAssertions = Field(default_factory=ForecastAssertions)
    infer_with_dropout: bool = False

    @model_validator(mode="after")
    def validate_training_view(self):
        route = self.input.training_route
        if (
            self.artifact.interface is not None
            and route is not None
            and route.view is not None
            and route.dataset is None
        ):
            raise ValueError(
                "Set input.training_route.dataset when selecting both "
                "artifact.interface and input.training_route.view"
            )
        return self


class ForecastRequest(PredictionRequest):
    task: Literal["forecast"]
    output: ForecastOutput | None = None
    rollout: RolloutConfig | None = None
    generation_steps: int | None = Field(default=None, gt=0)
    sample_from_distribution_columns: list[str] | None = None

    @model_validator(mode="after")
    def select_output(self):
        if self.rollout and (self.output or self.generation_steps is not None):
            raise ValueError("A forecast rollout produces its own trajectory")
        return self


class EmbeddingRequest(PredictionRequest):
    task: Literal["embedding"]
    output: TableOutput | None = None


class PolicyRequest(InferenceRequest):
    task: Literal["policy"]
    assertions: ContractAssertions = Field(default_factory=ContractAssertions)
    input: PolicyInput
    action_selection: Literal["deterministic", "stochastic"] = "deterministic"
    desired_return: float | None = Field(default=None, allow_inf_nan=False)
    output: PredictionOutput | None = None
    rollout: PolicyRolloutConfig | None = None

    @model_validator(mode="after")
    def select_output(self):
        self.assertions.column_data_types = normalize_column_dtypes(
            self.assertions.column_data_types
        )
        if self.rollout and self.output:
            raise ValueError("A policy rollout produces its own trajectory")
        return self


REQUESTS = TypeAdapter(
    Annotated[
        ForecastRequest | EmbeddingRequest | PolicyRequest, Field(discriminator="task")
    ]
)


def normalize_request_inputs(values):
    """Accept input paths already prefixed with the configured relative project root."""
    configured_root = values.get("run", {}).get("project_root")
    if not isinstance(configured_root, str):
        return
    root = Path(configured_root)
    if root.is_absolute() or root == Path("."):
        return

    def relative(path):
        if isinstance(path, str) and root in Path(path).parents:
            return str(Path(path).relative_to(root))
        return path

    artifact = values.get("artifact")
    if isinstance(artifact, dict) and isinstance(artifact.get("paths"), list):
        artifact["paths"] = [relative(path) for path in artifact["paths"]]
    inputs = values.get("input")
    if isinstance(inputs, dict):
        for key in (
            "path",
            "static_data_path",
            "static_features_path",
        ):
            if key in inputs:
                inputs[key] = relative(inputs[key])
        for key in ("image_paths", "preconditioning_image_paths"):
            if isinstance(inputs.get(key), dict):
                inputs[key] = {
                    view: relative(path) for view, path in inputs[key].items()
                }


def inference_overrides(values, *, rollout=False):
    """Project CLI conveniences onto the same paths used by YAML and search."""
    overrides = dict(values)
    paths = {
        "model_paths": ("artifact", "paths"),
        "model_interface": ("artifact", "interface"),
        "data_path": ("input", "path"),
        "input_layout": ("input", "layout"),
        "output_path": ("rollout", "output", "manifest_path")
        if rollout
        else ("output", "path"),
        "dataset": ("input", "training_route", "dataset"),
        "view": ("input", "training_route", "view"),
        "input_columns": ("assertions", "input_columns"),
    }
    if overrides.get("data_path") is not None:
        overrides.setdefault("input", {})["split"] = None
    for key, path in paths.items():
        if key in overrides:
            value = overrides.pop(key)
            node = overrides
            for part in path[:-1]:
                node = node.setdefault(part, {})
            node[path[-1]] = value
    return overrides
