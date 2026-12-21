"""Shared run settings and CLI overrides for command configurations."""

from copy import deepcopy
from pathlib import Path

from pydantic import Field, PrivateAttr, field_validator, model_validator

from sequifier.config.naming import RunSeed, directory_name
from sequifier.config.ownership import ReproducibilitySettings, Settings


class CommandRunSettings(Settings):
    project_root: str = Field(default=".", validate_default=True)

    @field_validator("project_root")
    @classmethod
    def absolute_root(cls, path):
        return str(Path(path).absolute())


def bind_request_seed(request, seed):
    """Bind a symbolic seed for validation without modifying the authored request."""
    run = request.get("run", {})
    reproducibility = run.get("reproducibility", {})
    if reproducibility.get("seed") != "random":
        return request
    return {
        **request,
        "run": {**run, "reproducibility": {**reproducibility, "seed": seed}},
    }


class InferenceParallelSettings(Settings):
    devices: list[str] = Field(min_length=2)


class InferenceExecutionSettings(Settings):
    parallel: InferenceParallelSettings | None = None
    device: str = "cpu"
    batch_size: int = Field(default=1, gt=0)


class InferenceRunSettings(CommandRunSettings):
    inference_name: str | None = None
    execution: InferenceExecutionSettings = Field(
        default_factory=InferenceExecutionSettings
    )
    reproducibility: ReproducibilitySettings = Field(
        default_factory=ReproducibilitySettings
    )

    @field_validator("inference_name")
    @classmethod
    def validate_inference_name(cls, value):
        if value is not None and (
            not value.strip() or "\\" in value or "\x00" in value
        ):
            raise ValueError("inference_name must be a nonempty directory name")
        return directory_name(value) if value is not None else None


class PreprocessingSeed(Settings):
    seed: RunSeed = 1010
    _requested_random: bool = PrivateAttr(default=False)

    @model_validator(mode="wrap")
    @classmethod
    def remember_random_request(cls, values, handler):
        result = handler(values)
        if isinstance(values, dict):
            result._requested_random = values.get("seed") == "random"
        return result


class SeededPreprocessingRun(CommandRunSettings):
    reproducibility: PreprocessingSeed = Field(default_factory=PreprocessingSeed)


class PreprocessingDataLoading(Settings):
    num_workers: int | None = Field(default=None, ge=0)


class PreprocessingExecution(Settings):
    data_loading: PreprocessingDataLoading = Field(
        default_factory=PreprocessingDataLoading
    )


class PreprocessingRunSettings(SeededPreprocessingRun):
    execution: PreprocessingExecution = Field(default_factory=PreprocessingExecution)


def apply_run_overrides(values, overrides):
    """CLI scalar conveniences write the same canonical paths as YAML."""
    values, overrides = deepcopy(values), dict(overrides)
    run = values.setdefault("run", {})
    for key in ("project_root", "model_name"):
        if key in overrides and overrides[key] is not None:
            run[key] = overrides.pop(key)
    if "seed" in overrides and overrides["seed"] is not None:
        run.setdefault("reproducibility", {})["seed"] = overrides.pop("seed")
    if "device" in overrides and overrides["device"] is not None:
        run.setdefault("execution", {})["device"] = overrides.pop("device")
    if (
        "enforce_determinism" in overrides
        and overrides["enforce_determinism"] is not None
    ):
        run.setdefault("reproducibility", {})["enforce_determinism"] = overrides.pop(
            "enforce_determinism"
        )
    # The CLI uses an explicit None to clear either column selection.
    return values, {
        key: value
        for key, value in overrides.items()
        if value is not None or key in {"selected_columns", "input_columns"}
    }
