"""Training-only augmentation of aligned observation columns and image views."""

from pydantic import Field, StrictInt, model_validator

from sequifier.config.column_names import validate_column_names
from sequifier.config.naming import ConfigModel


class UniformNoise(ConfigModel):
    columns: list[str] = Field(min_length=1)
    amplitude: float = Field(gt=0, allow_inf_nan=False)
    decay: float = Field(default=1.0, gt=0, le=1)


class Lookback(ConfigModel):
    min_steps: StrictInt = Field(ge=0)
    max_steps: StrictInt = Field(ge=0)
    columns: dict[str, str] = Field(default_factory=dict)
    views: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_sources(self):
        validate_column_names(
            self.columns.keys() | set(self.columns.values()), "lookback"
        )
        if self.max_steps < self.min_steps:
            raise ValueError("max_steps must be at least min_steps")
        if not (self.columns or self.views):
            raise ValueError("lookback needs columns or views")
        return self


class InputAugmentation(ConfigModel):
    noise: UniformNoise | None = None
    lookback: Lookback | None = None

    @model_validator(mode="after")
    def validate_transforms(self):
        if self.noise is not None:
            validate_column_names(self.noise.columns, "noise")
            if len(set(self.noise.columns)) != len(self.noise.columns):
                raise ValueError("noise columns must be unique")
        if self.noise is None and self.lookback is None:
            raise ValueError("augmentation needs noise or lookback")
        return self
