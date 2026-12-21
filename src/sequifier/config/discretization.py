"""Fixed partitions for numeric features with categorical model values."""

from typing import Annotated

from pydantic import Field, StrictInt, field_validator

from sequifier.config.naming import ConfigModel
from sequifier.special_tokens import SPECIAL_TOKEN_IDS


class DiscretizationRule(ConfigModel):
    thresholds: list[
        StrictInt | Annotated[float, Field(strict=True, allow_inf_nan=False)]
    ] = Field(min_length=1)

    @field_validator("thresholds")
    @classmethod
    def increasing(cls, values):
        for index, (left, right) in enumerate(zip(values, values[1:]), 1):
            if right <= left:
                raise ValueError(
                    f"thresholds must be strictly increasing, got thresholds[{index}]={right} after {left}"
                )
        return values

    def validate_output(self, name, dtype):
        from sequifier.helpers import validate_categorical_dtype

        last = SPECIAL_TOKEN_IDS.user_start + len(self.thresholds)
        validate_categorical_dtype(f"discretization_config.{name}", dtype, last)

    def id_map(self):
        return {
            f"[bin:{index}]": SPECIAL_TOKEN_IDS.user_start + index
            for index in range(len(self.thresholds) + 1)
        }
