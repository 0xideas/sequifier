"""Model-owned options shared by training models and portable artifacts."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, field_validator

from sequifier.config.naming import ConfigModel
from sequifier.diagnostics import InputError, brief

DEFAULT_MAX_CONCAT_TENSORS = 12
ConcatLimit = Annotated[int, Field(ge=2)]
_TRANSFORMER_DTYPES = {"float16", "bfloat16", "float32", "float64"}


class ModelExecutionOptions(ConfigModel):
    context_length: int = Field(gt=0)
    training_objective: str
    target_offset: int = Field(default=1, ge=0)
    forward_attention: Literal["causal", "bidirectional"] | None = None
    layer_type_dtypes: dict[str, str] | None = None
    max_concat_tensors: ConcatLimit = DEFAULT_MAX_CONCAT_TENSORS

    @field_validator("training_objective")
    @classmethod
    def validate_objective(cls, value: str) -> str:
        from sequifier.objectives import get_objective_class

        get_objective_class(value)
        return value

    @field_validator("layer_type_dtypes")
    @classmethod
    def validate_layer_dtypes(cls, value: dict[str, str] | None):
        if value is None:
            return value
        allowed_keys = {"embedding", "linear", "conv", "norm", "decoder"}
        allowed_types = _TRANSFORMER_DTYPES | {"float8_e4m3fn", "float8_e5m2"}
        if invalid := set(value) - allowed_keys:
            raise InputError(
                f"Invalid layer_type_dtypes keys: {brief(sorted(invalid))}"
            )
        if invalid := set(value.values()) - allowed_types:
            raise InputError(
                f"Invalid layer_type_dtypes values: {brief(sorted(invalid))}"
            )
        return value

    @property
    def decoder_dtype(self) -> str:
        dtypes = self.layer_type_dtypes or {}
        return dtypes.get("decoder", dtypes.get("linear", "float32"))

    def validate_transformer_decoder_dtypes(self) -> None:
        # MultiheadAttention's fused input projection uses the linear dtype,
        # while its output projection inherits the decoder override.
        dtypes = self.layer_type_dtypes or {}
        linear = dtypes.get("linear", "float32")
        decoder = self.decoder_dtype
        norm = dtypes.get("norm", "float32")
        if decoder != linear or linear not in _TRANSFORMER_DTYPES:
            raise ValueError(
                "joint_targets requires matching linear and decoder layer_type_dtypes "
                f"of float16, bfloat16, float32 or float64, got {linear} and {decoder}"
            )
        fp32_norm = norm == "float32" and linear in {"float16", "bfloat16"}
        if norm != linear and not fp32_norm:
            raise ValueError(
                "joint_targets requires matching norm and decoder dtypes or float32 "
                f"norm with reduced precision, got norm={norm} and decoder={decoder}"
            )

    @property
    def attention(self) -> Literal["causal", "bidirectional"]:
        return self.forward_attention or (
            "bidirectional" if self.training_objective == "bert" else "causal"
        )
