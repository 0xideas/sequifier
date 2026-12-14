"""Inference options for policy interfaces in ordinary portable model artifacts."""

from typing import Literal

from pydantic import Field, PrivateAttr, model_validator

from sequifier.config.image_config import MediaPath
from sequifier.config.inference_common import (
    InferenceExecutionConfig,
    ResolvedInferenceModel,
)
from sequifier.config.metadata import DatasetMetadata
from sequifier.config.policy_config import PolicyConfigBase
from sequifier.config.policy_plan import OnlineEnvironmentConfig
from sequifier.config.rollout_config import RolloutSelection, SequenceOutput


class PolicySequenceOutput(SequenceOutput):
    include_scores: bool = False


class PolicyRolloutConfig(RolloutSelection):
    output: PolicySequenceOutput
    model_config = PolicyConfigBase.model_config
    environment: OnlineEnvironmentConfig
    max_steps: int = Field(gt=0)
    seed_history: Literal["available", "current"] = "available"
    seed_row_index: int | None = Field(default=None, ge=0)
    max_episode_steps: int | None = Field(default=None, gt=0)


class PolicyInferenceConfig(InferenceExecutionConfig):
    task: Literal["policy"]

    training_config_path: str | None = None
    data_path: str | None = None
    image_paths: MediaPath = None
    preconditioning_image_paths: MediaPath = None
    output_probabilities: bool = False
    action_selection: Literal["deterministic", "stochastic"] = "deterministic"
    desired_return: float | None = Field(default=None, allow_inf_nan=False)
    desired_return_column: str = "desired_return"
    action_columns: dict[str, str] = Field(default_factory=dict)
    rollout: PolicyRolloutConfig | None = None
    # Optional assertions against the portable artifact contract.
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

    @model_validator(mode="after")
    def validate_execution(self):
        from sequifier.config.column_names import (
            normalize_column_dtypes,
            validate_column_names,
        )

        validate_column_names(self.action_columns, "action_columns actions")
        validate_column_names(self.action_columns.values(), "action_columns inputs")
        validate_column_names([self.desired_return_column], "desired_return_column")
        if type(self) is PolicyInferenceConfig:
            self.column_data_types = normalize_column_dtypes(self.column_data_types)
        if self.rollout is not None and self.output_probabilities:
            raise ValueError(
                "rollout writes a trajectory including action log probabilities"
            )
        return self


class ResolvedPolicyInferenceConfig(PolicyInferenceConfig):
    """Validated policy request with selected artifact/interface and assertions."""

    _model: ResolvedInferenceModel = PrivateAttr()
    _indexed_view: object | None = PrivateAttr(default=None)
    _metadata: DatasetMetadata = PrivateAttr()

    @property
    def dataset_metadata(self):
        return self._metadata

    def input_paths(self):
        paths = super().input_paths()
        if self.training_config_path:
            paths.append(self.training_config_path)
        return paths
