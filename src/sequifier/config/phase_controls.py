"""Shared phase lifecycle declarations; algorithms only constrain capabilities."""

from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from sequifier.config.column_names import validate_column_names
from sequifier.config.naming import ConfigModel
from sequifier.config.sources import PhaseSources, SourceKind

if TYPE_CHECKING:
    from sequifier.config.policy_plan import OnlineEnvironmentConfig, ReferenceConfig


class EpochBudget(ConfigModel):
    epochs: int = Field(gt=0)


class IterationBudget(ConfigModel):
    iterations: int = Field(gt=0)


class Cadence(ConfigModel):
    epochs: int | None = Field(default=None, gt=0)
    iterations: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def one_clock(self):
        if (self.epochs is None) == (self.iterations is None):
            raise ValueError("cadence requires exactly one of epochs or iterations")
        return self


class EvaluationTriggers(ConfigModel):
    cadence: Cadence | None = None
    before_phase: bool = False


CheckpointPosition = Annotated[int, Field(strict=True, gt=0)]


class RetainedCheckpoints(ConfigModel):
    epochs: tuple[CheckpointPosition, ...] = ()
    batches: tuple[CheckpointPosition, ...] = ()
    iterations: tuple[CheckpointPosition, ...] = ()

    @field_validator("epochs", "batches", "iterations")
    @classmethod
    def ordered_positions(cls, values):
        return tuple(sorted(set(values)))


class LatestCheckpoints(ConfigModel):
    """Refresh the rolling checkpoint at the first safe boundary due."""

    model_config = ConfigDict(allow_inf_nan=False)
    epochs: CheckpointPosition | None = None
    iterations: CheckpointPosition | None = None
    batches: CheckpointPosition | None = None
    minutes: float | None = Field(default=None, strict=True, gt=0)

    @property
    def enabled(self):
        return any((self.epochs, self.iterations, self.batches, self.minutes))


class PhaseCheckpoints(ConfigModel):
    latest: LatestCheckpoints | None = None
    keep: RetainedCheckpoints = Field(default_factory=RetainedCheckpoints)


class ModelSelection(ConfigModel):
    handoff: Literal["best", "last"] = "last"
    scope: Literal["compatible_phases", "phase"] = "compatible_phases"


class StoppingConfig(ConfigModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    patience: int = Field(gt=0)
    min_delta: float = Field(default=0.0, ge=0)
    on_trigger: Literal["end_phase", "end_plan"] = "end_phase"


class CurriculumConfig(ConfigModel):
    column: str = Field(min_length=1)

    @field_validator("column")
    @classmethod
    def validate_column(cls, value):
        validate_column_names([value], "curriculum.column")
        return value


class PhaseControls(ConfigModel):
    source_kind: ClassVar[SourceKind] = "sequence"

    @property
    def data_sources(self) -> PhaseSources:
        return PhaseSources.from_phase(self)

    if TYPE_CHECKING:
        budget: Any
        algorithm: Any
        evaluation: Any

    checkpoints: PhaseCheckpoints = Field(default_factory=PhaseCheckpoints)
    model_selection: ModelSelection = Field(default_factory=ModelSelection)
    stopping: StoppingConfig | None = None

    @property
    def reference_config(self) -> "ReferenceConfig | None":
        return None

    @property
    def training_environment(self) -> "OnlineEnvironmentConfig | None":
        return None

    @property
    def evaluation_environment(self) -> "OnlineEnvironmentConfig | None":
        return None

    @property
    def uses_actor_history(self) -> bool:
        return False

    @property
    def handoff(self):
        return self.model_selection.handoff

    @property
    def evaluation_interval_epochs(self):
        cadence = self.evaluation.cadence if self.evaluation is not None else None
        return cadence.epochs if cadence is not None else 1

    @property
    def latest_checkpoints(self) -> LatestCheckpoints:
        if self.checkpoints.latest is not None:
            return self.checkpoints.latest
        if self.algorithm in ("supervised", "policy_imitation"):
            return LatestCheckpoints(epochs=1)
        return LatestCheckpoints(iterations=10)

    @property
    def evaluation_interval_iterations(self):
        cadence = self.evaluation.cadence if self.evaluation is not None else None
        return cadence.iterations if cadence is not None else 1

    @model_validator(mode="after")
    def validate_lifecycle(self):
        clock = "epochs" if self.algorithm == "supervised" else "iterations"
        keep = self.checkpoints.keep
        if self.algorithm == "supervised":
            if keep.iterations:
                raise ValueError(
                    "supervised checkpoints.keep accepts epochs and batches"
                )
            if keep.epochs and keep.epochs[-1] > self.budget.epochs:
                raise ValueError("checkpoints.keep.epochs exceeds the phase budget")
        elif self.algorithm == "policy_imitation":
            if keep.batches or (keep.epochs and keep.iterations):
                raise ValueError(
                    "Imitation checkpoints.keep accepts either epochs or iterations"
                )
            if keep.epochs and keep.epochs[-1] > self.budget.epochs:
                raise ValueError("checkpoints.keep.epochs exceeds the phase budget")
        elif keep.epochs or keep.batches:
            raise ValueError("policy checkpoints.keep accepts iterations")
        latest = self.latest_checkpoints
        if self.algorithm == "supervised":
            if latest.iterations:
                raise ValueError(
                    "supervised checkpoints.latest accepts epochs, batches and minutes"
                )
        elif latest.batches:
            raise ValueError("policy checkpoints.latest cannot use batches")
        elif self.algorithm != "policy_imitation" and latest.epochs:
            raise ValueError(
                f"{self.algorithm} checkpoints.latest uses committed iterations or minutes"
            )
        cadence = self.evaluation.cadence if self.evaluation else None
        if (
            self.algorithm != "policy_imitation"
            and cadence
            and getattr(cadence, clock) is None
        ):
            raise ValueError(f"{self.algorithm} evaluation.cadence requires {clock}")
        if (self.stopping or self.handoff == "best") and (
            self.evaluation is None or self.evaluation.monitor is None
        ):
            raise ValueError("stopping and best handoff require evaluation.monitor")
        return self
