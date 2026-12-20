"""Structured metric output owned by the run runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from torch import Tensor

from sequifier.evaluation.service import EvaluationResult
from sequifier.training.metrics import StructuredMetricWriters


@dataclass
class TrainingWindow:
    """Accumulate one dataset's measurements and its last contributing step."""

    dataset: str
    part: str | None
    epoch: int
    batches_total: int
    sums: dict[str, Tensor]
    count: Tensor
    batch: int = 0
    global_step: int = 0
    batches: int = 0
    tokens: int = 0
    seconds: float = 0.0
    learning_rate: float = 0.0

    def add(self, loss, *, part, state, tokens, seconds, learning_rate):
        for name, value in loss.accounting_sums.items():
            self.sums[name] += value
        self.count += loss.accounting_count
        if self.part != part:
            self.part = None
        self.batch = state.batch
        self.global_step = state.global_step
        self.batches += 1
        self.tokens += tokens
        self.seconds += seconds
        self.learning_rate = learning_rate


class MetricsService:
    def __init__(
        self, context: Any, config: Any, *, log_model_name: str | None = None
    ) -> None:
        self.context = context
        logging = config.run.logging
        self.writer = StructuredMetricWriters(
            config.project_root,
            log_model_name or config.model_name,
            context.rank,
            class_share_columns=(
                column
                for columns in logging.class_share_log_columns.values()
                for column in columns
            ),
            study_name=config.study_name,
            metric_tables=logging.metric_tables,
        )

    def set_phase(self, phase):
        self.writer.phase = phase.name
        self.writer.algorithm = phase.algorithm

    def record_training(
        self,
        window: TrainingWindow,
        *,
        total_loss: Tensor | None,
        target_losses: dict[str, Tensor | None],
    ) -> None:
        if self.context.rank != 0:
            return
        self.writer.write_training(
            run_id=self.context.run_id,
            session_id=self.context.session_id,
            epoch=window.epoch,
            batch=window.batch,
            batches_total=window.batches_total,
            global_step=window.global_step,
            window_batches=window.batches,
            total_loss=total_loss,
            target_losses=target_losses,
            learning_rate=window.learning_rate,
            seconds_per_batch=window.seconds / window.batches,
            dataset=window.dataset,
            part=window.part,
        )

    def record_evaluation(
        self, result: EvaluationResult, *, context: Any, learning_rate: float
    ) -> None:
        if self.context.rank != 0:
            return
        for source in result.sources.values():
            self.writer.write_validation(
                run_id=context.run_id,
                session_id=context.session_id,
                evaluation_kind=context.kind,
                epoch=context.epoch,
                completed_epochs=max(
                    0, context.phase_epoch - (context.kind != "epoch_end")
                ),
                batch=context.training_batch,
                batches_total=context.training_batches_total,
                global_step=context.global_step,
                total_loss=source.total_loss,
                target_losses=source.target_losses,
                accuracies=source.accuracies,
                baseline_loss=source.baseline_loss,
                baseline_target_losses=source.baseline_target_losses,
                class_distributions=source.class_distributions,
                learning_rate=learning_rate,
                elapsed_seconds=source.elapsed_seconds,
                dataset=source.dataset,
                part=source.part,
            )
