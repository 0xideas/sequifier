"""Training orchestration over an explicitly composed :class:`TrainingRun`."""

from __future__ import annotations

import math
import time
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch

from sequifier.artifacts.phase import PhaseArtifacts, PhaseCommit
from sequifier.artifacts.reports import (
    HandoffCandidate,
    PhaseResult,
    publish_run_report,
    publish_training_outputs,
    run_report,
)
from sequifier.artifacts.run_checkpoint import LoaderState
from sequifier.evaluation.compatibility import compatible_supervised_phases
from sequifier.evaluation.service import EvaluationContext, EvaluationResult
from sequifier.integration.contexts import (
    BatchPrepared,
    ForwardCompleted,
    LossComputed,
    ModelReady,
    RunCompleted,
    StepIdentity,
    ValidationCompleted,
)
from sequifier.runtime.plan import (
    NORMAL_COMPLETION,
    PhaseOutcome,
    cadence_due,
    run_phases,
    stop_scope,
    timed_checkpoint_due,
)
from sequifier.runtime.pruning import pruning_requested
from sequifier.runtime.random_state import RandomState, evaluation_rng
from sequifier.runtime.stopping import StoppingState
from sequifier.training.augmentation import augment_supervised
from sequifier.training.loss import supervised_forward
from sequifier.training.loss_plan import readouts_for
from sequifier.training.metrics_service import TrainingMetrics
from sequifier.training.optimization import (
    OptimizationBoundaryState,
    TokenAccumulation,
    UpdatePolicy,
)
from sequifier.training.plan import BatchUpdate, CompiledSupervisedPhase
from sequifier.training.runtime import (
    DatasetRuntimeRegistry,
    SourceScheduler,
    build_source_runtime,
)
from sequifier.training.state import RunStateSnapshot


@dataclass(frozen=True)
class RunResult:
    completion_reason: str
    exports: tuple[Path, ...]
    publication: dict[str, Any]


@dataclass(frozen=True)
class RuntimeBoundary:
    """Serializable runtime state at a completed optimizer-safe boundary."""

    run_state: RunStateSnapshot
    random_state: RandomState
    loader_state: LoaderState
    integration_state: dict[str, Any]
    optimization_state: OptimizationBoundaryState


def capture_runtime_boundary(run: Any) -> RuntimeBoundary:
    return RuntimeBoundary(
        run_state=run.state.snapshot(),
        random_state=deepcopy(run.random.capture_local()),
        loader_state=deepcopy(run.loader_state.state_dict(run.datasets)),
        integration_state=deepcopy(run.integrations.state_dict()),
        optimization_state=run.optimization.capture_boundary_state(),
    )


def restore_runtime_boundary(run: Any, boundary: RuntimeBoundary) -> None:
    run.state.restore(boundary.run_state)
    run.optimization.restore_boundary_state(boundary.optimization_state)
    run.integrations.load_state_dict(deepcopy(boundary.integration_state))
    run.loader_state.load_state_dict(
        run.datasets,
        deepcopy(boundary.loader_state),
        resume_from_iterator_start=not run.state.phase_epoch_complete,
    )
    run.random.restore(deepcopy(boundary.random_state))


def _training_batches(run, batches, scheduler, accumulation_batches):
    """Keep the original scheduler position when pooling mixed readout counts."""
    group = []

    def mixed_group():
        dataset = run.datasets.resolve(group[0][0].dataset)
        # Prepare lazily so the preceding optimizer step has already completed.
        prepared = run.loss.prepare_mixed_update(
            (batch.batch for batch, _ in group), dataset, run.distributed.device
        )
        try:
            for batch, position in group:
                yield batch, position, prepared
        finally:
            prepared.close()
            group.clear()

    for batch in batches:
        if group and batch.dataset != group[0][0].dataset:
            yield from mixed_group()
        if (
            accumulation_batches == 1
            or len(readouts_for(run.datasets.resolve(batch.dataset)).groups) == 1
        ):
            yield batch, None, None
            continue
        group.append((batch, scheduler.state_dict()))
        if len(group) == accumulation_batches:
            yield from mixed_group()
    if group:
        yield from mixed_group()


class TrainingEngine:
    """Coordinate run services without owning model or optimizer mechanics."""

    def _identity(
        self, run: Any, epoch: int, batch: int, accumulation_index: int
    ) -> StepIdentity:
        return StepIdentity(
            epoch=epoch,
            batch=batch,
            global_batch_step=run.state.global_batch_step + 1,
            optimizer_step=run.optimization.optimizer_step,
            accumulation_index=accumulation_index,
            accumulation_batches=run.optimization.gradient_policy.accumulation_batches,
            rank=run.distributed.rank,
            world_size=run.distributed.world_size,
        )

    def _evaluation_context(
        self,
        run: Any,
        *,
        kind: str,
        phase_index: int,
        phase_epoch: int,
        epoch: int,
        batch: int,
        batches_total: int,
    ) -> EvaluationContext:
        return EvaluationContext(
            run_id=run.state.run_id,
            session_id=run.state.session_id,
            phase_index=run.state.phase_offset + phase_index,
            phase_epoch=phase_epoch,
            epoch=epoch,
            training_batch=batch,
            training_batches_total=batches_total,
            global_step=run.state.global_step,
            device=run.distributed.device,
            rank=run.distributed.rank,
            world_size=run.distributed.world_size,
            distributed_strategy=run.distributed,
            kind=kind,
        )

    def _evaluate(
        self,
        run: Any,
        phase: CompiledSupervisedPhase,
        datasets: DatasetRuntimeRegistry,
        context: EvaluationContext,
    ) -> EvaluationResult:
        with evaluation_rng(context.device):
            result = run.evaluation.evaluate(
                run.network, phase, datasets, context, forward=run.callable_network
            )
        run.metrics.record_evaluation(
            result,
            context=context,
            learning_rate=float(run.optimization.optimizer.param_groups[0]["lr"]),
        )
        if run.integrations.enabled:
            for source in result.sources.values():
                run.integrations.emit(
                    ValidationCompleted(
                        access=run.optimization.access(run.network),
                        total_loss=source.total_loss,
                        target_losses=source.target_losses,
                        evaluation_kind=context.kind,
                    )
                )
        return result

    def _check_pruning(self, run: Any) -> None:
        if pruning_requested(run.config, run.distributed):
            raise SystemExit(143)

    def _update_monitor(
        self,
        run: Any,
        result: EvaluationResult,
        phase: Any,
    ) -> float:
        run.state.last_validation_metric = None
        monitor = phase.evaluation_monitor
        if monitor is None or monitor.source not in result.sources:
            return float("nan")
        value = result.sources[monitor.source].total_loss
        if not math.isfinite(value):
            return value
        run.state.last_validation_metric = value

        def capture():
            weights = run.distributed.capture_model_state(run.network)
            return weights if run.distributed.rank == 0 else None

        run.state.selection = run.state.selection.observe(
            value,
            run.state.optimizer_step,
            monitor.direction,
            capture,
            phase_index=run.state.phase_offset + phase.index,
        )
        return value

    def _manifest(self, run, completion_reason, outputs):
        publish_run_report(
            run_report(
                run.config.outputs,
                run.checkpoints.publication_path,
                run.context,
                run.state.phase_commits,
                resume=run.config.run.recovery.resume,
                input_selection=run.dependencies.selection(),
                source_provenance=run.dependencies.identity,
                completion_reason=completion_reason,
                source_epoch=run.state.epoch,
                backbone_parent_revision_id=run.state.backbone_parent_revision_id,
                **outputs,
            ),
            run.config,
        )

    def _phase_artifacts(self, run, phase):
        return PhaseArtifacts.for_phase(
            run.config,
            phase.name,
            run.state.run_id,
            model_name=run.checkpoints.store.model_name,
        )

    def _stage_phase(self, run, index, phase, outcome):
        state = run.state
        selected = state.selection.select(
            phase,
            lambda: HandoffCandidate(
                state.last_validation_metric, state.optimizer_step, phase_index=index
            ),
        )
        artifacts = self._phase_artifacts(run, phase)
        following = run.checkpoints.publication.successor(
            run.plan.phases, state.phase_index, outcome
        )
        result = PhaseResult.from_phase(
            index,
            phase,
            phase.evaluation_monitor,
            stop_scope=outcome.stop_scope,
            completion_reason=outcome.completion_reason,
            selection=selected,
            clocks={
                "epochs": state.phase_epoch,
                "global_step": state.global_step,
                "optimizer_steps": state.optimizer_step,
            },
            provenance={"resolved_seed": phase.seed, "session_id": state.session_id},
        )
        checkpoint = run.checkpoints.publication.destination(
            run.config,
            artifacts,
            state.session_id,
            following,
            run.checkpoints.store.latest_path,
        )
        return PhaseCommit.create(result, checkpoint)

    def run(self, run: Any) -> RunResult:
        config = run.config
        state = run.state
        phases = run.plan.phases
        defer_ddp_gradient_sync = bool(
            isinstance(
                run.callable_network,
                torch.nn.parallel.DistributedDataParallel,
            )
            and len(run.datasets) == 1
        )
        pending: BatchUpdate | None = None
        weights = TokenAccumulation()
        last_identity: StepIdentity | None = None
        stop_requested = state.integration_stopped
        completion_reason = (
            "integration_requested_stop" if stop_requested else NORMAL_COMPLETION
        )
        metric_windows: dict[str, dict[str, Any]] = {}
        access = run.optimization.access(run.network)
        run.integrations.emit(ModelReady(access=access))
        run.optimization.zero_grad()
        boundary = capture_runtime_boundary(run)
        boundary_identity: StepIdentity | None = None
        update_failed = False

        def flush() -> None:
            nonlocal pending, weights, stop_requested
            nonlocal boundary, boundary_identity, update_failed
            if pending is None:
                return
            if last_identity is None:
                raise RuntimeError("Gradient accumulation has no dataset identity.")
            try:
                result = run.optimization.complete_step(
                    run.network,
                    last_identity,
                    run.integrations,
                    UpdatePolicy(
                        frozen_parameter_ids=run.datasets.resolve(
                            pending.dataset
                        ).frozen_parameter_ids,
                        gradient_divisor=weights.divisor,
                    ),
                    distributed=run.distributed,
                )
                state.optimizer_step = run.optimization.optimizer_step
                state.accumulation_index = 0
                pending = None
                weights = TokenAccumulation()
                state.integration_stopped |= bool(result.stop_requested)
                stop_requested = stop_requested or state.integration_stopped
                boundary = capture_runtime_boundary(run)
                boundary_identity = last_identity
            except BaseException:
                update_failed = True
                raise

        def flush_metrics(
            dataset_name: str, epoch: int, batch: int, batches_total: int
        ) -> None:
            window = metric_windows.pop(dataset_name, None)
            if window is None:
                return
            dataset = run.datasets.resolve(dataset_name)
            total, targets = run.loss.finalize_accounting(
                window["sums"], window["count"], dataset, allow_empty=True
            )
            if window.get("tokens"):
                items = int(window["count"].reshape(-1)[0].item())
                run.context.logger.info(
                    f"{dataset_name} rank {run.context.rank} processed {window['tokens']} transformer tokens "
                    f"and scored {items} items in {window['seconds']:.3f}s"
                )
            run.metrics.record_training(
                TrainingMetrics(
                    dataset=dataset_name,
                    part=window["part"],
                    epoch=epoch,
                    batch=batch,
                    batches_total=batches_total,
                    global_step=state.global_step,
                    window_batches=window["batches"],
                    total_loss=float(total.item()),
                    target_losses={
                        name: float(value.item()) for name, value in targets.items()
                    },
                    learning_rate=window["learning_rate"],
                    seconds_per_batch=window["seconds"] / window["batches"],
                )
            )

        current_epoch = max(
            1,
            state.epoch
            + (0 if state.phase_epoch and not state.phase_epoch_complete else 1),
        )
        current_batch = sum(state.iterator_positions.values())
        current_batches_total = 1

        def run_phase(transition):
            nonlocal access, pending, last_identity, committing
            nonlocal boundary, boundary_identity
            nonlocal current_epoch, current_batch, current_batches_total
            nonlocal stop_requested, completion_reason
            phase_index, phase = transition.index, transition.phase
            artifacts = self._phase_artifacts(run, phase)
            keep = phase.checkpoints.keep
            latest = phase.latest_checkpoints
            last_checkpoint = time.monotonic()
            batch_due = False

            def checkpoint_batch(position):
                nonlocal last_checkpoint, batch_due
                retained = artifacts.snapshot("batch", position, keep.batches)
                if retained:
                    for name in tuple(metric_windows):
                        flush_metrics(
                            name, current_epoch, current_batch, current_batches_total
                        )
                if (
                    retained
                    or batch_due
                    or timed_checkpoint_due(
                        run.distributed,
                        time.monotonic(),
                        last_checkpoint,
                        latest.minutes,
                    )
                ):
                    run.checkpoints.save(run, last_identity, retained=retained)
                    last_checkpoint = time.monotonic()
                    batch_due = False

            if (
                phase_index == state.phase_index
                and state.phase_epoch_complete
                and (
                    state.integration_stopped
                    or state.phase_epoch >= phase.budget.epochs
                    or state.stopping_state.get("triggered")
                )
            ):
                return PhaseOutcome(
                    None,
                    stop_scope(phase.stopping, state.stopping_state.get("triggered")),
                    completion_reason if stop_requested else None,
                )
            run.dependencies.revalidate()
            run.metrics.set_phase(phase)
            if phase_index != state.phase_index:
                # The previous commit remains authoritative until the handoff,
                # incoming optimizer and new loaders form one recovery point.
                committing = True
                previous = transition.previous
                if previous.handoff == "best":
                    selected = run.distributed.broadcast(state.selection.weights)
                    if selected is None:
                        raise ValueError(
                            f"{previous.name}: best handoff has no finite evaluation"
                        )
                    run.distributed.restore_model_state(run.network, selected)
                if not compatible_supervised_phases(
                    config, phase_index - 1, phase_index
                ):
                    state.selection = HandoffCandidate()
                state.stopping_state = {}
                state.last_validation_metric = None
                state.phase_has_labels = False
            phase_stopping = StoppingState(**state.stopping_state)
            phase_stop = phase_stopping.triggered
            datasets = (
                run.datasets
                if run.optimization_phase_index == phase_index
                else run.dataset_factory(phase)
            )
            sources = [
                build_source_runtime(source, datasets, phase)
                for source in phase.sources
            ]
            scheduler = SourceScheduler(phase, config.dataset_training)
            if phase_index == state.phase_index and state.source_scheduler_state:
                scheduler.load_state_dict(state.source_scheduler_state)
            start_epoch = (
                state.phase_epoch + (1 if state.phase_epoch_complete else 0)
                if phase_index == state.phase_index
                else 1
            )
            for phase_epoch in range(max(1, start_epoch), phase.budget.epochs + 1):
                resuming = (
                    state.phase_index == phase_index
                    and state.phase_epoch == phase_epoch
                    and not state.phase_epoch_complete
                    and bool(state.source_scheduler_state)
                )
                current_epoch = state.epoch if resuming else state.epoch + 1
                state.phase_index = phase_index
                state.phase_epoch = phase_epoch
                state.phase_epoch_complete = False
                if run.optimization_phase_index != phase_index:
                    run.start_phase(
                        phase,
                        datasets,
                        continue_optimizer=transition.continues_optimizer,
                    )
                    state.optimizer_step = run.optimization.optimizer_step
                    state.epoch = current_epoch
                    state.batch = 0
                    state.accumulation_index = 0
                    state.iterator_positions = {}
                    state.source_scheduler_state = scheduler.state_dict()
                    access = run.optimization.access(run.network)
                    run.optimization.optimizer.zero_grad(set_to_none=True)
                    boundary = capture_runtime_boundary(run)
                    boundary_identity = last_identity
                    committing = False
                if (
                    phase.evaluation
                    and phase.evaluation.before_phase
                    and phase_index not in state.initial_evaluated_phases
                ):
                    self._evaluate(
                        run,
                        phase,
                        datasets,
                        self._evaluation_context(
                            run,
                            kind="initial",
                            phase_index=phase_index,
                            phase_epoch=0,
                            epoch=current_epoch - 1,
                            batch=0,
                            batches_total=1,
                        ),
                    )
                    state.initial_evaluated_phases.append(phase_index)
                run.callable_network.train()
                current_batches_total, batches = scheduler.training_epoch(
                    phase_epoch, sources
                )
                epoch_start = (phase_epoch - 1) * current_batches_total
                current_batch = (
                    sum(state.iterator_positions.values()) if resuming else 0
                )
                if state.integration_stopped:
                    batches = ()
                for runtime_batch, source_state, prepared_update in _training_batches(
                    run, batches, scheduler, phase.accumulation_batches
                ):
                    self._check_pruning(run)
                    dataset = run.datasets.resolve(runtime_batch.dataset)
                    update = phase.batch_update(
                        pending,
                        dataset.name,
                        last_batch=current_batch + 1 >= current_batches_total,
                    )
                    position = epoch_start + current_batch + 1
                    if update.flush_before:
                        flush()
                        checkpoint_batch(position - 1)
                        if stop_requested:
                            completion_reason = "integration_requested_stop"
                            break
                    current_batch += 1
                    started = time.perf_counter()
                    prepared = (
                        next(prepared_update)
                        if prepared_update is not None
                        else run.loss.prepare_batch(
                            runtime_batch.batch, dataset, run.distributed.device
                        )
                    )
                    if phase.augmentation is not None:
                        prepared = augment_supervised(
                            prepared,
                            phase.augmentation,
                            run.optimization.optimizer_step,
                            transforms=dataset.interface,
                        )
                    dataset.metrics.training_batches += 1
                    identity = self._identity(
                        run, current_epoch, current_batch, update.accumulated - 1
                    )
                    prepared_event = BatchPrepared(
                        access=access,
                        identity=identity,
                        inputs=prepared.features,
                        targets=prepared.targets,
                        metadata=prepared.metadata,
                    )
                    if run.integrations.enabled:
                        run.integrations.emit(prepared_event)
                    gradient_sync_context = (
                        run.callable_network.no_sync()
                        if defer_ddp_gradient_sync and not update.step_after
                        else nullcontext()
                    )
                    with gradient_sync_context:
                        with run.precision.autocast():
                            trace = run.integrations.forward_trace(prepared_event)
                            output = supervised_forward(
                                run.callable_network,
                                prepared,
                                dataset,
                                trace=trace,
                            )
                            if run.integrations.enabled:
                                run.integrations.emit(
                                    ForwardCompleted(
                                        access=access,
                                        identity=identity,
                                        outputs=output.logits,
                                        captures={}
                                        if trace is None
                                        else dict(trace.captures),
                                    )
                                )
                            loss = run.loss.calculate(
                                output, prepared, dataset, run.network
                            )
                            if run.integrations.enabled:
                                run.integrations.emit(
                                    LossComputed(
                                        access=access,
                                        identity=identity,
                                        loss=loss.backward_loss.detach(),
                                        backward_loss=loss.backward_loss,
                                    )
                                )
                        backward_loss = loss.backward_loss
                        count = (
                            loss.global_count
                            if loss.global_count is not None
                            else loss.accounting_count
                        )
                        if not state.phase_has_labels:
                            state.phase_has_labels = readouts_for(dataset).has_labels(
                                count, dataset.learning.loss_weights or {}
                            )
                        if phase.accumulation_batches > 1 and prepared_update is None:
                            backward_loss = backward_loss * weights.weight(
                                int(count.item()), run.optimization.optimizer
                            )
                        run.optimization.accumulate(
                            backward_loss,
                            identity,
                            run.integrations,
                            run.network,
                        )
                    pending = update
                    last_identity = identity
                    state.epoch = current_epoch
                    state.batch = current_batch
                    state.global_batch_step = identity.global_batch_step
                    state.accumulation_index = update.accumulated - 1
                    state.source_scheduler_state = (
                        source_state or scheduler.state_dict()
                    )
                    position_key = f"{runtime_batch.dataset}.{runtime_batch.part}"
                    state.iterator_positions[position_key] = (
                        state.iterator_positions.get(position_key, 0) + 1
                    )
                    dataset.parts[runtime_batch.part].iterator_positions["training"] = (
                        state.iterator_positions[position_key]
                    )
                    window = metric_windows.setdefault(
                        dataset.name,
                        {
                            "sums": {
                                name: value.new_zeros(())
                                for name, value in loss.accounting_sums.items()
                            },
                            "count": torch.zeros_like(
                                loss.accounting_count,
                                dtype=next(iter(loss.accounting_sums.values())).dtype,
                            ),
                            "batches": 0,
                            "seconds": 0.0,
                            "part": runtime_batch.part,
                        },
                    )
                    for name, value in loss.accounting_sums.items():
                        window["sums"][name] += value
                    window["count"] += loss.accounting_count.to(window["count"].dtype)
                    if dataset.horizontal_tokens_per_sample:
                        size = prepared.metadata["attention_valid_mask"].size(0)
                        window["tokens"] = (
                            window.get("tokens", 0)
                            + size * dataset.horizontal_tokens_per_sample
                        )
                    window["learning_rate"] = float(
                        run.optimization.optimizer.param_groups[0]["lr"]
                    )
                    window["batches"] += 1
                    window["seconds"] += time.perf_counter() - started
                    if window["part"] != runtime_batch.part:
                        window["part"] = None
                    if window["batches"] >= (
                        config.run.logging.log_interval_batches or 10
                    ):
                        flush_metrics(
                            dataset.name,
                            current_epoch,
                            current_batch,
                            current_batches_total,
                        )
                    if update.step_after:
                        flush()
                    batch_due |= cadence_due(position, latest.batches)
                    if phase.evaluation and cadence_due(
                        position, phase.evaluation.interval_batches
                    ):
                        self._evaluate(
                            run,
                            phase,
                            datasets,
                            self._evaluation_context(
                                run,
                                kind="interval",
                                phase_index=phase_index,
                                phase_epoch=phase_epoch,
                                epoch=current_epoch,
                                batch=current_batch,
                                batches_total=current_batches_total,
                            ),
                        )
                        run.callable_network.train()
                    if update.step_after:
                        checkpoint_batch(position)
                    if stop_requested:
                        completion_reason = "integration_requested_stop"
                        break
                flush()
                for dataset_name in tuple(metric_windows):
                    flush_metrics(
                        dataset_name,
                        current_epoch,
                        current_batch,
                        current_batches_total,
                    )
                state.phase_epoch_complete = True
                evaluation = (
                    self._evaluate(
                        run,
                        phase,
                        datasets,
                        self._evaluation_context(
                            run,
                            kind="epoch_end",
                            phase_index=phase_index,
                            phase_epoch=phase_epoch,
                            epoch=current_epoch,
                            batch=current_batch,
                            batches_total=current_batches_total,
                        ),
                    )
                    if phase.evaluation_sources
                    and cadence_due(
                        phase_epoch,
                        phase.evaluation_interval_epochs,
                        final=phase_epoch == phase.budget.epochs,
                    )
                    else EvaluationResult()
                )
                if run.optimization.scheduler_policy.step_on == "epoch":
                    monitor = phase.evaluation_monitor
                    metric = (
                        evaluation.sources[monitor.source].total_loss
                        if monitor is not None and monitor.source in evaluation.sources
                        else None
                    )
                    boundary = replace(
                        boundary,
                        optimization_state=run.optimization.capture_boundary_state(
                            include_groups=True
                        ),
                    )
                    run.optimization.step_scheduler(metric)
                state.iterator_positions = {}
                if not state.integration_stopped:
                    state.source_scheduler_state = scheduler.state_dict()
                scheduler.log_epoch(run.context.logger, state.source_scheduler_state)
                monitored = self._update_monitor(run, evaluation, phase)
                phase_stop = phase_stopping.observe(
                    phase.stopping,
                    monitored,
                    phase.evaluation_monitor.direction
                    if phase.evaluation_monitor
                    else "min",
                    phase_epoch,
                )
                state.stopping_state = asdict(phase_stopping)
                if phase_stop:
                    state.plan_stopped = (
                        stop_scope(phase.stopping, phase_stop) == "end_plan"
                    )
                    stop_requested = state.plan_stopped
                    completion_reason = "early_stopping"
                boundary = capture_runtime_boundary(run)
                boundary_identity = last_identity
                retained_epoch = artifacts.snapshot("epoch", phase_epoch, keep.epochs)
                # A handoff already advances latest at this epoch. Only a
                # requested pin needs the pre-handoff recovery state as well.
                phase_ends = (
                    stop_requested or phase_stop or phase_epoch == phase.budget.epochs
                )
                handoff_due = phase_ends and (
                    config.run.recovery.save_final_checkpoint
                    or (
                        not stop_requested
                        and (
                            phase_index + 1 < len(phases)
                            or run.checkpoints.publication.following_phase is not None
                        )
                    )
                )
                if retained_epoch or (
                    not handoff_due and cadence_due(phase_epoch, latest.epochs)
                ):
                    run.checkpoints.save(
                        run,
                        last_identity,
                        retained=retained_epoch,
                    )
                    last_checkpoint = time.monotonic()
                if stop_requested or phase_stop:
                    break
            return PhaseOutcome(
                None,
                stop_scope(phase.stopping, phase_stopping.triggered),
                completion_reason if stop_requested else None,
            )

        committing = False

        def commit_phase(transition, outcome):
            nonlocal committing, boundary
            if not state.phase_has_labels:
                raise RuntimeError(
                    f"{transition.phase.name}: no valid labels were scored for any "
                    "positive-weight target during supervised training"
                )
            committing = True
            commit = self._stage_phase(
                run,
                state.phase_offset + transition.index,
                transition.phase,
                outcome,
            )
            state.phase_commits.append(commit)
            run.checkpoints.save(run, last_identity, commit=commit)
            boundary = capture_runtime_boundary(run)
            committing = False

        try:
            completion_reason = run_phases(
                phases,
                run_phase,
                commit_phase,
                start=len(state.phase_commits),
                stopped=state.plan_stopped
                and len(state.phase_commits) > state.phase_index,
                optimizer_continues=lambda view: view.optimizer_state == "continue",
                terminal_reason=(
                    "integration_requested_stop"
                    if state.integration_stopped
                    and state.phase_commits
                    and state.phase_commits[-1].result["completion_reason"]
                    == "integration_requested_stop"
                    else None
                ),
            )
        except BaseException:
            # Replay the entire unfinished accumulation group on recovery.
            # Flushing here would introduce an extra, partial optimizer step.
            run.optimization.zero_grad()
            if committing or update_failed:
                raise
            restore_runtime_boundary(run, boundary)
            if run.distributed.world_size == 1:
                run.checkpoints.save(run, boundary_identity)
            raise

        if not run.checkpoints.publication.standalone:
            reason = (
                "early_stopping"
                if state.stopping_state.get("triggered")
                else completion_reason
            )
            run.integrations.emit(RunCompleted(access=access, completion_reason=reason))
            return RunResult(
                reason,
                (),
                {},
            )
        run.distributed.barrier()
        result = RunResult(
            completion_reason, (), {"success": False, "reason": "nonzero_rank"}
        )
        if run.distributed.rank == 0:
            outputs = publish_training_outputs(
                config,
                run.checkpoints.publication_path,
                state.backbone_parent_revision_id,
                state.run_id,
                state.phase_commits[-1].result,
                selections=run.checkpoints.final_models,
            )
            self._manifest(run, completion_reason, outputs)
            result = RunResult(
                completion_reason, outputs["exports"], outputs["backbone_publication"]
            )
        run.integrations.emit(
            RunCompleted(access=access, completion_reason=completion_reason)
        )
        return result
