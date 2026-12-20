"""Actor-only GRPO runtime; checkpoints contain no live or reusable group."""

import statistics
from contextlib import ExitStack
from time import perf_counter

import torch
from loguru import logger

from sequifier.config.policy_plan import GRPOPhaseConfig
from sequifier.model.frozen_image_cache import (
    frozen_image_cache_scope,
    image_cache_statistics,
    release_image_cache_entries,
)
from sequifier.rl.environment import (
    adapter_identity,
    load_online_adapter,
    require_group_start,
)
from sequifier.rl.group_collection import GroupCollectionError
from sequifier.rl.grpo_collector import collect_groups
from sequifier.rl.grpo_update import update_grpo
from sequifier.rl.run_state import PhaseContext, PhaseSession, require_equal
from sequifier.rl.sequence_output import CollectedSequences
from sequifier.runtime.resource_accounting import allocation
from sequifier.training.sharded_images import allow_empty_image_batches


def validate_grpo_adapter(adapter, phase, exact):
    require_group_start(adapter, exact=exact)
    if phase.collection.parallel is not None:
        from sequifier.rl.simulator_workers import require_parallel_group_start

        require_parallel_group_start(adapter)


def _collection_failure(session, error, executed):
    # A peer can fail while this rank is collecting, idle, or already finished.
    # Only the interrupted collectors carry their local count on the exception.
    if isinstance(error, GroupCollectionError):
        executed = error.executed_actions
        reason = error.reason
    else:
        reason = str(error)
    if session.rounds.failure_reported:
        reason = None  # The originating rank reports the underlying error.
    reports = session.strategy.gather_objects((executed, reason))
    failures = "; ".join(
        f"rank {rank}: {message}"
        for rank, (_, message) in enumerate(reports)
        if message is not None
    )
    return GroupCollectionError(failures, sum(count for count, _ in reports))


def _collect_iteration(
    session, adapter, first_group, count, env_steps, restart_stream, *, workers, storage
):
    strategy = session.strategy
    per_rank, tail = divmod(count, strategy.world_size)
    owned = per_rank + int(strategy.rank < tail)
    start = first_group + strategy.rank * per_rank + min(strategy.rank, tail)
    buffer, executed = None, 0
    try:
        with session.rounds.scope():
            if owned:
                buffer, executed = collect_groups(
                    session.context,
                    adapter,
                    start,
                    owned,
                    session.transaction,
                    env_steps,
                    restart_stream,
                    workers=workers,
                    storage=storage,
                )
    except Exception as error:
        if strategy.world_size == 1:
            raise
        # All ranks must finish the inference failure exchange before counting.
        raise _collection_failure(session, error, executed) from error
    return buffer, int(strategy.sum(executed))


def _rollout_diagnostics(context, buffer):
    # Only the writer has a metrics object. All ranks must agree to gather.
    if not context.run.parent.run.logging.rollout_diagnostics:
        return None
    trajectories = buffer.trajectories if buffer else ()
    groups = buffer.groups if buffer else ()
    local = {
        "lengths": [len(t.actions) for t in trajectories],
        "cutoffs": [t.cutoff_reason for t in trajectories],
        "start_tokens": [group[0].start_token for group in groups],
    }
    gathered = context.strategy.gather_for_writer(local)
    if not gathered:
        return None
    return {key: [item for part in gathered for item in part[key]] for key in local}


def run_grpo_phase(context: PhaseContext[GRPOPhaseConfig, None]):
    actor, phase = context.actor.eval(), context.phase
    session = PhaseSession(context)
    strategy = session.strategy
    state = session.state
    sequences = CollectedSequences(context, state) if phase.collection.capture else None
    groups, env_steps = (state["groups"], state["env_steps"]) if state else (0, 0)
    restart_stream = state["restart_stream"] if state else 0
    if (
        not 0 <= groups <= phase.budget.groups
        or session.transaction
        != (groups + phase.collection.groups_per_iteration - 1)
        // phase.collection.groups_per_iteration
    ):
        raise ValueError("GRPO checkpoint is not a complete update/group boundary")
    if groups != min(
        session.transaction * phase.collection.groups_per_iteration, phase.budget.groups
    ):
        raise ValueError("GRPO checkpoint group counter is not a complete iteration")
    if (
        not groups * phase.collection.group_size
        <= env_steps
        <= groups * phase.collection.group_size * phase.collection.max_steps
    ):
        raise ValueError("GRPO environment clock exceeds authored bounds")
    actor.grpo_policy_version = session.transaction
    adapter = load_online_adapter(phase.collection.environment)
    resources = ExitStack()
    workers = None
    try:
        validate_grpo_adapter(adapter, phase, context.run.resume.mode == "exact")
        identity = adapter_identity(
            adapter, context.adapter_contract[f"{context.index}.training"]
        )
        if state:
            require_equal(state["adapter_identity"], identity, "grpo.adapter_identity")
            if context.run.resume.mode != "exact" and groups < phase.budget.groups:
                restart_stream += 1
                session.record_continuation(
                    mode="new_groups",
                    restart_stream=restart_stream,
                    trajectory_equivalent=False,
                )

        session.restore_random()
        # Multi-rank FSDP already connects empty frames across ranks.
        if not session.rounds.sharded or strategy.world_size == 1:
            resources.enter_context(allow_empty_image_batches(actor))
        # Register cleanup before collection or evaluation can fail. Both
        # optimizations are disabled for configurations that omit their opt-ins.
        resources.enter_context(
            frozen_image_cache_scope(
                actor,
                context.reference,
                phase.collection.image_feature_cache_bytes,
                rank=strategy.rank,
                world_size=strategy.world_size,
            )
        )
        parallel = phase.collection.parallel
        remaining = min(
            phase.collection.groups_per_iteration, phase.budget.groups - groups
        )
        local_groups = len(range(strategy.rank, remaining, strategy.world_size))
        if parallel is not None and local_groups:
            from sequifier.rl.simulator_workers import SimulatorWorkers

            workers = SimulatorWorkers(
                phase.collection.environment,
                min(
                    parallel.workers,
                    local_groups * phase.collection.group_size,
                ),
                parallel.timeout_seconds,
                parallel.threads_per_worker,
                identity,
            )
            resources.callback(workers.close)

        session.evaluate_initial(session.evaluate_online, adapter)
        while groups < phase.budget.groups and not session.stopping.triggered:
            count = min(
                phase.collection.groups_per_iteration, phase.budget.groups - groups
            )
            with allocation("rollout_storage") as storage:
                collection_start = perf_counter()
                if (
                    phase.budget.max_env_steps is not None
                    and env_steps
                    + count * phase.collection.group_size * phase.collection.max_steps
                    > phase.budget.max_env_steps
                ):
                    raise ValueError("complete GRPO groups exceed max_env_steps")
                buffer, executed = _collect_iteration(
                    session,
                    adapter,
                    groups,
                    count,
                    env_steps,
                    restart_stream,
                    workers=workers,
                    storage=storage,
                )
                collection_seconds = perf_counter() - collection_start
                update_start = perf_counter()
                if sequences is not None:
                    sequences.record(buffer)
                record = update_grpo(session, buffer)
                if actor.device.type == "cuda":
                    torch.cuda.synchronize(actor.device)
                update_seconds = perf_counter() - update_start
                session.collection_seconds += collection_seconds
                session.update_seconds += update_seconds
                env_steps += executed
                groups += count
                local_scores = [t.score for t in buffer.trajectories] if buffer else []
                scores = [
                    score
                    for part in strategy.gather_objects(local_scores)
                    for score in part
                ]
                diagnostics = _rollout_diagnostics(context, buffer)
                record.update(
                    {
                        "groups": groups,
                        "env_steps": env_steps,
                        "policy_version": actor.grpo_policy_version,
                        "collected_policy_version": session.transaction,
                        "score_mean": statistics.fmean(scores),
                        "score_std": statistics.pstdev(scores),
                        "zero_variance_groups": sum(
                            len(set(scores[i : i + phase.collection.group_size])) == 1
                            for i in range(0, len(scores), phase.collection.group_size)
                        ),
                        "buffer_bytes": int(
                            strategy.sum(buffer.estimated_bytes if buffer else 0)
                        ),
                        "simulator_workers": len(workers) if workers is not None else 1,
                        "rollout_inference_batch_size": parallel.inference_batch_size
                        if parallel
                        else 1,
                        "collection_seconds": collection_seconds,
                        "collection_env_steps_per_second": (
                            executed / collection_seconds
                        ),
                        "update_seconds": update_seconds,
                    }
                )
                del buffer, local_scores, scores

            def training_metrics():
                record.update(image_cache_statistics(actor, context.reference))
                release_image_cache_entries(actor, context.reference)
                return record

            session.complete_update(
                online=True,
                final=groups == phase.budget.groups,
                rollout_diagnostics=diagnostics,
                training=training_metrics,
                evaluate=lambda: session.evaluate_online(adapter),
                checkpoint=lambda: dict(
                    groups=groups,
                    env_steps=env_steps,
                    adapter_identity=identity,
                    restart_stream=restart_stream,
                    **(sequences.checkpoint() if sequences is not None else {}),
                ),
            )
            del diagnostics
            logger.debug(
                "GRPO iteration {}: {} steps, collection {:.2f}s ({:.1f} steps/s), "
                "update {:.2f}s",
                session.transaction,
                executed,
                collection_seconds,
                executed / collection_seconds,
                update_seconds,
            )
    finally:
        try:
            resources.close()
        finally:
            adapter.close()
    return session.finish(
        {
            "optimizer_steps": session.steps["actor"],
            "groups": groups,
            "env_steps": env_steps,
        },
        {
            "reference_binding": context.reference_identity,
            "adapter": identity,
        },
        collection=sequences,
    )
