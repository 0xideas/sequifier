"""Preflight scheduler budgets using the same source ordering as training."""

from itertools import repeat

from sequifier.runtime.plan import continuation_groups
from sequifier.training.plan import SupervisedRunPlan
from sequifier.training.runtime import SourceScheduler


def _phase_update_budget(config, parts, phase):
    sources = []
    for source in phase.sources:
        batches = sum(
            parts[source.dataset][part].factory.count_batches(phase.loading, "training")
            for part in source.parts
        )
        sources.append((source.dataset, batches))
    scheduler = SourceScheduler(phase, config.dataset_training)
    total_batches = sum(count for _, count in sources)
    kept = set(phase.checkpoints.keep.batches)
    if kept and max(kept) > total_batches * phase.budget.epochs:
        raise ValueError(
            f"{phase.name}: checkpoints.keep.batches exceeds the phase budget"
        )
    since_snapshot = 0
    updates = 0
    for epoch in range(1, phase.budget.epochs + 1):
        pending = None
        streams = [repeat(dataset, count) for dataset, count in sources]
        for batch, dataset in enumerate(scheduler.iter_epoch(epoch, streams), 1):
            since_snapshot += 1
            update = phase.batch_update(
                pending,
                dataset,
                last_batch=batch == total_batches,
                batches_since_snapshot=since_snapshot,
            )
            position = (epoch - 1) * total_batches + batch
            if position in kept and not update.step_after:
                raise ValueError(
                    f"{phase.name}: retained batch {position} falls inside gradient accumulation"
                )
            updates += int(update.flush_before) + int(update.step_after)
            pending = None if update.step_after else update
            if update.snapshot:
                since_snapshot = 0
    return updates


def resolve_scheduler_budgets(plan, config, parts):
    """Resolve applied-update budgets, including dataset-boundary flushes."""
    views = list(plan.phases)
    for start, group in continuation_groups(views):
        needs_budget = [
            phase.optimization["model"].scheduler.name == "OneCycleLR"
            and phase.optimization["model"].scheduler_step_on == "optimizer_step"
            and not phase.optimization["model"].has_update_budget_override
            for phase in group
        ]
        count_updates = any(needs_budget)
        budget = sum(
            _phase_update_budget(config, parts, phase)
            for phase in group
            if count_updates or phase.checkpoints.keep.batches
        )
        for index, (phase, resolve) in enumerate(zip(group, needs_budget), start):
            if not resolve:
                continue
            role = phase.optimization["model"]
            optimization = {**phase.optimization, "model": role.resolve_budget(budget)}
            views[index] = phase.model_copy(update={"optimization": optimization})
        if len(group) > 1:
            settings = (
                phase.optimization["model"].compatibility_settings()
                for phase in views[start : start + len(group)]
            )
            first = next(settings)
            if any(other != first for other in settings):
                raise ValueError(
                    "optimizer continuation requires identical effective role optimization settings"
                )
    return SupervisedRunPlan(tuple(views))
