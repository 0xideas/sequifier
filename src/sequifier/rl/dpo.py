"""Canonical sigmoid DPO with bounded differentiable sequence scoring."""

import torch
from torch.nn import functional as F

from sequifier.config.policy_plan import DPOPhaseConfig
from sequifier.io.preference_dataset import PreferenceData
from sequifier.rl.batch_order import BatchOrder
from sequifier.rl.batching import batches as minibatches
from sequifier.rl.metric_accounting import MetricAccounting
from sequifier.rl.run_state import PhaseContext, PhaseSession
from sequifier.rl.scoring import score_chunk, sequence_batches


def dpo_loss(chosen, rejected, reference_chosen, reference_rejected, beta):
    margin = (chosen.float() - rejected.float()) - (
        reference_chosen.float() - reference_rejected.float()
    )
    loss = -F.logsigmoid(beta * margin)
    if not torch.isfinite(margin).all() or not torch.isfinite(loss).all():
        raise ValueError("non-finite DPO margin/loss")
    return loss, margin


def pair_scores(actor, reference, dataset, pair, chunk_size, rounds=(None, None)):
    actor_scores, reference_scores = [], []
    for span, count in zip((pair.chosen, pair.rejected), rounds, strict=True):
        policy_chunks, reference_chunks = [], []
        for batch in sequence_batches(
            actor, dataset.episode(span), span.start, span.end, chunk_size, rounds=count
        ):
            policy_chunks.append(score_chunk(actor, *batch).sum())
            reference_chunks.append(score_chunk(reference, *batch).sum())
            del batch
        actor_scores.append(torch.stack(policy_chunks).sum())
        reference_scores.append(torch.stack(reference_chunks).sum())
    return actor_scores[0], actor_scores[1], reference_scores[0], reference_scores[1]


def record_pair(accounting, prefix, pair, loss, margin):
    values = dict(
        dpo_loss=loss,
        margin=margin,
        preference_accuracy=margin > 0,
        chosen_length=pair.chosen.end - pair.chosen.start,
        rejected_length=pair.rejected.end - pair.rejected.start,
    )
    for name, value in values.items():
        accounting.add(f"{prefix}_{name}", value, 1)


@torch.no_grad()
def dpo_accounting(actor, reference, dataset, phase, positions):
    accounting = MetricAccounting()
    for index in positions:
        pair = dataset.pairs[index]
        loss, margin = dpo_loss(
            *pair_scores(actor, reference, dataset, pair, phase.scoring_chunk_size),
            phase.beta,
        )
        record_pair(accounting, "validation", pair, loss, margin)
    return accounting


def evaluate_dpo(actor, reference, dataset, phase, strategy=None):
    indices = (
        range(strategy.rank, len(dataset), strategy.world_size)
        if strategy
        else range(len(dataset))
    )
    accounting = dpo_accounting(actor, reference, dataset, phase, indices)
    return {
        name.removeprefix("validation_"): total / len(dataset)
        for (name, _), (total, _) in accounting.totals.items()
    }


def run_dpo_phase(context: PhaseContext[DPOPhaseConfig, PreferenceData]):
    actor, phase, data, reference = (
        context.actor.eval(),
        context.phase,
        context.data,
        context.reference,
    )
    if reference is None:
        raise ValueError("DPO requires a frozen reference actor")
    session = PhaseSession(context)
    state = session.state
    if not 0 <= session.transaction <= phase.budget.iterations:
        raise ValueError("DPO checkpoint exceeds authored update budget")
    batches = BatchOrder(
        len(data.training),
        phase.batch_size * phase.accumulation_batches,
        context.identity.sampling_seed,
        state=state["batch_order"] if state else None,
    )
    if (
        session.transaction != batches.transactions
        or session.steps["actor"] != session.transaction
    ):
        raise ValueError("DPO sampler position disagrees with optimizer transaction")

    def evaluate(**record):
        session.evaluate_sources(
            len(data.validation),
            lambda indices: dpo_accounting(
                actor, reference, data.validation, phase, indices
            ),
            **record,
        )

    session.evaluate_initial(evaluate)
    for update in range(session.transaction + 1, phase.budget.iterations + 1):
        if session.stopping.triggered:
            break
        position = batches.position
        group = batches.next()
        session.zero_grad()
        accounting = MetricAccounting()
        width = session.strategy.world_size
        chunk_size = phase.scoring_chunk_size
        for indices in minibatches(group, width):
            rank = (session.strategy.rank - position) % width
            position += len(indices)
            pairs = [data.training.pairs[index] for index in indices]
            pair = pairs[rank] if rank < len(pairs) else pairs[0]
            scale = width / len(group) if rank < len(pairs) else 0.0
            spans = (pair.chosen, pair.rejected)
            rounds = [
                max(
                    (span.end - span.start + chunk_size - 1) // chunk_size
                    for span in alternatives
                )
                for alternatives in (
                    [p.chosen for p in pairs],
                    [p.rejected for p in pairs],
                )
            ]

            with torch.no_grad():
                chosen, rejected, ref_chosen, ref_rejected = pair_scores(
                    actor, reference, data.training, pair, chunk_size, rounds
                )
                loss, margin = dpo_loss(
                    chosen, rejected, ref_chosen, ref_rejected, phase.beta
                )
                coefficient = -phase.beta * torch.sigmoid(-phase.beta * margin) * scale
                if scale:
                    record_pair(accounting, "training", pair, loss, margin)
            for side, sign in enumerate((1, -1)):
                span = spans[side]
                for batch in sequence_batches(
                    actor,
                    data.training.episode(span),
                    span.start,
                    span.end,
                    chunk_size,
                    rounds=rounds[side],
                ):
                    chunk = score_chunk(actor, *batch)
                    session.optimization["actor"].backward(
                        sign * coefficient * chunk.sum()
                    )
                    del batch, chunk
        session.step()
        session.complete_update(
            final=update == phase.budget.iterations,
            training={
                **accounting.reduced(session.strategy).observation(actor),
                "scored_pairs": len(group),
            },
            evaluate=evaluate,
            checkpoint=lambda: {"batch_order": batches.state_dict()},
        )
    return session.finish(
        {"optimizer_steps": session.steps["actor"]},
        {"data": data.contract, "reference_weight_hash": context.reference_identity},
    )
