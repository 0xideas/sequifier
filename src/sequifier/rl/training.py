"""Imitation learning from recorded joint actions, including return conditioning."""

import time
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from sequifier.config.policy_plan import PolicyImitationPhaseConfig
from sequifier.io.actions import action_batch
from sequifier.io.batch import SequifierInputs
from sequifier.io.policy_window import PolicyWindowView
from sequifier.io.tensors import TensorRecord
from sequifier.rl.batch_order import BatchOrder
from sequifier.rl.batching import batches as minibatches
from sequifier.rl.imitation_loss import ImitationLoss
from sequifier.rl.offline_data import OfflineData
from sequifier.rl.run_state import PhaseContext, PhaseSession
from sequifier.rl.window_storage import device_batch


def action_nll(actor, batch):
    return _action_nll(actor, batch.to(actor.device))


def _action_nll(actor, batch):
    actions = {name: value[:, -1] for name, value in batch.targets.items()}
    return -actor.evaluate_actions(batch.model_inputs, actions).float()


@dataclass(frozen=True)
class DecisionBatch(TensorRecord):
    history: SequifierInputs
    actions: dict[str, torch.Tensor]
    remaining: torch.Tensor


def decision_batch(dataset, indices):
    view = PolicyWindowView(dataset.config)
    histories, labels, remaining = [], [], []
    for index in indices:
        episode, step = dataset.locate(index)
        actions, returns = dataset._episode_labels(episode)
        histories.append(view.episode_rows(dataset.episodes[episode], step, returns))
        labels.append(actions[step])
        remaining.append(dataset.episodes.metadata(episode).length - step)
    return DecisionBatch(
        view.batch(histories),
        action_batch(labels, dataset.config, omit_missing=True),
        torch.tensor(remaining),
    )


def decision_losses(actor, batch, objective, positions=None):
    if actor.role_call is None:
        distribution = actor.distribution(batch.history, positions=positions)
        return objective(distribution, batch.actions, batch.remaining)
    return actor.role_call(
        batch.history,
        batch.actions,
        positions=positions,
        imitation_loss=objective,
        remaining=batch.remaining,
    )


@contextmanager
def training_scores(actor, data, indices, objective):
    if data.windows is not None:
        with device_batch(data.windows.batch(indices), actor.device) as batch:
            yield decision_losses(
                actor, batch, objective, (batch.rows, batch.positions)
            )
    else:
        with device_batch(
            decision_batch(data.training, indices), actor.device
        ) as batch:
            yield decision_losses(actor, batch, objective)


@torch.no_grad()
def evaluate_imitation(actor, dataset, batch_size, objective, strategy=None):
    actor.eval()
    total = 0.0
    indices = (
        range(strategy.rank, len(dataset), strategy.world_size)
        if strategy
        else range(len(dataset))
    )
    for indices in minibatches(indices, batch_size):
        with device_batch(decision_batch(dataset, indices), actor.device) as batch:
            total += float(decision_losses(actor, batch, objective).sum())
            del batch
    return total / len(dataset)


def run_imitation_phase(context: PhaseContext[PolicyImitationPhaseConfig, OfflineData]):
    actor, phase, data = context.actor.eval(), context.phase, context.data
    objective = ImitationLoss(phase.loss, actor.config.actions)
    session = PhaseSession(context)
    state = session.state
    training = data.training if data.windows is None else data.windows
    batches = BatchOrder(
        len(training),
        phase.batch_size * phase.accumulation_batches,
        context.identity.sampling_seed,
        sample=training.sampler,
        state=state["batch_order"] if state else None,
    )
    if (
        batches.epoch > phase.budget.epochs
        or session.transaction != batches.transactions
        or session.steps["actor"] != session.transaction
    ):
        raise ValueError(
            "imitation learning checkpoint epoch/transaction clocks disagree"
        )
    if batches.epoch == phase.budget.epochs and batches.order is not None:
        raise ValueError(
            "completed imitation learning checkpoint has a live sampler order"
        )

    def evaluate(**record):
        started = time.monotonic()
        with session.rounds.scope():
            score = evaluate_imitation(
                actor,
                data.validation,
                phase.evaluation.batch_size,
                objective,
                session.strategy,
            )
        score = session.strategy.sum(score)
        session.record_evaluation(
            score,
            elapsed_seconds=time.monotonic() - started,
            epochs_completed=batches.epoch,
            **record,
            **{phase.evaluation.monitor.metric: score},
        )

    session.epoch = batches.epoch
    session.evaluate_initial(evaluate)
    while batches.epoch < phase.budget.epochs and not session.stopping.triggered:
        session.epoch = batches.epoch + 1
        position = batches.position
        group = batches.next()
        session.zero_grad()
        total = 0.0
        count = (
            len(group) if data.windows is None else data.windows.decision_count(group)
        )
        for microbatch in minibatches(group, phase.batch_size):
            indices, scale = session.partition(microbatch, position)
            position += len(microbatch)
            with training_scores(actor, data, indices, objective) as scores:
                loss = scores.sum() * scale / count
                if not torch.isfinite(loss):
                    raise ValueError("non-finite imitation learning action loss")
                session.optimization["actor"].backward(loss)
                total += float(loss.detach())
                del scores
        session.step()
        session.complete_update(
            final=batches.epoch == phase.budget.epochs,
            training={
                f"training_{phase.loss.metric}": session.strategy.sum(total)
                / session.strategy.world_size,
                "scored_decisions": count,
            },
            evaluate=evaluate,
            checkpoint=lambda: {"batch_order": batches.state_dict()},
        )
    return session.finish(
        {"optimizer_steps": session.steps["actor"], "epochs": batches.epoch},
        {"data": data.contract},
    )
