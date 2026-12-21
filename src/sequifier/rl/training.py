"""Imitation learning from recorded joint actions, including return conditioning."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial

import torch

from sequifier.config.policy_plan import PolicyImitationPhaseConfig
from sequifier.io.actions import action_batch, transfer_actions
from sequifier.io.batch import SequifierInputs
from sequifier.io.policy_window import PolicyWindowView
from sequifier.io.tensors import TensorRecord
from sequifier.rl.batch_order import BatchOrder
from sequifier.rl.batching import batches as minibatches
from sequifier.rl.imitation_loss import ImitationLoss, horizon_targets
from sequifier.rl.metric_accounting import DeviceMetrics, MetricAccounting
from sequifier.rl.offline_data import OfflineData
from sequifier.rl.run_state import PhaseContext, PhaseSession
from sequifier.rl.window_storage import device_batch
from sequifier.training.augmentation import (
    augment_history,
    noisy_features,
    sample_lookback,
)


def action_nll(actor, batch):
    actions = {name: value[:, -1] for name, value in batch.targets.items()}
    return -actor.evaluate_actions(
        batch.model_inputs.to(actor.device), transfer_actions(actions, actor.device)
    ).float()


@dataclass(frozen=True)
class DecisionBatch(TensorRecord):
    history: SequifierInputs
    actions: dict[str, torch.Tensor]
    remaining: torch.Tensor
    elapsed: torch.Tensor
    previous: dict[str, torch.Tensor] | None = None

    def to(self, device):
        return type(self)(
            self.history.to(device),
            transfer_actions(self.actions, device),
            self.remaining.to(device, non_blocking=True),
            self.elapsed.to(device, non_blocking=True),
            transfer_actions(self.previous, device) if self.previous else None,
        )


def decision_batch(
    dataset, indices, *, baseline_position=None, lookback=None, sources=()
):
    view = PolicyWindowView(dataset.config)
    histories, labels, remaining, elapsed = [], [], [], []
    previous = {
        action: []
        for action in dataset.config.previous_action_inputs.values()
        if baseline_position is not None
        and dataset.config.actions[action].type == "real"
    }
    for index in indices:
        episode, step = dataset.locate(index)
        actions, returns = dataset._episode_labels(episode)
        sequence = dataset.episodes[episode]
        rows = view.episode_rows(sequence, step, returns)
        histories.append(augment_history(rows, sequence, step, lookback))
        labels.append(horizon_targets(actions, step, sources))
        if previous and baseline_position is not None:
            history = histories[-1].previous
            prior = (
                history[baseline_position]
                if len(history) >= -baseline_position
                else None
            )
            for name, values in previous.items():
                values.append(float(prior[name]) if prior else float("nan"))
        elapsed.append(step)
        remaining.append(len(actions) - step)
    return DecisionBatch(
        view.batch(histories),
        action_batch(labels, dataset.config, omit_missing=True),
        torch.tensor(remaining),
        torch.tensor(elapsed),
        {
            name: torch.tensor(values, dtype=torch.float64)
            for name, values in previous.items()
        }
        if previous
        else None,
    )


def decision_losses(actor, batch, objective, positions=None):
    objective = partial(objective, elapsed=batch.elapsed)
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
def training_scores(
    actor,
    data,
    indices,
    objective,
    augmentation=None,
    step=0,
    accounting=None,
    checks=None,
):
    lookback = sample_lookback(augmentation)
    distance = lookback[1] if lookback else None
    sources = objective.sources(distance)
    records = (
        data.windows.batch(indices, lookback=lookback, sources=sources)
        if data.windows is not None
        else decision_batch(data.training, indices, lookback=lookback, sources=sources)
    )
    with device_batch(records, actor.device) as batch:
        if augmentation is not None:
            history = batch.history
            inputs = noisy_features(
                history.inputs,
                history.metadata,
                augmentation,
                step,
                observation_columns=actor.config.observation_columns,
            )
            batch = replace(batch, history=replace(history, inputs=inputs))
        positions = (batch.rows, batch.positions) if data.windows is not None else None
        measured = partial(
            objective, accounting=accounting, lookback=distance, checks=checks
        )
        yield decision_losses(actor, batch, measured, positions)


@torch.no_grad()
def imitation_accounting(actor, dataset, indices, batch_size, objective, lookback=None):
    accounting = MetricAccounting()
    distance = lookback[1] if lookback else None
    sources = objective.sources(distance)
    for group in minibatches(indices, batch_size):
        batch = decision_batch(
            dataset,
            group,
            sources=sources,
            lookback=lookback,
            baseline_position=actor.config.decision_position
            if objective.criterion is not None
            else None,
        )
        with device_batch(batch, actor.device) as device:
            decision_losses(
                actor,
                device,
                partial(
                    objective,
                    accounting=accounting,
                    previous=device.previous,
                    lookback=distance,
                ),
            )
    return accounting


def run_imitation_phase(context: PhaseContext[PolicyImitationPhaseConfig, OfflineData]):
    actor, phase, data = context.actor.train(), context.phase, context.data
    objective = ImitationLoss(
        phase.loss,
        actor.config.actions,
        class_share_columns=context.run.class_share_columns,
    )
    session = PhaseSession(context)
    state = session.state
    training = data.training if data.windows is None else data.windows
    batches = BatchOrder(
        len(training),
        phase.batch_size * phase.accumulation_batches,
        context.identity.sampling_seed,
        sample=training.sampler if phase.sampling_order == "episode_grouped" else None,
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
        validation = data.validation
        evaluation = phase.evaluation
        assert validation is not None and evaluation is not None
        lookback = phase.evaluation_lookback
        actor.eval()
        try:
            session.evaluate_sources(
                len(validation),
                lambda indices: imitation_accounting(
                    actor,
                    validation,
                    indices,
                    evaluation.batch_size,
                    objective,
                    lookback,
                ),
                epochs_completed=batches.epoch,
                **record,
            )
        finally:
            actor.train()

    session.epoch = batches.epoch
    session.evaluate_initial(evaluate)
    fields = DeviceMetrics()
    while batches.epoch < phase.budget.epochs and not session.stopping.triggered:
        session.epoch = batches.epoch + 1
        position = batches.position
        group = batches.next()
        session.zero_grad()
        checks = []
        count = (
            len(group) if data.windows is None else data.windows.decision_count(group)
        )
        for microbatch in minibatches(group, phase.batch_size):
            indices, scale = session.partition(microbatch, position)
            position += len(microbatch)
            with training_scores(
                actor,
                data,
                indices,
                objective,
                phase.augmentation,
                session.steps["actor"],
                accounting=fields if scale else None,
                checks=checks,
            ) as scores:
                loss = scores.sum() * scale / count
                checks.append(torch.isfinite(loss.detach()))
                session.optimization["actor"].backward(loss)
                del scores
        checks.extend(fields.finite_checks())
        session.step(loss_checks=[flag.to(actor.device) for flag in checks])
        session.complete_update(
            final=batches.epoch == phase.budget.epochs,
            epoch_end=batches.position == 0,
            training={"scored_decisions": count},
            fields=fields,
            evaluate=evaluate,
            checkpoint=lambda: {"batch_order": batches.state_dict()},
        )
    return session.finish(
        {"optimizer_steps": session.steps["actor"], "epochs": batches.epoch},
        {"data": data.contract},
    )
