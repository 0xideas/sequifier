"""Fixed-dataset categorical IQL as a phase-local actor/value/twin-Q runtime."""

import math
from functools import partial
from typing import cast

import torch
from torch import nn
from torch.distributed.tensor import DTensor

from sequifier.artifacts.state_dict import canonicalize_state_dict
from sequifier.config.policy_plan import ImitationLossConfig, IQLPhaseConfig
from sequifier.io.tensors import all_finite
from sequifier.rl.batching import batches as minibatches
from sequifier.rl.imitation_loss import ImitationLoss
from sequifier.rl.metric_accounting import DeviceMetrics, MetricAccounting
from sequifier.rl.offline_data import OfflineData
from sequifier.rl.run_state import PhaseContext, PhaseSession
from sequifier.rl.window_storage import device_batch


class TwinQ(nn.ModuleList):
    def forward(self, inputs, actions):
        return self[0](inputs, actions), self[1](inputs, actions)


def build_iql_roles(actor, phase, *, metadata_only, restoring):
    from sequifier.rl.models import critic_history_options, make_iql_models
    from sequifier.rl.phase_optimization import PhaseRoles

    history = critic_history_options(
        actor, phase, metadata_only=metadata_only, restoring=restoring
    )
    value, q1, q2, targets = make_iql_models(
        actor.execution_config, actor.interface_name, actor.config.actions, **history
    )
    return PhaseRoles(
        {
            "actor": actor.network,
            "value": value.eval(),
            "critic": TwinQ([q1, q2]).eval(),
        },
        {f"target_q{i}": target.eval() for i, target in enumerate(targets, 1)},
        {
            "value": ["head"],
            "q1": ["action_embedding", "head"],
            "q2": ["action_embedding", "head"],
        },
    )


def _polyak(target, source, rate):
    with torch.no_grad():
        parameters = canonicalize_state_dict(dict(source.named_parameters()))
        targets = canonicalize_state_dict(dict(target.named_parameters()))
        if targets.keys() != parameters.keys():
            raise ValueError("IQL online and target parameter names differ")
        for name, target_parameter in targets.items():
            parameter = parameters[name]
            if target_parameter.shape != parameter.shape:
                raise ValueError(f"Incompatible target parameter {name}")
            if isinstance(parameter, DTensor) != isinstance(target_parameter, DTensor):
                raise ValueError(f"Incompatible target shard {name}")
            if isinstance(parameter, DTensor) and (
                not isinstance(target_parameter, DTensor)
                or parameter.placements != target_parameter.placements
                or parameter.device_mesh != target_parameter.device_mesh
            ):
                raise ValueError(f"Incompatible target shard {name}")
            if isinstance(target_parameter, DTensor) and isinstance(parameter, DTensor):
                target_parameter.to_local().lerp_(parameter.to_local(), rate)
            else:
                target_parameter.lerp_(parameter, rate)
        buffers = canonicalize_state_dict(dict(source.named_buffers()))
        for name, target_buffer in canonicalize_state_dict(
            dict(target.named_buffers())
        ).items():
            target_buffer.copy_(buffers[name])


def score_actions(actor, batch, objective, accounting):
    return actor.role_call(
        batch.current,
        batch.action,
        imitation_loss=partial(objective, accounting=accounting),
        remaining=torch.ones_like(batch.reward, dtype=torch.long),
    )


@torch.no_grad()
def iql_accounting(session, dataset, positions, objective):
    actor, phase = session.context.actor, session.context.phase
    value, critic = session.calls["value"], session.calls["critic"]
    accounting = MetricAccounting()
    for indices in minibatches(positions, phase.evaluation.batch_size):
        with device_batch(dataset.batch(indices), actor.device) as batch:
            v = value(batch.current)
            q = torch.minimum(*critic(batch.current, batch.action))
            score_actions(actor, batch, objective, accounting)
            successor_value = torch.zeros_like(v)
            if batch.bootstrap.any():
                successor_value[batch.bootstrap] = value(
                    batch.successor.select_rows(batch.bootstrap)
                )
            residual = (q - batch.reward - phase.gamma * successor_value).abs()
            for name, tensor in (
                ("bellman_residual", residual),
                ("value", v),
                ("q_min", q),
            ):
                accounting.add(f"validation_{name}", tensor.sum(), tensor.numel())
    return accounting


def run_iql_phase(context: PhaseContext[IQLPhaseConfig, OfflineData]):
    actor, phase = context.actor.eval(), context.phase
    data = context.data.prepare_transitions()
    session = PhaseSession(context)
    objective = ImitationLoss(
        ImitationLossConfig(),
        actor.config.actions,
        class_share_columns=context.run.class_share_columns,
    )
    value = session.calls["value"]
    critic = session.calls["critic"]
    q1, q2 = cast(TwinQ, session.modules["critic"])
    targets = session.calls["target_q1"], session.calls["target_q2"]
    if not 0 <= session.transaction <= phase.budget.iterations:
        raise ValueError("IQL checkpoint exceeds phase update budget")
    if any(steps != session.transaction for steps in session.steps.values()):
        raise ValueError("IQL optimizer clocks disagree with committed updates")

    def evaluate(**record):
        validation = data[1]
        assert validation is not None
        session.evaluate_sources(
            len(validation),
            lambda indices: iql_accounting(session, validation, indices, objective),
            **record,
        )

    session.evaluate_initial(evaluate)
    for update in range(session.transaction + 1, phase.budget.iterations + 1):
        if session.stopping.triggered:
            break
        indices = torch.randint(
            len(data[0]), (phase.batch_size,), generator=session.sampler
        )
        indices, scale = session.partition(indices)
        scale *= len(indices) / phase.batch_size
        fields = DeviceMetrics()
        with device_batch(data[0].batch(indices), actor.device) as batch:
            with torch.no_grad():
                qbar = torch.minimum(
                    targets[0](batch.current, batch.action),
                    targets[1](batch.current, batch.action),
                )
                old_v = value(batch.current)
                advantage = qbar - old_v
                weight = torch.exp(
                    (phase.inverse_temperature * advantage).clamp(
                        max=math.log(phase.max_advantage_weight)
                    )
                )
                successor_value = torch.zeros_like(old_v)
                if session.strategy.sum(int(batch.bootstrap.any())):
                    if batch.bootstrap.any():
                        successor_value[batch.bootstrap] = value(
                            batch.successor.select_rows(batch.bootstrap)
                        )
                    else:
                        value(batch.current)
                target = batch.reward + phase.gamma * successor_value
            delta = qbar - value(batch.current)
            v_loss = (
                torch.where(delta < 0, 1 - phase.expectile, phase.expectile)
                * delta.square()
            ).mean()
            first, second = critic(batch.current, batch.action)
            q_loss = ((first - target).square() + (second - target).square()).mean()
            action_nll = score_actions(
                actor, batch, objective, fields if scale else None
            )
            actor_loss = (weight * action_nll).mean()
            losses = {"value": v_loss, "critic": q_loss, "actor": actor_loss}
            # Every rank must agree before entering the first backward collective.
            valid = all_finite(losses.values()) and all(fields.finite_checks())
            if session.strategy.sum(int(not valid)):
                for role, loss in losses.items():
                    if not torch.isfinite(loss):
                        raise ValueError(f"non-finite IQL {role} objective")
                if not valid:
                    raise ValueError("non-finite IQL action metrics")
                raise ValueError("non-finite IQL loss or metric on another rank")
            session.zero_grad()
            for role, loss in losses.items():
                session.optimization[role].backward(loss * scale)
            del batch
        session.step()
        _polyak(session.networks["target_q1"], q1, phase.target_update_rate)
        _polyak(session.networks["target_q2"], q2, phase.target_update_rate)

        accounting = fields.take()
        if scale:
            diagnostics = {f"{role}_loss": loss for role, loss in losses.items()}
            diagnostics.update(
                advantage_mean=advantage.mean(),
                weight_mean=weight.mean(),
                weight_cap_fraction=(weight >= phase.max_advantage_weight)
                .float()
                .mean(),
            )
            for name, mean in diagnostics.items():
                accounting.add(name, float(mean.detach()) * len(indices), len(indices))
        session.complete_update(
            final=update == phase.budget.iterations,
            training={
                **accounting.reduced(session.strategy).observation(actor),
                "scored_decisions": phase.batch_size,
            },
            evaluate=evaluate,
        )
    return session.finish(
        session.optimizer_clocks(),
        {"data": context.data.contract},
    )
