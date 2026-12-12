"""Per-decision imitation learning losses over the actor's executable action fields."""

import torch

from sequifier.config.policy_plan import ActionHorizon
from sequifier.io.preprocessing import normalize_values
from sequifier.training.criteria import unreduced_criterion


class ImitationLoss:
    def __init__(self, config, actions, *, class_share_columns=()):
        self.class_share_columns = frozenset(class_share_columns)
        self.config = config
        self.horizons = config.horizons or [ActionHorizon(fields=list(actions))]
        self.offsets = {
            name: offset
            for offset, horizon in enumerate(self.horizons)
            for name in horizon.fields
        }
        if self.offsets.keys() != actions.keys():
            raise ValueError(
                "imitation learning horizons must cover exactly the actor's fields"
            )
        self.criterion = None
        if config.criterion != "NLLLoss":
            if any(field.type != "real" for field in actions.values()):
                raise ValueError(
                    f"{config.criterion} requires continuous action fields"
                )
            if config.coordinates == "unit_interval" and any(
                field.lower is None or field.upper is None for field in actions.values()
            ):
                raise ValueError("unit_interval requires two finite bounds per action")
            self.criterion = unreduced_criterion(config.criterion)

    def _coordinates(self, value, name, distribution):
        if self.config.coordinates == "unit_interval":
            field = distribution.plan.fields[name].spec
            return (value - field.lower) / (field.upper - field.lower)
        if name in distribution.statistics:
            return normalize_values(value, distribution.statistics[name])
        return value

    def __call__(
        self, distribution, actions, remaining, *, accounting=None, previous=None
    ):
        evaluating = not torch.is_grad_enabled()
        metric = ("validation_" if evaluating else "training_") + self.config.metric
        expert = distribution.plan.from_record(actions)
        valid = [remaining > offset for offset in range(len(self.horizons))]
        losses, modes = {}, {}
        baseline_fields = {}
        baseline_available = torch.ones_like(remaining, dtype=torch.bool)
        joint = None
        if self.criterion is None and self.config.horizons is None:
            details = {}
            joint = -distribution.log_prob(actions, details=details)
            for name, (part, mode) in details.items():
                losses[name] = -part
                if mode is not None:
                    modes[name] = mode
        elif self.criterion is None:
            for name, field in distribution.field_distributions(expert):
                losses[name] = -distribution.field_log_prob(
                    name,
                    field,
                    expert,
                    distribution.active_mask(name, expert),
                    valid[self.offsets[name]],
                )
                if name in distribution.support:
                    modes[name] = field.mode()
        else:
            predicted = distribution.select_decision(True, None)
            for name, value in predicted.values.items():
                target = torch.where(
                    valid[self.offsets[name]], expert.values[name], value.detach()
                )
                target = self._coordinates(target, name, distribution)
                losses[name] = self.criterion(
                    self._coordinates(value, name, distribution), target
                )
                if accounting is not None and previous and name in previous:
                    prior = previous[name]
                    available = torch.isfinite(prior) & valid[self.offsets[name]]
                    baseline = self.criterion(
                        self._coordinates(prior, name, distribution), target
                    )
                    baseline_fields[name] = torch.where(available, baseline, 0)
                    baseline_available &= available | ~valid[self.offsets[name]]
                    accounting.add(
                        "baseline_loss",
                        baseline_fields[name].sum(),
                        available.sum(),
                        name,
                    )

        if accounting is not None and baseline_fields.keys() == losses.keys():
            baseline = self.reduce_horizons(baseline_fields, valid, remaining)
            accounting.add(
                "baseline_loss",
                baseline[baseline_available].sum(),
                baseline_available.sum(),
            )

        if joint is None:
            joint = self.reduce_horizons(losses, valid, remaining)

        # Report each field over its own valid, active decisions, before objective weights.
        if accounting is None:
            return joint
        accounting.add(metric, joint.detach().sum(), joint.numel())
        for name, loss in losses.items():
            mask = valid[self.offsets[name]]
            active = distribution.active_mask(name, expert)
            if active is not None:
                mask = mask & active
            accounting.add(
                metric, torch.where(mask, loss.detach(), 0).sum(), mask.sum(), name
            )
            if name in modes and evaluating:
                predicted = modes[name][mask]
                accounting.add(
                    "accuracy",
                    (predicted == expert.values[name][mask]).sum(),
                    predicted.numel(),
                    name,
                )
                if name not in self.class_share_columns:
                    continue
                counts = torch.bincount(
                    predicted.cpu(),
                    minlength=len(distribution.plan.fields[name].spec.values),
                )
                accounting.add_predictions(name, counts.tolist())
        return joint

    def reduce_horizons(self, losses, valid, remaining):
        total = torch.zeros_like(remaining, dtype=torch.float32)
        count = torch.zeros_like(remaining)
        for mask, horizon in zip(valid, self.horizons, strict=True):
            slot = torch.stack([losses[name] for name in horizon.fields]).mean(0)
            total = total + torch.where(mask, slot.float() * horizon.weight, 0.0)
            count = count + mask
        if self.config.reduction == "fixed_mean":
            return total / len(self.horizons)
        return total / count.clamp_min(1)
