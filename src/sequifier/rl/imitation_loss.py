"""Per-decision imitation learning losses over the actor's executable action fields."""

import torch

from sequifier.config.policy_plan import ActionHorizon
from sequifier.io.preprocessing import normalize_values
from sequifier.training.criteria import unreduced_criterion


class ImitationLoss:
    def __init__(self, config, actions):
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

    def __call__(self, distribution, actions, remaining):
        if self.criterion is None and self.config.horizons is None:
            return -distribution.log_prob(actions)

        expert = distribution.plan.from_record(actions)
        valid = [remaining > offset for offset in range(len(self.horizons))]
        losses = {}
        if self.criterion is None:
            for name, field in distribution.field_distributions(expert):
                losses[name] = -distribution.field_log_prob(
                    name,
                    field,
                    expert,
                    distribution.active_mask(name, expert),
                    valid[self.offsets[name]],
                )
        else:
            predicted = distribution.select_decision(True, None)
            for name, value in predicted.values.items():
                target = torch.where(
                    valid[self.offsets[name]], expert.values[name], value.detach()
                )
                if self.config.coordinates == "unit_interval":
                    field = distribution.plan.fields[name].spec
                    width = field.upper - field.lower
                    value = (value - field.lower) / width
                    target = (target - field.lower) / width
                elif name in distribution.statistics:
                    stats = distribution.statistics[name]
                    value = normalize_values(value, stats)
                    target = normalize_values(target, stats)
                losses[name] = self.criterion(value, target)

        total = torch.zeros_like(remaining, dtype=torch.float32)
        count = torch.zeros_like(remaining)
        for mask, horizon in zip(valid, self.horizons, strict=True):
            slot = torch.stack([losses[name] for name in horizon.fields]).mean(0)
            total = total + torch.where(mask, slot.float() * horizon.weight, 0.0)
            count = count + mask
        if self.config.reduction == "fixed_mean":
            return total / len(self.horizons)
        return total / count.clamp_min(1)
