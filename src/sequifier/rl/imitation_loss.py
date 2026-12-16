"""Per-decision imitation learning losses over the actor's executable action fields."""

import torch

from sequifier.config.policy_plan import ActionHorizon
from sequifier.io.preprocessing import normalize_values
from sequifier.training.criteria import unreduced_criterion
from sequifier.training.metrics import TOTAL_TARGET


def horizon_targets(actions, step, sources):
    """Gather requested regression labels without changing the feedback history."""
    if not sources:
        return actions[step]
    record = dict(actions[step])
    for offset, pairs in sources:
        index = step + offset
        if 0 <= index < len(actions):
            for dest, source in pairs:
                record[dest] = actions[index][source]
    return record


class ImitationLoss:
    def __init__(self, config, actions, *, class_share_columns=()):
        self.class_share_columns = frozenset(class_share_columns)
        self.config = config
        self.horizons = config.horizons or [ActionHorizon(fields=list(actions))]
        self.slots = {
            name: slot
            for slot, horizon in enumerate(self.horizons)
            for name in horizon.fields
        }
        if self.slots.keys() != actions.keys():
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

    def offsets(self, lookback):
        for slot, horizon in enumerate(self.horizons):
            if horizon.offset == "lookback":
                if lookback is None:
                    raise ValueError("lookback horizon needs a sampled lookback")
                yield -lookback
            else:
                yield slot if horizon.offset is None else horizon.offset

    def sources(self, lookback):
        return [
            (offset, tuple(zip(h.fields, h.source_fields, strict=True)))
            for h, offset in zip(self.horizons, self.offsets(lookback), strict=True)
            if h.source_fields
        ]

    def _coordinates(self, value, name, distribution):
        if self.config.coordinates == "unit_interval":
            field = distribution.plan.fields[name].spec
            return (value - field.lower) / (field.upper - field.lower)
        if name in distribution.statistics:
            return normalize_values(value, distribution.statistics[name])
        return value

    def __call__(
        self,
        distribution,
        actions,
        remaining,
        *,
        elapsed=None,
        lookback=None,
        accounting=None,
        previous=None,
    ):
        evaluating = not torch.is_grad_enabled()
        metric = ("validation_" if evaluating else "training_") + self.config.metric
        expert = distribution.plan.from_record(actions)
        valid = []
        for offset in self.offsets(lookback):
            if offset < 0:
                if elapsed is None:
                    raise ValueError(
                        "negative horizon offsets require episode positions"
                    )
                valid.append(elapsed >= -offset)
            else:
                valid.append(remaining > offset)
        losses, modes = {}, {}
        baseline_fields, baseline_metrics = {}, {}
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
                    valid[self.slots[name]],
                )
                if name in distribution.support:
                    modes[name] = field.mode()
        else:
            predicted = distribution.select_decision(True, None)
            for name, value in predicted.values.items():
                target = torch.where(
                    valid[self.slots[name]], expert.values[name], value.detach()
                )
                target = self._coordinates(target, name, distribution)
                losses[name] = self.criterion(
                    self._coordinates(value, name, distribution), target
                )
                if accounting is not None and previous and name in previous:
                    prior = previous[name]
                    available = torch.isfinite(prior) & valid[self.slots[name]]
                    baseline = self.criterion(
                        self._coordinates(prior, name, distribution), target
                    )
                    baseline_fields[name] = torch.where(available, baseline, 0)
                    baseline_available &= available | ~valid[self.slots[name]]
                    baseline_metrics[name] = (
                        baseline_fields[name].sum(),
                        available.sum(),
                    )

        if joint is None:
            joint = self.reduce_horizons(losses, valid, remaining)

        if accounting is None:
            return joint
        if baseline_metrics:
            if baseline_fields.keys() == losses.keys():
                baseline = self.reduce_horizons(baseline_fields, valid, remaining)
                baseline_metrics[TOTAL_TARGET] = (
                    torch.where(baseline_available, baseline, 0).sum(),
                    baseline_available.sum(),
                )
            accounting.add_fields("baseline_loss", baseline_metrics)

        # Field metrics use valid, active decisions before objective weighting.
        measured = {
            TOTAL_TARGET: (joint.detach().sum(), remaining.new_full((), joint.numel()))
        }
        accuracy, predictions = {}, {}
        for name, loss in losses.items():
            mask = valid[self.slots[name]]
            active = distribution.active_mask(name, expert)
            if active is not None:
                mask = mask & active
            count = mask.sum()
            measured[name] = torch.where(mask, loss.detach(), 0).sum(), count
            if name in modes and evaluating:
                correct = modes[name] == expert.values[name]
                accuracy[name] = (correct & mask).sum(), count
                if name in self.class_share_columns:
                    predictions[name] = torch.where(mask, modes[name], -1)
        accounting.add_fields(metric, measured)
        accounting.add_fields("accuracy", accuracy)
        if predictions:
            # Filter after the transfer to avoid variable-size GPU indexing per field.
            classes = torch.stack(tuple(predictions.values())).cpu()
            for name, predicted in zip(predictions, classes, strict=True):
                counts = torch.bincount(
                    predicted[predicted >= 0],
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
