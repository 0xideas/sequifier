"""Merge offline measurements using their own observation counts."""

import math
from dataclasses import dataclass, field

import torch

from sequifier.training.metrics import TOTAL_TARGET, class_shares


class DeviceMetrics:
    """Keep local training sums and integer counts on device until a window is read."""

    def __init__(self):
        self._fields = {}

    @torch.no_grad()
    def add_fields(self, metric, names, totals, counts):
        key = metric, tuple(names)
        if key not in self._fields:
            dtype = torch.float32 if totals.device.type == "mps" else torch.float64
            self._fields[key] = (
                torch.zeros_like(totals, dtype=dtype),
                torch.zeros_like(counts, dtype=torch.int64),
            )
        sums, weights = self._fields[key]
        sums.add_(totals)
        weights.add_(counts)

    def finite_checks(self):
        return [torch.isfinite(sums).all() for sums, _ in self._fields.values()]

    def take(self):
        result = MetricAccounting()
        for (metric, names), (totals, counts) in self._fields.items():
            result.add_fields(metric, names, totals, counts)
        self._fields.clear()
        return result


@dataclass
class MetricAccounting:
    totals: dict = field(default_factory=dict)
    predictions: dict = field(default_factory=dict)

    def add(self, metric, total, count, target=TOTAL_TARGET):
        total = float(total)
        if not math.isfinite(total):
            raise ValueError(f"Non-finite {metric} for {target}")
        key = metric, target
        old_total, old_count = self.totals.get(key, (0.0, 0))
        self.totals[key] = old_total + total, old_count + int(count)

    def add_fields(self, metric, names, totals, counts):
        """Transfer all fields together, keeping counts in integer precision."""
        for name, total, count in zip(
            names, totals.tolist(), counts.tolist(), strict=True
        ):
            self.add(metric, total, count, name)

    def add_predictions(self, target, counts):
        if target not in self.predictions:
            self.predictions[target] = list(counts)
        else:
            for index, count in enumerate(counts):
                self.predictions[target][index] += count

    def merge(self, other):
        for (metric, target), (total, count) in other.totals.items():
            self.add(metric, total, count, target)
        for target, counts in other.predictions.items():
            self.add_predictions(target, counts)

    def reduced(self, strategy):
        combined = MetricAccounting()
        for part in strategy.gather_objects(self):
            combined.merge(part)
        return combined

    def observation(self, actor):
        values, targets, weights = {}, {}, {}
        for (metric, target), (total, count) in self.totals.items():
            value = total / count if count else None
            if target == TOTAL_TARGET:
                values[metric] = value
            else:
                targets.setdefault(metric, {})[target] = value
                weights.setdefault(metric, {})[target] = count
        if targets:
            values.update(target_metrics=targets, target_counts=weights)
        if self.predictions:
            distributions = {}
            for name, counts in self.predictions.items():
                ids = actor.action_decoder_ids(name)
                labels = dict(zip(ids, actor.config.actions[name].values, strict=True))
                distributions[name] = class_shares(ids, labels, counts)
            values["class_distributions"] = distributions
        return values
