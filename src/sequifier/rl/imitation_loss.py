"""Per-decision imitation losses in horizon-major action order."""

import torch

from sequifier.config.policy_plan import ActionHorizon
from sequifier.io.actions import stack_action_fields
from sequifier.io.preprocessing import NORMALIZATION_EPSILON
from sequifier.io.tensors import transfer_tensor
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


class _HorizonLayout:
    """Device constants for a [decision, field] loss and its [decision, horizon] mask."""

    def __init__(self, objective, device):
        horizons = objective.horizons
        widths = [len(h.fields) for h in horizons]
        self.widths = (
            None if len(set(widths)) == 1 else torch.tensor(widths, device=device)
        )
        self.slots = torch.tensor(list(objective.slots.values()), device=device)
        self.weights = torch.tensor(
            [h.weight for h in horizons],
            device=device,
            dtype=torch.float32 if device.type == "mps" else torch.float64,
        )
        offsets = list(objective.offsets(lookback=0))
        self.offsets = torch.tensor(offsets, device=device)
        sampled = [h.offset == "lookback" for h in horizons]
        self.sampled = torch.tensor(sampled, device=device) if any(sampled) else None
        self.has_past = any(offset < 0 for offset in offsets)
        self.fixed_mean = objective.config.reduction == "fixed_mean"

    def validity(self, remaining, elapsed, lookback):
        offsets = self.offsets
        needs_elapsed = self.has_past
        if self.sampled is not None:
            if lookback is None:
                raise ValueError("lookback horizon needs a sampled lookback")
            offsets = offsets.masked_fill(self.sampled, -lookback)
            needs_elapsed = needs_elapsed or lookback > 0
        valid = remaining[:, None] > offsets
        if needs_elapsed:
            if elapsed is None:
                raise ValueError("negative horizon offsets require episode positions")
            valid = torch.where(offsets < 0, elapsed[:, None] >= -offsets, valid)
        return valid, valid.index_select(1, self.slots)

    def reduce(self, losses, valid):
        # Average coordinates within each horizon before weighting the horizons.
        if losses.dtype in (torch.float16, torch.bfloat16):
            losses = losses.float()
        if self.widths is None:
            means = losses.unflatten(-1, (self.weights.numel(), -1)).mean(-1)
        else:
            sums = losses.new_zeros(valid.shape).index_add(1, self.slots, losses)
            means = sums / self.widths
        total = torch.where(valid, means * self.weights.to(means), 0).sum(-1)
        if self.fixed_mean:
            return total / self.weights.numel()
        return total / valid.sum(-1).clamp_min(1)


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
        self.names = tuple(self.slots)
        self._layouts = {}
        self._coordinates = {}
        self.bounds = None
        self.criterion = None
        if config.criterion != "NLLLoss":
            if any(field.type != "real" for field in actions.values()):
                raise ValueError(
                    f"{config.criterion} requires continuous action fields"
                )
            if config.coordinates == "unit_interval":
                if any(f.lower is None or f.upper is None for f in actions.values()):
                    raise ValueError(
                        "unit_interval requires two finite bounds per action"
                    )
                self.bounds = tuple(
                    (actions[n].lower, actions[n].upper - actions[n].lower)
                    for n in self.names
                )
            self.criterion = unreduced_criterion(config.criterion)

    def validate_dependencies(self, plan):
        """A scored field must never condition on an out-of-episode label."""
        if self.criterion is not None or self.config.horizons is None:
            return
        offsets = tuple(self.offsets(lookback=None))
        for name in plan.order:
            offset = offsets[self.slots[name]]
            for parent in sorted(plan.dependencies[name]):
                previous = offsets[self.slots[parent]]
                if not min(0, offset) <= previous <= max(0, offset):
                    raise ValueError(
                        f"NLL action {name!r} at offset {offset} depends on "
                        f"{parent!r} at offset {previous}, which can be outside the episode"
                    )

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

    def _transform(self, prediction, statistics):
        parameters = self.bounds
        if parameters is None:
            if not statistics:
                return None
            parameters = tuple(
                (statistics[n]["mean"], statistics[n]["std"] + NORMALIZATION_EPSILON)
                if n in statistics
                else (0.0, 1.0)
                for n in self.names
            )
        key = prediction.device, prediction.dtype, parameters
        if key not in self._coordinates:
            with torch.inference_mode(False):
                self._coordinates[key] = prediction.new_tensor(parameters).unbind(1)
        return self._coordinates[key]

    def __call__(
        self,
        distribution,
        actions,
        remaining,
        *,
        elapsed=None,
        lookback=None,
        accounting=None,
        checks=None,
        previous=None,
    ):
        expert = distribution.plan.from_record(actions)
        if (
            self.criterion is None
            and self.config.horizons is None
            and accounting is None
        ):
            return -distribution.log_prob(expert)

        model_device = remaining.device
        device = next(iter(actions.values())).device
        remaining = remaining.to(device)
        if elapsed is not None:
            elapsed = elapsed.to(device)
        if device not in self._layouts:
            # Validation may be the first call. Training reuses these tensors.
            with torch.inference_mode(False):
                self._layouts[device] = _HorizonLayout(self, device)
        layout = self._layouts[device]
        valid, mask = layout.validity(remaining, elapsed, lookback)

        modes = {}
        if self.criterion is not None:
            prediction = distribution.regression_predictions(self.names, checks=checks)
            target = stack_action_fields(expert.values, self.names)
            # Padded labels can be NaN. Mask them before even computing residuals.
            target = torch.where(mask, target, prediction.detach())
            transform = self._transform(prediction, distribution.statistics)
            if transform is not None:
                shift, scale = transform
                prediction = (prediction - shift) / scale
                target = (target - shift) / scale
            losses = self.criterion(prediction, target)
            if accounting is not None and previous:
                self._baseline(
                    accounting, previous, target, transform, layout, valid, mask
                )
            joint = layout.reduce(losses, valid)
        elif self.config.horizons is not None:
            parts, modes = distribution.horizon_log_probs(expert, self.names, mask)
            losses = -parts
            joint = layout.reduce(losses, valid)
        else:
            # Ungrouped likelihood sums the conditional log probabilities.
            details = {}
            joint = -distribution.log_prob(expert, details=details).to(device)
            losses = -torch.stack([details[n][0] for n in self.names], dim=-1)
            modes = {n: mode for n, (_, mode) in details.items() if mode is not None}

        if accounting is not None:
            self._report(accounting, distribution, expert, joint, losses, mask, modes)
        return transfer_tensor(joint, model_device)

    @torch.no_grad()
    def _baseline(self, accounting, previous, target, transform, layout, valid, mask):
        assert self.criterion is not None
        names = tuple(n for n in self.names if n in previous)
        if not names:
            return
        prior = stack_action_fields(previous, names)
        if names != self.names:
            columns = [i for i, n in enumerate(self.names) if n in previous]
            target, mask = target[:, columns], mask[:, columns]
            if transform is not None:
                transform = tuple(t[columns] for t in transform)
        available = mask & torch.isfinite(prior)
        if transform is not None:
            shift, scale = transform
            prior = (prior - shift) / scale
        losses = self.criterion(torch.where(available, prior, target), target)
        totals = torch.where(available, losses, 0).sum(0)
        counts = available.sum(0)
        if names == self.names:
            complete = (available | ~mask).all(1)
            baseline = layout.reduce(losses, valid)
            totals = torch.cat((totals, torch.where(complete, baseline, 0).sum()[None]))
            counts = torch.cat((counts, complete.sum()[None]))
            names = (*names, TOTAL_TARGET)
        accounting.add_fields("baseline_loss", names, totals, counts)

    def _report(self, accounting, distribution, expert, joint, losses, mask, modes):
        evaluating = not torch.is_grad_enabled()
        metric = ("validation_" if evaluating else "training_") + self.config.metric
        # Activity affects reported field means, independently of horizon weights.
        if distribution.activity:
            mask = mask.clone()
            for i, name in enumerate(self.names):
                if name in distribution.activity:
                    mask[:, i] &= distribution.active_mask(name, expert)
        totals = torch.where(mask, losses.detach(), 0).sum(0)
        counts = mask.sum(0)
        accounting.add_fields(
            metric,
            (TOTAL_TARGET, *self.names),
            torch.cat((joint.detach().sum()[None], totals)),
            torch.cat((counts.new_full((1,), joint.numel()), counts)),
        )
        if not evaluating or not modes:
            return
        names = tuple(n for n in self.names if n in modes)
        if names != self.names:
            mask = mask[:, [i for i, n in enumerate(self.names) if n in modes]]
        predicted = stack_action_fields(modes, names)
        expected = stack_action_fields(expert.values, names)
        correct = (predicted == expected) & mask
        accounting.add_fields("accuracy", names, correct.sum(0), mask.sum(0))
        if self.class_share_columns.intersection(names):
            classes = torch.where(mask, predicted, -1).T.cpu()
            for name, column in zip(names, classes, strict=True):
                if name in self.class_share_columns:
                    counts = torch.bincount(
                        column[column >= 0],
                        minlength=len(distribution.plan.fields[name].spec.values),
                    )
                    accounting.add_predictions(name, counts.tolist())
