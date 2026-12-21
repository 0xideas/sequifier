"""Group supervised targets by readout, criterion and decoder width."""

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from sequifier.io.preprocessing import NORMALIZATION_EPSILON
from sequifier.model.prediction_distribution import RealPredictionDistribution
from sequifier.training.criteria import unreduced_criterion

# These objectives determine label availability during batch preparation.
PREPARED_MASK_OBJECTIVES = {"bert", "next_occurrence", "final_value"}


@dataclass(frozen=True)
class Readouts:
    """Targets share a denominator when they have the same validity in every part."""

    groups: tuple[tuple[str, ...], ...]
    static: frozenset[str]

    @classmethod
    def for_dataset(cls, dataset):
        parts = getattr(getattr(dataset, "config", None), "parts", {})
        return cls.for_parts(dataset.interface, parts)

    @classmethod
    def for_parts(cls, interface, parts):
        static = frozenset(getattr(interface, "static_target_columns", ()))
        # A recorded action has a separate reset mask even without a sensor mask.
        retained = []
        for part in parts.values():
            metadata = part.metadata
            if metadata.raw_mask_column:
                retained.append(set(metadata.mask_exempt_columns))
            if actions := getattr(metadata, "arrival_action_columns", ()):
                retained.append(set(interface.target_columns) - set(actions))
        temporal = defaultdict(list)
        for name in interface.target_columns:
            if name not in static:
                temporal[tuple(name in columns for columns in retained)].append(name)
        # Report total positions from the least restricted temporal readout.
        order = sorted(temporal, key=sum, reverse=True)
        groups = [tuple(temporal[key]) for key in order]
        if static:
            groups.append(tuple(n for n in interface.target_columns if n in static))
        return cls(tuple(groups), static)

    @property
    def mixed(self) -> bool:
        return len(self.groups) > 1

    @cached_property
    def indices(self):
        return {name: i for i, group in enumerate(self.groups) for name in group}

    def mask(self, name, valid, metadata, length):
        if name in self.static:
            return valid.any(dim=1, keepdim=True)
        hidden = metadata.get(f"target_observation_mask:{name}")
        if hidden is not None:
            valid = valid & ~hidden
        return valid[:, -length:].bool()

    def counts(self, valid, metadata, length):
        counts = [
            self.mask(names[0], valid, metadata, length).sum(dtype=torch.int64)
            for names in self.groups
        ]
        return counts[0] if len(counts) == 1 else torch.stack(counts)

    def has_labels(self, counts: Tensor, weights: dict[str, float]) -> bool:
        """Only readouts with a positive-weight target contribute to training."""
        return any(
            count > 0 and any(weights.get(name, 1.0) > 0 for name in names)
            for names, count in zip(self.groups, counts.flatten().tolist(), strict=True)
        )


def readouts_for(dataset):
    plan = getattr(dataset, "readouts", None)
    if plan is None:
        plan = dataset.readouts = Readouts.for_dataset(dataset)
    return plan


def _stack(tensors: list[Tensor], dtype: torch.dtype | None = None) -> Tensor:
    # Mixed signed/unsigned columns cannot be promoted by torch.stack. For
    # uniform storage, defer the conversion until after packing.
    if dtype is not None and any(t.dtype != tensors[0].dtype for t in tensors):
        return torch.stack([t.to(dtype) for t in tensors])
    packed = torch.stack(tensors) if len(tensors) > 1 else tensors[0].unsqueeze(0)
    return packed if dtype is None else packed.to(dtype)


@dataclass
class LossRows:
    """One mask and optional depth accounting shared by all heads in a readout."""

    valid: Tensor
    slot_counts: Tensor | None = None
    occupancy: Tensor | None = None

    @classmethod
    def from_depth(cls, valid, slots, presence):
        # Empty events still train occupancy, but have no child regression or class loss.
        padding = ~valid.unsqueeze(-1)
        occupancy = F.binary_cross_entropy_with_logits(
            presence.masked_fill(padding, 0), slots.float(), reduction="none"
        )
        occupancy = occupancy.masked_fill(padding, 0).sum() / slots.shape[-1]
        counts = slots.sum(-1, keepdim=True).clamp_min(1)
        return cls(
            (slots & ~padding).flatten(),
            counts.expand_as(slots).flatten(),
            occupancy,
        )

    @cached_property
    def selected(self):
        # Compact sparse labels once per readout, not once per vocabulary or hash.
        return self.valid.nonzero().flatten()

    @cached_property
    def selected_counts(self):
        if self.slot_counts is None:
            return None
        return self.slot_counts.index_select(0, self.selected)


class _Gaussian:
    """Cache physical unit conversions, but resolve learned scales on every forward."""

    def __init__(self, names, dataset, device):
        interface = dataset.interface
        self.interface_name = dataset.interface_name
        self.names = names
        self.dtype = torch.float32 if device.type == "mps" else torch.float64
        scales, factors = [], []
        self.learned = []
        for name in names:
            field = interface.prediction_distributions.get(name)
            if field is None or field.type != "real":
                raise ValueError(
                    f"{name}: GaussianNLLLoss requires a real prediction_distributions entry"
                )
            scales.append(field.scale.initial)
            self.learned.append(field.scale.trainable)
            stats = interface.selected_columns_statistics.get(name)
            factors.append(
                stats["std"] + NORMALIZATION_EPSILON
                if stats is not None and interface.normalize_real_columns
                else 1.0
            )
        self.scales = torch.tensor(scales, device=device, dtype=self.dtype)
        self.factors = torch.tensor(factors, device=device, dtype=self.dtype)[:, None]

    def _scales(self, output, network):
        if not any(self.learned) and not output.prediction_scales:
            return self.scales
        scales = []
        for index, name in enumerate(self.names):
            scale = output.prediction_scales.get(name)
            if scale is None:
                if self.learned[index]:
                    scale = network.resolve_interface(
                        self.interface_name
                    ).prediction_scale(name)
                else:
                    scale = self.scales[index]
            scales.append(scale.reshape(()))
        return torch.stack(scales)

    def __call__(self, predictions, labels, output, network):
        # Translation cancels in a density. Subtract first to retain small differences.
        residual = (labels - predictions) * self.factors
        scales = self._scales(output, network)
        distribution = RealPredictionDistribution(
            torch.zeros_like(residual), scales[:, None]
        )
        return -distribution.log_prob(residual)


@dataclass(frozen=True)
class _Head:
    key: str
    target: str
    weight: float


class _LossGroup:
    """A single unreduced criterion call across compatible output heads."""

    def __init__(self, heads: list[_Head], width: int | None, dataset, device):
        self.names = [head.key for head in heads]
        self.width = width
        modules = [dataset.criteria[head.target] for head in heads]
        self.criterion = modules[0]
        self.gaussian = None
        self.class_weights = None
        if isinstance(self.criterion, nn.GaussianNLLLoss):
            self.gaussian = _Gaussian(self.names, dataset, device)
        elif width and len(heads) > 1:
            weights = [module.weight for module in modules]
            if any(w is not None for w in weights):
                # Every supported hard-label criterion weights the observed class.
                self.class_weights = torch.stack(
                    [
                        w if w is not None else torch.ones(width, device=device)
                        for w in weights
                    ]
                )
                self.criterion = unreduced_criterion(type(self.criterion).__name__)
        self.enabled = heads[0].weight > 0
        self.weights = torch.tensor(
            [head.weight for head in heads],
            device=device,
            dtype=torch.float64
            if width is None and device.type != "mps"
            else torch.float32,
        )

    def _categorical(self, predictions, labels, rows):
        predictions = predictions.index_select(1, rows.selected).flatten(0, 1).float()
        if isinstance(self.criterion, nn.NLLLoss):
            predictions = predictions.log_softmax(-1)
        raw = self.criterion(predictions, labels.flatten()).reshape_as(labels)
        if self.class_weights is not None:
            raw = raw * self.class_weights.gather(1, labels)
        if rows.selected_counts is not None:
            raw = raw / rows.selected_counts
        return raw

    def sums(self, logits, targets, rows: LossRows, output, network):
        inputs = []
        for name in self.names:
            value = logits[name]
            if value.numel() != rows.valid.numel() * (self.width or 1):
                raise RuntimeError(f"Loss/mask size mismatch for {name!r}")
            inputs.append(
                value.reshape(-1, self.width) if self.width else value.flatten()
            )
        predictions = _stack(inputs)
        values = [targets[name] for name in self.names]
        if self.width:
            raw = self._categorical(predictions, _stack(values), rows)
        else:
            # Keep regression dense. Neither padded NaNs nor out-of-domain values
            # may reach the criterion, even if their eventual weight is zero.
            padding = ~rows.valid
            # Match both operands before subtraction so a small residual at a
            # large offset survives whenever either operand has double precision.
            if self.gaussian:
                dtype = self.gaussian.dtype
            elif predictions.dtype == torch.float64 or any(
                value.dtype == torch.float64 for value in values
            ):
                dtype = torch.float64
            else:
                dtype = torch.float32
            predictions = predictions.to(dtype).masked_fill(padding, 0)
            labels = _stack(values, dtype).masked_fill(padding, 0)
            if self.gaussian:
                raw = self.gaussian(predictions, labels, output, network)
            else:
                raw = self.criterion(predictions, labels)
            if raw.shape != labels.shape:
                raise RuntimeError(f"Loss/mask size mismatch for {self.names!r}")
            raw = raw.masked_fill(padding, 0)
            if rows.slot_counts is not None:
                raw = raw / rows.slot_counts
        sums = raw.sum(1)
        if rows.occupancy is not None:
            sums = sums + rows.occupancy
        return sums


class _ReadoutLoss:
    """Targets sharing the same temporal, static or depth mask."""

    def __init__(self, names, dataset, weights, device):
        self.names = names
        self.categorical = []
        self.hashes = {}
        interface = dataset.interface
        groups = defaultdict(list)
        for name in names:
            kind = interface.target_column_types[name]
            criterion = type(dataset.criteria[name])
            weight = weights.get(name, 1.0)
            if kind == "categorical":
                self.categorical.append(name)
                if name in interface.categorical_hashing:
                    widths = interface.categorical_hash_contracts[name]["widths"]
                    keys = tuple(f"@hash/{name}/{i}" for i in range(len(widths)))
                    self.hashes[name] = keys
                    for key, width in zip(keys, widths, strict=True):
                        groups[criterion, width, weight > 0].append(
                            _Head(key, name, weight / len(keys))
                        )
                    continue
                width = interface.target_n_classes[name]
            elif kind == "real":
                width = None
            else:
                raise ValueError(f"Unknown target column type {kind!r}.")
            # A zero weight must leave unused parameters disconnected from backward.
            groups[criterion, width, weight > 0].append(_Head(name, name, weight))
        self.groups = [
            _LossGroup(heads, width, dataset, device)
            for (_, width, _), heads in groups.items()
        ]
        if self.hashes:
            self.interface_name = dataset.interface_name
        if self.categorical:
            # One packed lookup takes space proportional to the sum of vocabulary sizes.
            tables = [interface.target_global_to_decoder[n] for n in self.categorical]
            self.lookup = torch.cat([torch.tensor(table) for table in tables]).to(
                device
            )
            lengths = torch.tensor([len(table) for table in tables])
            self.offsets = (lengths.cumsum(0) - lengths).to(device)[:, None]
            self.lengths = lengths.to(device)[:, None]

    def _decoder_ids(self, targets, rows):
        ids = _stack([targets[n] for n in self.categorical], torch.long)
        ids = ids.index_select(1, rows.selected)
        # A bad ID must never reach another field's vocabulary.
        outside = (ids < 0) | (ids >= self.lengths)
        labels = self.lookup[(ids + self.offsets).masked_fill(outside, 0)]
        invalid = (outside | (labels < 0)).any(1)
        if invalid.any():
            index = invalid.nonzero()[0].item()
            name = self.categorical[index]
            if outside[index].any():
                raise ValueError(
                    f"Categorical target {name!r} contains out-of-range IDs."
                )
            raise ValueError(
                f"Categorical target {name!r} contains excluded special tokens at valid loss positions."
            )
        return labels

    def inputs(self, output, batch, rows: LossRows, length, network):
        targets = {}
        for name in self.names:
            values = batch.loss_targets[name][:, -length:].reshape(-1)
            if values.numel() != rows.valid.numel():
                raise RuntimeError(f"Loss/mask size mismatch for {name!r}")
            targets[name] = values
        if not self.categorical:
            return output.logits, targets

        labels = self._decoder_ids(targets, rows)
        targets.update(zip(self.categorical, labels.unbind(), strict=True))
        if not self.hashes:
            return output.logits, targets

        logits = dict(output.logits)
        decoder = network.resolve_interface(self.interface_name).require_decoder()
        for name, keys in self.hashes.items():
            if name not in output.auxiliary_logits:
                raise RuntimeError(
                    f"Hashed target {name!r} is missing auxiliary component logits; "
                    "resolved candidate scores cannot be used for loss."
                )
            # Decoder-local IDs already index the validated complete codebook.
            codes = decoder.hash_codec(name).codebook.index_select(0, targets[name])
            targets.update(zip(keys, codes.unbind(1), strict=True))
            logits.update(zip(keys, output.auxiliary_logits[name], strict=True))
        return logits, targets


class LossPlan:
    """A phase's grouping and device tensors, independent of the current batch."""

    def __init__(self, dataset, device):
        self.device = device
        interface = dataset.interface
        groups = readouts_for(dataset)
        depth = getattr(interface, "depth_layouts", None)
        layouts = depth.column_to_layout if depth else {}
        weights = dataset.learning.loss_weights or {}
        readouts = defaultdict(list)
        for name in interface.target_columns:
            readouts[groups.indices[name], layouts.get(name)].append(name)
        self.readouts = {
            key: _ReadoutLoss(names, dataset, weights, device)
            for key, names in readouts.items()
        }
