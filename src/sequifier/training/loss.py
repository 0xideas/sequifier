"""Objective-aware loss calculation outside the network."""

from __future__ import annotations

from collections import deque
from collections.abc import Generator, Iterable
from dataclasses import dataclass, replace

import torch
import torch.distributed as dist
from torch import Tensor

from sequifier.diagnostics import brief
from sequifier.io.batch import SequifierBatch
from sequifier.io.tensors import transfer_tensor
from sequifier.model.network import ComposableTransformerNetwork, ModelOutput
from sequifier.training.loss_plan import LossPlan, LossRows
from sequifier.training.runtime import DatasetRuntime


def mixed_readouts(interface) -> bool:
    return (
        0
        < len(getattr(interface, "static_target_columns", ()))
        < len(interface.target_columns)
    )


def target_mask(mask: Tensor, length: int, static: bool) -> Tensor:
    """A static readout uses one label for each window with any valid target."""
    return mask.any(dim=1, keepdim=True) if static else mask[:, -length:].bool()


def _loss_counts(mask: Tensor, length: int, interface) -> Tensor:
    """Mixed interfaces use two counts in temporal, static order."""
    static = getattr(interface, "static_target_columns", ())
    if not static:
        return mask[:, -length:].sum(dtype=torch.int64)
    windows = mask.any(dim=1).sum(dtype=torch.int64)
    if len(static) == len(interface.target_columns):
        return windows
    return torch.stack((mask[:, -length:].sum(dtype=torch.int64), windows))


def _global_counts(counts: Tensor) -> Tensor:
    result = counts.detach().clone()
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(result, op=dist.ReduceOp.SUM)
    return result


@dataclass(frozen=True)
class MixedUpdate:
    counts: Tensor
    batches: int


@dataclass(frozen=True)
class PreparedBatch:
    features: dict[str, Tensor]
    targets: dict[str, Tensor]
    metadata: dict[str, Tensor]
    loss_targets: dict[str, Tensor]
    loss_valid_mask: Tensor
    mixed_update: MixedUpdate | None = None


def supervised_forward(
    network,
    batch: PreparedBatch,
    dataset: DatasetRuntime,
    *,
    trace=None,
) -> ModelOutput:
    """Use recorded prefixes only for teacher-forced predictions."""
    # Label transforms and training-only augmentation can break the overlap
    # between recorded teacher prefixes and the next row of model inputs.
    options = {}
    if (
        dataset.objective.name in {"final_value", "next_occurrence"}
        and dataset.interface.ingestion.type == "horizontal"
    ) or (network.training and dataset.augmented_teacher_prefix):
        options["independent_targets"] = True
    return network(
        batch.features,
        batch.metadata,
        interface_name=dataset.interface_name,
        generation=dataset.generation,
        teacher_targets=batch.loss_targets if dataset.generation is None else None,
        teacher_valid_mask=batch.loss_valid_mask
        if dataset.generation is None
        else None,
        include_regularization=True,
        trace=trace,
        **options,
    )


@dataclass(frozen=True)
class LossResult:
    backward_loss: Tensor
    target_losses: dict[str, Tensor]
    accounting_sums: dict[str, Tensor]
    accounting_count: Tensor
    component_losses: dict[str, tuple[Tensor, ...]] | None = None
    global_count: Tensor | None = None


class LossService:
    def prepare_batch(
        self,
        batch: SequifierBatch,
        dataset: DatasetRuntime,
        device: torch.device,
        *,
        eval_seed: int | None = None,
    ) -> PreparedBatch:
        interface = dataset.interface
        if (
            interface.depth_layouts
            or interface.static_conditioning is not None
            or interface.image_sources
            or interface.preconditioning_image is not None
        ):
            from sequifier.model.execution_schema import ExecutionSchema

            ExecutionSchema.from_interface(
                interface, interface.window_view.context_length
            ).validate(batch.inputs, batch.metadata)
        static_columns = set(
            interface.static_conditioning.columns
            if interface.static_conditioning
            else []
        )
        static_features = {
            key: transfer_tensor(value, device)
            for key, value in batch.inputs.items()
            if key in static_columns
        }
        image_features = {
            key: transfer_tensor(value, device)
            for key, value in batch.inputs.items()
            if key.startswith("__image:") or key == "__preconditioning_image"
        }
        features = {
            key: transfer_tensor(value, device)
            for key, value in batch.inputs.items()
            if key in interface.input_columns
        }
        features.update(image_features)
        targets = {
            key: transfer_tensor(value, device)
            for key, value in batch.targets.items()
            if key in interface.target_column_types
        }
        metadata = {
            key: transfer_tensor(value, device) for key, value in batch.metadata.items()
        }
        features, targets, metadata = dataset.objective.prepare_batch(
            features, targets, metadata, eval_seed=eval_seed
        )
        features.update(static_features)
        loss_valid_mask = dataset.objective.build_loss_mask(metadata)
        slot_masks = {
            k: v
            for k, v in metadata.items()
            if k.startswith("target_depth_valid_mask:")
        }
        transformed_targets, loss_valid_mask = (
            dataset.objective.transform_targets_for_loss(
                {**targets, **slot_masks}, loss_valid_mask
            )
        )
        for key in slot_masks:
            metadata[key] = dataset.objective.target_values_for_loss(
                key, transformed_targets
            )
        loss_targets = {
            target: dataset.objective.target_values_for_loss(
                target, transformed_targets
            )
            for target in interface.target_columns
        }
        return PreparedBatch(
            features=features,
            targets=targets,
            metadata=metadata,
            loss_targets=loss_targets,
            loss_valid_mask=loss_valid_mask,
        )

    def prepare_mixed_update(
        self,
        batches: Iterable[SequifierBatch],
        dataset: DatasetRuntime,
        device: torch.device,
    ) -> Generator[PreparedBatch, None, None]:
        """Pool both denominators before any backward through the shared backbone."""
        interface = dataset.interface
        length = (
            interface.window_view.context_length - interface.decoder.support_length + 1
        )
        pending: deque[SequifierBatch | PreparedBatch] = deque()
        counts = []
        for batch in batches:
            if dataset.objective.name in {"bert", "next_occurrence"}:
                # The objective selects valid positions during preparation.
                prepared = self.prepare_batch(batch, dataset, device)
                pending.append(prepared)
                mask = prepared.loss_valid_mask
            else:
                # Keep ordinary inputs on the host until their forward pass.
                pending.append(batch)
                mask = dataset.objective.build_loss_mask(batch.metadata)
            counts.append(_loss_counts(mask, length, interface))
        total = torch.stack(counts).sum(dim=0).to(device)
        update = MixedUpdate(_global_counts(total), len(pending))
        while pending:
            item = pending.popleft()
            if isinstance(item, SequifierBatch):
                item = self.prepare_batch(item, dataset, device)
            yield replace(item, mixed_update=update)

    def calculate(
        self,
        output: ModelOutput,
        batch: PreparedBatch,
        dataset: DatasetRuntime,
        network: ComposableTransformerNetwork,
    ) -> LossResult:
        interface = dataset.interface
        target_names = list(interface.target_columns)
        missing = set(target_names).difference(batch.targets)
        if missing:
            raise RuntimeError(f"Missing target columns: {brief(sorted(missing))}.")
        decoded_length = max(value.shape[1] for value in output.logits.values())
        local_count = _loss_counts(batch.loss_valid_mask, decoded_length, interface)
        sums: dict[str, Tensor] = {}
        components: dict[str, Tensor] = {}
        hash_component_losses: dict[str, tuple[Tensor, ...]] = {}
        update = batch.mixed_update
        global_count = (
            update.counts if update is not None else _global_counts(local_count)
        )
        world_size = (
            dist.get_world_size()
            if dist.is_available() and dist.is_initialized()
            else 1
        )
        denominators = global_count.clamp_min(1)
        accounting_dtype = (
            torch.float32 if local_count.device.type == "mps" else torch.float64
        )
        total: Tensor | None = None
        plan = getattr(dataset, "loss_plan", None)
        if plan is None or plan.device != local_count.device:
            # Evaluation may run first. Cached constants must be usable in backward.
            with torch.inference_mode(False):
                plan = dataset.loss_plan = LossPlan(dataset, local_count.device)
        masks = {}
        for (static, layout), readout in plan.readouts.items():
            if static not in masks:
                masks[static] = target_mask(
                    batch.loss_valid_mask, decoded_length, static
                )
            valid = masks[static]
            if layout is None:
                rows = LossRows(valid.flatten())
            else:
                slots = batch.metadata[f"target_depth_valid_mask:{layout}"][
                    :, -decoded_length:
                ]
                presence = output.logits[f"depth_occupancy:{layout}"].squeeze(-1)
                rows = LossRows.from_depth(valid, slots, presence)
            denominator = (
                denominators[int(static)] if denominators.ndim else denominators
            )
            logits, labels = readout.inputs(
                output, batch, rows, valid.shape[1], network
            )
            for group in readout.groups:
                raw = group.sums(logits, labels, rows, output, network)
                measured = raw.detach().to(accounting_dtype)
                sums.update(zip(group.names, measured.unbind(), strict=True))
                if group.enabled:
                    scaled = (
                        raw * group.weights * world_size / denominator.to(raw.dtype)
                    )
                    subtotal = scaled.sum()
                    total = subtotal if total is None else total + subtotal
                else:
                    scaled = torch.zeros_like(raw)
                components.update(zip(group.names, scaled.unbind(), strict=True))
            for name, keys in readout.hashes.items():
                sums[name] = torch.stack([sums[key] for key in keys]).mean()
                parts = tuple(components.pop(key) for key in keys)
                hash_component_losses[name] = parts
                components[name] = torch.stack(parts).sum()
        if total is None:
            raise RuntimeError("Loss calculation requires a positive-weight target.")
        regularization = output.regularization
        if regularization is None:
            regularization = network.regularization_loss(dataset.interface_name)
        if update is not None:
            regularization = regularization / update.batches
        backward_loss: Tensor = total + regularization
        return LossResult(
            backward_loss=backward_loss,
            target_losses={name: components[name] for name in target_names},
            accounting_sums=sums,
            accounting_count=local_count.detach(),
            component_losses=hash_component_losses,
            global_count=global_count,
        )

    def finalize_accounting(
        self,
        sums: dict[str, Tensor],
        count: Tensor,
        dataset: DatasetRuntime,
        *,
        allow_empty: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        targets = list(dataset.interface.target_columns)
        reduced_sums, reduced_count = self.reduce_accounting(sums, count, targets)
        return self.finalize_reduced_accounting(
            reduced_sums,
            reduced_count,
            dataset,
            allow_empty=allow_empty,
        )

    def reduce_accounting(
        self,
        sums: dict[str, Tensor],
        count: Tensor,
        targets: list[str],
    ) -> tuple[dict[str, Tensor], Tensor]:
        """Reduce unweighted per-target sums and their token and/or window counts."""
        targets = targets + sorted(set(sums) - set(targets))
        values = torch.stack([sums[target] for target in targets])
        packed = torch.cat((values, count.to(values.dtype).reshape(-1)))
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        return (
            {target: packed[index] for index, target in enumerate(targets)},
            packed[len(targets) :].reshape_as(count),
        )

    def finalize_reduced_accounting(
        self,
        sums: dict[str, Tensor],
        count: Tensor,
        dataset: DatasetRuntime,
        *,
        allow_empty: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Apply the dataset's current loss weights to reduced accounting sums."""
        logical_targets = list(dataset.interface.target_columns)
        targets = logical_targets + sorted(set(sums) - set(logical_targets))
        if not count.any().item():
            if not allow_empty:
                raise RuntimeError("No valid loss tokens found.")
            zero = next(iter(sums.values())).new_zeros(())
            return zero, {target: zero.clone() for target in targets}
        configured = dataset.learning.loss_weights or {}
        static_targets = set(getattr(dataset.interface, "static_target_columns", ()))
        owners = logical_targets.copy()
        weights = [configured.get(name, 1.0) for name in logical_targets]
        for key in targets[len(logical_targets) :]:
            owner = key[len("@hash/") :].rsplit("/", 1)[0]
            widths = dataset.interface.categorical_hash_contracts[owner]["widths"]
            owners.append(owner)
            weights.append(configured.get(owner, 1.0) / len(widths))
        denominators = count.clamp_min(1)
        if denominators.ndim:
            static = [int(name in static_targets) for name in owners]
            denominators = denominators[static]
        values = torch.stack([sums[name] for name in targets])
        losses = values / denominators * values.new_tensor(weights)
        total = losses[: len(logical_targets)].sum()
        return total, dict(zip(targets, losses.unbind(), strict=True))
