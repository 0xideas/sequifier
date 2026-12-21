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
from sequifier.training.loss_plan import (
    PREPARED_MASK_OBJECTIVES,
    LossPlan,
    LossRows,
    readouts_for,
)
from sequifier.training.runtime import DatasetRuntime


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
    teachers = None
    if dataset.generation is None:
        teachers = dict(batch.loss_targets)
        teachers.update(
            (key, value)
            for key, value in batch.metadata.items()
            if key.startswith("target_observation_mask:")
        )
    return network(
        batch.features,
        batch.metadata,
        interface_name=dataset.interface_name,
        generation=dataset.generation,
        teacher_targets=teachers,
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
        # Per-column observation masks share the same underlying input or
        # target tensor. Transfer each distinct tensor only once.
        transferred = {}
        metadata = {}
        for key, value in batch.metadata.items():
            if id(value) not in transferred:
                transferred[id(value)] = transfer_tensor(value, device)
            metadata[key] = transferred[id(value)]
        features, targets, metadata = dataset.objective.prepare_batch(
            features, targets, metadata, eval_seed=eval_seed
        )
        features.update(static_features)
        loss_valid_mask = dataset.objective.build_loss_mask(metadata)
        # Project validity along with labels for final-value and next-occurrence views.
        target_masks = {
            k: v
            for k, v in metadata.items()
            if k.startswith(("target_depth_valid_mask:", "target_observation_mask:"))
        }
        transformed_targets, loss_valid_mask = (
            dataset.objective.transform_targets_for_loss(
                {**targets, **target_masks}, loss_valid_mask
            )
        )
        for key in target_masks:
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
        """Pool the readout denominators before backward through the shared backbone."""
        interface = dataset.interface
        generation = getattr(dataset, "generation", None)
        if generation is not None:
            length = generation.steps
        else:
            context_length = interface.window_view.context_length
            length = context_length - interface.decoder.support_length + 1
        pending: deque[SequifierBatch | PreparedBatch] = deque()
        counts = []
        for batch in batches:
            if dataset.objective.name in PREPARED_MASK_OBJECTIVES:
                # The objective selects valid positions during preparation.
                prepared = self.prepare_batch(batch, dataset, device)
                pending.append(prepared)
                mask, metadata = prepared.loss_valid_mask, prepared.metadata
            else:
                # Keep ordinary inputs on the host until their forward pass.
                pending.append(batch)
                metadata = batch.metadata
                mask = dataset.objective.build_loss_mask(metadata)
            counts.append(readouts_for(dataset).counts(mask, metadata, length))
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
        readouts = readouts_for(dataset)
        local_count = readouts.counts(
            batch.loss_valid_mask, batch.metadata, decoded_length
        )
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
        for (index, layout), readout in plan.readouts.items():
            if index not in masks:
                masks[index] = readouts.mask(
                    readout.names[0],
                    batch.loss_valid_mask,
                    batch.metadata,
                    decoded_length,
                )
            valid = masks[index]
            if layout is None:
                rows = LossRows(valid.flatten())
            else:
                slots = batch.metadata[f"target_depth_valid_mask:{layout}"][
                    :, -decoded_length:
                ]
                presence = output.logits[f"depth_occupancy:{layout}"].squeeze(-1)
                rows = LossRows.from_depth(valid, slots, presence)
            denominator = denominators[index] if denominators.ndim else denominators
            logits, labels = readout.inputs(
                output, batch, rows, valid.shape[1], network
            )
            for group in readout.groups:
                raw = group.sums(logits, labels, rows, output, network)
                measured = raw.detach().to(accounting_dtype)
                sums.update(zip(group.names, measured.unbind(), strict=True))
                if group.enabled:
                    weights = group.weights.to(raw.dtype)
                    scaled = raw * weights * world_size / denominator.to(raw.dtype)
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
    ) -> tuple[Tensor | None, dict[str, Tensor | None]]:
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
    ) -> tuple[Tensor | None, dict[str, Tensor | None]]:
        """Report weighted means only for targets with labels across all ranks."""
        logical_targets = list(dataset.interface.target_columns)
        targets = logical_targets + sorted(set(sums) - set(logical_targets))
        counts = count.flatten().tolist()
        if not any(counts):
            if not allow_empty:
                raise RuntimeError("No valid loss tokens found.")
            return None, {name: None for name in targets}
        configured = dataset.learning.loss_weights or {}
        owners = logical_targets.copy()
        weights = [configured.get(name, 1.0) for name in logical_targets]
        for key in targets[len(logical_targets) :]:
            owner = key[len("@hash/") :].rsplit("/", 1)[0]
            widths = dataset.interface.categorical_hash_contracts[owner]["widths"]
            owners.append(owner)
            weights.append(configured.get(owner, 1.0) / len(widths))
        indices = readouts_for(dataset).indices
        missing = {name for name in logical_targets if not counts[indices[name]]}
        required = {name for name in logical_targets if configured.get(name, 1.0) > 0}
        if not allow_empty and (absent := sorted(required & missing)):
            raise RuntimeError(
                f"No valid loss tokens for positive-weight targets: {brief(absent)}."
            )
        denominators = count
        if count.ndim:
            denominators = count[[indices[name] for name in owners]]
        values = torch.stack([sums[name] for name in targets])
        scales = values.new_tensor(weights)
        # A disabled target's raw sum may be nonfinite, even for a valid batch.
        values = values.masked_fill(scales == 0, 0)
        losses = values / denominators.clamp_min(1) * scales
        total = losses[: len(logical_targets)].sum() if required - missing else None
        return total, {
            name: None if owner in missing else loss
            for name, owner, loss in zip(targets, owners, losses.unbind(), strict=True)
        }
