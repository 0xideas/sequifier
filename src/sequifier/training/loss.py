"""Objective-aware loss calculation outside the network."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor

from sequifier.io.batch import SequifierBatch
from sequifier.io.tensors import transfer_tensor
from sequifier.model.network import ComposableTransformerNetwork, ModelOutput
from sequifier.training.runtime import DatasetRuntime


@dataclass(frozen=True)
class PreparedBatch:
    features: dict[str, Tensor]
    targets: dict[str, Tensor]
    metadata: dict[str, Tensor]
    loss_targets: dict[str, Tensor] | None = None
    loss_valid_mask: Tensor | None = None


def supervised_forward(
    network,
    batch: PreparedBatch,
    dataset: DatasetRuntime,
    *,
    trace=None,
) -> ModelOutput:
    """Run the phase objective with labels visible only to teacher-forced decoding."""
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
            raise RuntimeError(f"Missing target columns: {sorted(missing)!r}.")
        valid_mask = batch.loss_valid_mask
        targets = batch.loss_targets
        if targets is None or valid_mask is None:
            # Compatibility for callers constructing PreparedBatch directly.
            valid_mask = dataset.objective.build_loss_mask(batch.metadata)
            transformed, valid_mask = dataset.objective.transform_targets_for_loss(
                batch.targets, valid_mask
            )
            targets = {
                target: dataset.objective.target_values_for_loss(target, transformed)
                for target in target_names
            }
        decoded_length = max(value.shape[1] for value in output.logits.values())
        static_targets = set(getattr(interface, "static_target_columns", ()))
        if static_targets == set(target_names):
            valid_mask = valid_mask.any(dim=1, keepdim=True)
        else:
            valid_mask = valid_mask[:, -decoded_length:]
        flat_mask = valid_mask.reshape(-1).bool()
        local_count = flat_mask.sum(dtype=torch.int64)
        sums: dict[str, Tensor] = {}
        components: dict[str, Tensor] = {}
        hash_component_losses: dict[str, tuple[Tensor, ...]] = {}
        global_count = local_count.detach().clone()
        world_size = (
            dist.get_world_size()
            if dist.is_available() and dist.is_initialized()
            else 1
        )
        if world_size > 1:
            dist.all_reduce(global_count, op=dist.ReduceOp.SUM)
        denominator = global_count.clamp_min(1)
        total: Tensor | None = None
        for target in target_names:
            kind = interface.target_column_types[target]
            if (
                target in interface.categorical_hashing
                and target not in output.auxiliary_logits
            ):
                raise RuntimeError(
                    f"Hashed target {target!r} is missing auxiliary component logits; "
                    "resolved candidate scores cannot be used for loss."
                )
            logits = output.logits[target]
            flat_mask = valid_mask.reshape(-1).bool()
            slot_weights = None
            occupancy_sum = None
            if logits.ndim == 4:
                layout_name = interface.depth_layouts.column_to_layout[target]
                mask_key = f"target_depth_valid_mask:{layout_name}"
                slot_mask = batch.metadata[mask_key]
                slot_mask = slot_mask[:, -decoded_length:]
                occupied = slot_mask & valid_mask.unsqueeze(-1)
                slot_weights = (
                    slot_mask.sum(-1, keepdim=True)
                    .clamp_min(1)
                    .reciprocal()
                    .expand_as(slot_mask)[occupied]
                )
                flat_mask = occupied.flatten()
                presence = output.logits[f"depth_occupancy:{layout_name}"].squeeze(-1)
                occupancy_sum = (
                    torch.nn.functional.binary_cross_entropy_with_logits(
                        presence[valid_mask],
                        slot_mask[valid_mask].float(),
                        reduction="sum",
                    )
                    / slot_mask.shape[-1]
                )
            elif logits.shape[1] == 1 and decoded_length > 1:
                logits = logits.expand(-1, decoded_length, -1)
            target_values = targets[target]
            target_values = target_values[:, -decoded_length:].reshape(-1)
            excluded: Tensor | None = None
            if kind == "categorical":
                global_ids = target_values.to(torch.int64)
                # A masked position has no target. Keep its placeholder ID in
                # range before the decoder lookup and any hash-code encoding.
                safe_global_ids = global_ids.masked_fill(~flat_mask, 0)
                lookup = torch.tensor(
                    dataset.interface.target_global_to_decoder[target],
                    device=global_ids.device,
                )
                target_for_loss = lookup[safe_global_ids]
                excluded = target_for_loss < 0
                if target in output.auxiliary_logits:
                    codec = (
                        network.resolve_interface(dataset.interface_name)
                        .require_decoder()
                        .hash_codec(target)
                    )
                    if bool((excluded & flat_mask).any()):
                        raise ValueError(
                            f"Categorical target {target!r} contains excluded special "
                            "tokens at valid loss positions."
                        )
                    safe_ids = safe_global_ids.masked_fill(excluded, 0)
                    codes = codec.encode(safe_ids)
                    component_sums = []
                    for index, component_logits in enumerate(
                        output.auxiliary_logits[target]
                    ):
                        if component_logits.shape[1] == 1 and decoded_length > 1:
                            component_logits = component_logits.expand(
                                -1, decoded_length, -1
                            )
                        flat_logits = component_logits.float().reshape(
                            -1, codec.widths[index]
                        )
                        label = codes[:, index]
                        if flat_logits.shape[0] != flat_mask.numel():
                            raise RuntimeError(
                                f"Loss/mask size mismatch for {target!r}"
                            )
                        criterion = dataset.criteria[target]
                        losses = criterion(flat_logits[flat_mask], label[flat_mask])
                        if slot_weights is not None:
                            losses = losses * slot_weights
                        component_sums.append(
                            losses.sum()
                            + (occupancy_sum if occupancy_sum is not None else 0)
                        )
                    sums[target] = sum(component_sums) / len(component_sums)
                    for index, value in enumerate(component_sums):
                        sums[f"@hash/{target}/{index}"] = value
                    weight = float(
                        (dataset.learning.loss_weights or {}).get(target, 1.0)
                    )
                    scaled = tuple(
                        value
                        * (weight / len(component_sums))
                        * world_size
                        / denominator.to(value.dtype)
                        for value in component_sums
                    )
                    hash_component_losses[target] = scaled
                    components[target] = sum(scaled)
                    if weight > 0:
                        total = (
                            components[target]
                            if total is None
                            else total + components[target]
                        )
                    continue
                logits_for_loss = logits.float().reshape(
                    -1, dataset.interface.target_n_classes[target]
                )
            elif kind == "real":
                logits_for_loss = logits.reshape(-1)
                target_for_loss = target_values
            else:
                raise ValueError(f"Unknown target column type {kind!r}.")
            output_count = logits_for_loss.shape[0]
            if (
                output_count != target_for_loss.numel()
                or output_count != flat_mask.numel()
            ):
                raise RuntimeError(
                    f"Loss/mask size mismatch for {target!r}: "
                    f"output={output_count}, target={target_for_loss.numel()}, "
                    f"mask={flat_mask.numel()}."
                )
            if excluded is not None:
                if bool((excluded & flat_mask).any()):
                    raise ValueError(
                        f"Categorical target {target!r} contains excluded special "
                        "tokens at valid loss positions."
                    )
                target_for_loss = target_for_loss.masked_fill(excluded, 0)
            criterion = dataset.criteria[target]
            # Invalid rows must be outside the criterion's backward graph.
            predictions = logits_for_loss[flat_mask]
            labels = target_for_loss[flat_mask]
            if isinstance(criterion, torch.nn.GaussianNLLLoss):
                from sequifier.io.preprocessing import NORMALIZATION_EPSILON
                from sequifier.model.prediction_distribution import (
                    RealPredictionDistribution,
                )

                field = interface.prediction_distributions.get(target)
                if field is None or field.type != "real":
                    raise ValueError(
                        f"{target}: GaussianNLLLoss requires a real prediction_distributions entry"
                    )
                dtype = (
                    torch.float32 if predictions.device.type == "mps" else torch.float64
                )
                residual = labels.to(dtype) - predictions.to(dtype)
                statistics = interface.selected_columns_statistics.get(target)
                if statistics is not None and interface.normalize_real_columns:
                    # Translation cancels in a Gaussian density. Scale the residual
                    # directly to preserve small differences at large physical offsets.
                    residual = residual * (statistics["std"] + NORMALIZATION_EPSILON)
                scale = output.prediction_scales.get(target)
                if scale is None:
                    # Fixed scales and callers supplying their own ModelOutput.
                    route = network.resolve_interface(dataset.interface_name)
                    scale = route.prediction_scale(target)
                distribution = RealPredictionDistribution(
                    torch.zeros_like(residual), scale
                )
                raw = -distribution.log_prob(residual)
                sums[target] = (
                    raw * slot_weights if slot_weights is not None else raw
                ).sum()
            else:
                predictions = predictions.float()
                if kind == "real":
                    labels = labels.to(predictions.dtype)
                elif isinstance(criterion, torch.nn.NLLLoss):
                    predictions = predictions.log_softmax(dim=-1)
                raw = criterion(predictions, labels)
                if raw.numel() != labels.numel():
                    raise RuntimeError(
                        f"Loss/mask size mismatch for {target!r}: "
                        f"{raw.numel()} != {labels.numel()}."
                    )
                sums[target] = (
                    raw * slot_weights if slot_weights is not None else raw
                ).sum()
            if occupancy_sum is not None:
                sums[target] = sums[target] + occupancy_sum
            weight = float((dataset.learning.loss_weights or {}).get(target, 1.0))
            if weight == 0.0:
                components[target] = sums[target].detach().new_zeros(())
                continue
            component = (
                sums[target] * weight * world_size / denominator.to(sums[target].dtype)
            )
            components[target] = component
            total = component if total is None else total + component
        if total is None:
            raise RuntimeError("Loss calculation requires a positive-weight target.")
        regularization = output.regularization
        if regularization is None:
            regularization = network.regularization_loss(dataset.interface_name)
        backward_loss: Tensor = total + regularization
        accounting_dtype = (
            torch.float32 if backward_loss.device.type == "mps" else torch.float64
        )
        return LossResult(
            backward_loss=backward_loss,
            target_losses=components,
            accounting_sums={
                name: value.detach().to(accounting_dtype)
                for name, value in sums.items()
            },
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
        """Reduce unweighted per-target sums and their shared token count."""
        targets = targets + sorted(set(sums) - set(targets))
        packed = torch.stack(
            [sums[target] for target in targets]
            + [count.to(next(iter(sums.values())).dtype)]
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        return (
            {target: packed[index] for index, target in enumerate(targets)},
            packed[-1],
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
        if count.item() == 0:
            if not allow_empty:
                raise RuntimeError("No valid loss tokens found.")
            zero = next(iter(sums.values())).new_zeros(())
            return zero, {target: zero.clone() for target in targets}
        target_losses = {}
        for target in targets:
            if target in logical_targets:
                weight = float((dataset.learning.loss_weights or {}).get(target, 1.0))
            else:
                logical = target[len("@hash/") :].rsplit("/", 1)[0]
                width_count = len(
                    dataset.interface.categorical_hash_contracts[logical]["widths"]
                )
                weight = (
                    float((dataset.learning.loss_weights or {}).get(logical, 1.0))
                    / width_count
                )
            target_losses[target] = sums[target] / count * weight
        zero = next(iter(sums.values())).new_zeros(())
        return sum(
            (target_losses[target] for target in logical_targets), start=zero
        ), target_losses
