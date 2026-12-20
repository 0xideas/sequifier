"""Validation execution, baseline accounting, and class distributions."""

from __future__ import annotations

import json
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any

import torch
from pydantic import BaseModel
from torch.nn.functional import one_hot

from sequifier.helpers import construct_index_maps
from sequifier.io.tensors import gather_tensor
from sequifier.model.network import ModelOutput
from sequifier.runtime.precision import PrecisionPolicy
from sequifier.runtime.random_streams import rank_seed
from sequifier.special_tokens import bert_mask_index
from sequifier.training.loss import LossService, PreparedBatch, supervised_forward
from sequifier.training.loss_plan import readouts_for
from sequifier.training.metrics import class_shares
from sequifier.training.plan import CompiledSupervisedPhase
from sequifier.training.runtime import DatasetRuntimeRegistry, build_source_runtime


@dataclass(frozen=True)
class EvaluationContext:
    run_id: str
    session_id: str
    phase_index: int
    phase_epoch: int
    epoch: int
    training_batch: int
    training_batches_total: int
    global_step: int
    device: torch.device
    rank: int
    world_size: int
    distributed_strategy: Any
    kind: str = "validation"


@dataclass(frozen=True)
class EvaluationSourceResult:
    source: str
    dataset: str
    part: str | None
    total_loss: float
    target_losses: dict[str, float]
    baseline_loss: float
    baseline_target_losses: dict[str, float]
    class_distributions: dict[str, list[dict[str, Any]]]
    count: int
    elapsed_seconds: float
    accuracies: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationResult:
    sources: dict[str, EvaluationSourceResult] = field(default_factory=dict)

    @property
    def total_losses(self) -> dict[str, float]:
        return {name: result.total_loss for name, result in self.sources.items()}


@dataclass(frozen=True)
class BaselineAccounting:
    """Globally reduced baseline statistics before loss weighting."""

    sums: dict[str, torch.Tensor]
    count: torch.Tensor


class EvaluationService:
    def __init__(
        self, loss_service: LossService, *, precision: PrecisionPolicy | None = None
    ) -> None:
        self.loss_service = loss_service
        self.precision = precision
        self._baselines: dict[tuple[str, str], BaselineAccounting] = {}

    @staticmethod
    def _baseline_definition(dataset: Any) -> str:
        """Identify inputs that affect raw baseline loss statistics."""
        interface = dataset.interface
        learning = dataset.objective.config.learning

        def model_value(value: Any) -> Any:
            if isinstance(value, BaseModel):
                return value.model_dump(mode="json")
            if is_dataclass(value) and not isinstance(value, type):
                return asdict(value)
            return value

        definition = {
            "objective": dataset.objective.name,
            "objective_options": {
                "bert_spec": model_value(learning.bert_spec),
                "next_occurrence_config": model_value(learning.next_occurrence_config),
            },
            "window_view": model_value(interface.window_view),
            "window_stride": learning.window_stride,
            "generation_steps": learning.generation_steps,
            "prediction_length": interface.decoder.prediction_length,
            "target_columns": interface.target_columns,
            "static_target_columns": getattr(interface, "static_target_columns", ()),
            "target_column_types": interface.target_column_types,
            "target_decoder_ids": interface.target_decoder_ids,
            "target_global_to_decoder": interface.target_global_to_decoder,
            "criterion": dataset.learning.criterion,
            "class_weights": dataset.learning.class_weights,
        }
        return json.dumps(definition, sort_keys=True, separators=(",", ":"))

    def _baseline_output(
        self, prepared: PreparedBatch, dataset: Any, output: ModelOutput, network: Any
    ) -> ModelOutput:
        interface = dataset.interface
        logits = {
            key: torch.zeros_like(value)
            for key, value in output.logits.items()
            if key.startswith("depth_occupancy:")
        }
        auxiliary_logits = {}
        for target in interface.target_columns:
            decoded_length = output.logits[target].shape[1]
            criterion = dataset.criteria[target]
            values = dataset.objective.baseline_prediction_values(
                target,
                prepared.features,
                prepared.targets,
                interface.target_column_types[target],
            ).transpose(0, 1)
            if dataset.generation is not None:
                values = values[:, -1:].expand(-1, decoded_length)
            else:
                values = values[:, -decoded_length:]
            if interface.target_column_types[target] == "categorical":
                global_ids = values.to(torch.int64)
                if target in interface.categorical_hashing:
                    codec = (
                        network.resolve_interface(dataset.interface_name)
                        .require_decoder()
                        .hash_codec(target)
                    )
                    codes = codec.encode(global_ids)
                    auxiliary_logits[target] = tuple(
                        one_hot(codes[..., index], width).to(torch.float32)
                        for index, width in enumerate(codec.widths)
                    )
                lookup = torch.tensor(
                    dataset.interface.target_global_to_decoder[target],
                    device=values.device,
                )
                mapped = lookup[global_ids]
                values = one_hot(
                    mapped.clamp_min(0),
                    dataset.interface.target_n_classes[target],
                ).to(torch.float32) * (mapped >= 0).unsqueeze(-1)
            elif isinstance(criterion, torch.nn.PoissonNLLLoss) and criterion.log_input:
                # Persistence supplies rates. Keep the floor for zero counts
                # representable even when the input is half precision.
                dtype = torch.promote_types(values.dtype, torch.float32)
                values = values.to(dtype).clamp_min(criterion.eps).log()
            elif isinstance(criterion, torch.nn.BCEWithLogitsLoss):
                dtype = torch.promote_types(values.dtype, torch.float32)
                values = torch.logit(values.to(dtype), eps=torch.finfo(dtype).eps)
            elif isinstance(criterion, torch.nn.KLDivLoss):
                dtype = torch.promote_types(values.dtype, torch.float32)
                values = values.to(dtype).clamp_min(torch.finfo(dtype).tiny).log()
            if values.ndim + 1 == output.logits[target].ndim:
                values = values.unsqueeze(-1)
            logits[target] = values
        return ModelOutput(
            logits=logits,
            prediction_positions=slice(None),
            auxiliary_logits=auxiliary_logits,
            prediction_scales=output.prediction_scales,
            regularization=output.regularization,
        )

    def evaluate(
        self,
        network: Any,
        phase: CompiledSupervisedPhase,
        datasets: DatasetRuntimeRegistry,
        context: EvaluationContext,
        *,
        forward=None,
    ) -> EvaluationResult:
        results: dict[str, EvaluationSourceResult] = {}
        forward = network if forward is None else forward
        training_modes = [(module, module.training) for module in forward.modules()]
        forward.eval()
        try:
            autocast = self.precision.autocast() if self.precision else nullcontext()
            with torch.no_grad(), autocast:
                for source_config in phase.evaluation_sources:
                    started = time.perf_counter()
                    source = build_source_runtime(source_config, datasets, phase)
                    source.set_epoch(context.phase_epoch, "validation")
                    dataset = source.dataset
                    targets = list(dataset.interface.target_columns)
                    readouts = readouts_for(dataset)
                    groups = len(readouts.groups)
                    dtype = (
                        torch.float32 if context.device.type == "mps" else torch.float64
                    )
                    sums = {
                        target: torch.zeros((), device=context.device, dtype=dtype)
                        for target in targets
                    }
                    count = torch.zeros(
                        (groups,) if groups > 1 else (),
                        device=context.device,
                        dtype=dtype,
                    )
                    baseline_sums = {
                        target: torch.zeros((), device=context.device, dtype=dtype)
                        for target in targets
                    }
                    baseline_count = torch.zeros_like(count)
                    class_counts = {
                        target: torch.zeros(
                            dataset.interface.target_n_classes[target],
                            device=context.device,
                            dtype=torch.int64,
                        )
                        for target in dataset.class_share_columns
                    }
                    correct_counts = {
                        target: torch.zeros(
                            (), device=context.device, dtype=torch.int64
                        )
                        for target in dataset.interface.target_decoder_ids
                    }
                    accuracy_counts = {
                        target: torch.zeros_like(count)
                        for target, count in correct_counts.items()
                    }
                    mask_indices = {
                        target: bert_mask_index(dataset.objective.name, ids)
                        for target, ids in dataset.interface.target_decoder_ids.items()
                    }
                    baseline_key = (
                        source_config.source,
                        self._baseline_definition(dataset),
                    )
                    bert = phase.learning.bert_spec
                    # Corruption and learned Gaussian scales can change the
                    # baseline even when the validation rows stay the same.
                    cache_baseline = bert is None and not any(
                        isinstance(criterion, torch.nn.GaussianNLLLoss)
                        and target in dataset.interface.prediction_distributions
                        and dataset.interface.prediction_distributions[
                            target
                        ].scale.trainable
                        for target, criterion in dataset.criteria.items()
                    )
                    baseline_accounting = (
                        self._baselines.get(baseline_key) if cache_baseline else None
                    )
                    mask_seed = bert.evaluation_mask_seed if bert is not None else 0
                    if mask_seed == "run":
                        mask_seed = phase.seed
                    mask_seed = rank_seed(mask_seed, context.rank)
                    for batch_index, runtime_batch in enumerate(
                        source.iter_batches("validation")
                    ):
                        prepared = self.loss_service.prepare_batch(
                            runtime_batch.batch,
                            dataset,
                            context.device,
                            eval_seed=(
                                mask_seed
                                + context.phase_index * 1_000_003
                                + context.phase_epoch * 10_007
                                + batch_index
                            ),
                        )
                        dataset.metrics.evaluation_batches += 1
                        output = supervised_forward(forward, prepared, dataset)
                        expected_batch_size = next(
                            iter(prepared.features.values())
                        ).shape[0]
                        for target, logits in output.logits.items():
                            if logits.shape[0] != expected_batch_size:
                                raise ValueError(
                                    f"Expected input batch_size {expected_batch_size}, "
                                    f"got {logits.shape[0]} for target {target!r}."
                                )
                        loss = self.loss_service.calculate(
                            output, prepared, dataset, network
                        )
                        for target, value in loss.accounting_sums.items():
                            sums.setdefault(
                                target,
                                torch.zeros((), device=context.device, dtype=dtype),
                            )
                            sums[target] += value.to(dtype)
                        count += loss.accounting_count.to(dtype)
                        if baseline_accounting is None:
                            # Reuse the same projected targets and aligned depth masks.
                            baseline = self.loss_service.calculate(
                                self._baseline_output(
                                    prepared, dataset, output, network
                                ),
                                prepared,
                                dataset,
                                network,
                            )
                            for target, value in baseline.accounting_sums.items():
                                baseline_sums.setdefault(
                                    target,
                                    torch.zeros((), device=context.device, dtype=dtype),
                                )
                                baseline_sums[target] += value.to(dtype)
                            baseline_count += baseline.accounting_count.to(dtype)
                        valid_mask = prepared.loss_valid_mask
                        if valid_mask is None:
                            raise RuntimeError(
                                "Prepared validation batch is missing its loss mask."
                            )
                        if prepared.loss_targets is None:
                            raise RuntimeError(
                                "Prepared validation batch is missing loss targets."
                            )
                        for target in correct_counts:
                            logits = output.logits[target]
                            length = logits.shape[1]
                            mask = readouts.mask(
                                target, valid_mask, prepared.metadata, length
                            )
                            if logits.ndim == 4:
                                layout = (
                                    dataset.interface.depth_layouts.column_to_layout[
                                        target
                                    ]
                                )
                                mask = (
                                    mask.unsqueeze(-1)
                                    & prepared.metadata[
                                        f"target_depth_valid_mask:{layout}"
                                    ][:, -length:]
                                )
                            # Keep the full decoder vocabulary for the loss.
                            if (index := mask_indices[target]) is not None:
                                logits = logits.clone()
                                logits[..., index] = -torch.inf
                            predicted = logits.argmax(dim=-1)[mask]
                            labels = gather_tensor(
                                prepared.loss_targets[target][:, -length:], mask
                            ).long()
                            lookup = torch.tensor(
                                dataset.interface.target_global_to_decoder[target],
                                device=labels.device,
                            )
                            correct_counts[target] += (
                                predicted == lookup[labels]
                            ).sum()
                            accuracy_counts[target] += mask.sum()
                            if target in class_counts:
                                counts = class_counts[target]
                                counts += torch.bincount(
                                    predicted, minlength=counts.numel()
                                )
                    reduced_sums, global_count = self.loss_service.reduce_accounting(
                        sums, count, targets
                    )
                    total, target_values = (
                        self.loss_service.finalize_reduced_accounting(
                            reduced_sums, global_count, dataset
                        )
                    )
                    if (
                        correct_counts
                        and torch.distributed.is_available()
                        and torch.distributed.is_initialized()
                    ):
                        for count_tensor in accuracy_counts.values():
                            torch.distributed.all_reduce(
                                count_tensor, op=torch.distributed.ReduceOp.SUM
                            )
                        for correct in correct_counts.values():
                            torch.distributed.all_reduce(
                                correct, op=torch.distributed.ReduceOp.SUM
                            )
                    accuracies = {
                        target: float(correct.item())
                        / int(accuracy_counts[target].item())
                        for target, correct in correct_counts.items()
                        if accuracy_counts[target].item()
                    }
                    if baseline_accounting is None:
                        reduced_sums, reduced_count = (
                            self.loss_service.reduce_accounting(
                                baseline_sums, baseline_count, targets
                            )
                        )
                        baseline_accounting = BaselineAccounting(
                            sums={
                                target: value.detach().clone()
                                for target, value in reduced_sums.items()
                            },
                            count=reduced_count.detach().clone(),
                        )
                        if cache_baseline:
                            self._baselines[baseline_key] = baseline_accounting
                    baseline_total, baseline_values = (
                        self.loss_service.finalize_reduced_accounting(
                            baseline_accounting.sums,
                            baseline_accounting.count,
                            dataset,
                        )
                    )
                    # Strict validation requires every positive-weight target.
                    assert total is not None and baseline_total is not None
                    baseline_total_value = float(baseline_total.item())
                    baseline_target_values = {
                        name: float(value.item())
                        for name, value in baseline_values.items()
                        if value is not None
                    }
                    distributions: dict[str, list[dict[str, Any]]] = {}
                    index_maps = construct_index_maps(
                        dataset.interface.id_maps,
                        list(class_counts),
                        True,
                        label_types=dataset.interface.categorical_label_types,
                    )
                    for target, counts in class_counts.items():
                        if (
                            torch.distributed.is_available()
                            and torch.distributed.is_initialized()
                        ):
                            torch.distributed.all_reduce(counts)
                        ids = dataset.interface.target_decoder_ids[target]
                        distributions[target] = class_shares(
                            ids, index_maps[target], counts.tolist()
                        )
                    results[source_config.source] = EvaluationSourceResult(
                        source=source_config.source,
                        dataset=source_config.dataset,
                        part=source_config.part,
                        total_loss=float(total.item()),
                        target_losses={
                            name: float(value.item())
                            for name, value in target_values.items()
                            if value is not None
                        },
                        accuracies=accuracies,
                        baseline_loss=baseline_total_value,
                        baseline_target_losses=baseline_target_values,
                        class_distributions=distributions,
                        count=int(global_count.reshape(-1)[0].item()),
                        elapsed_seconds=time.perf_counter() - started,
                    )
        finally:
            for module, training in training_modes:
                module.training = training
        return EvaluationResult(results)
