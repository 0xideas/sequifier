"""Training command composition and PT inference entry points."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from sequifier.artifacts.model_artifact import restore_execution_network
from sequifier.config.inference_common import ResolvedInferenceModel
from sequifier.config.train_config import (
    load_training_request,
    resolve_training_request,
)
from sequifier.helpers import get_torch_dtype
from sequifier.io.tensors import transfer_tensor
from sequifier.model.embedding import embedding_layer_trace_site
from sequifier.model.generation import GROUP_CHOICES
from sequifier.model.horizontal import forecast_groups
from sequifier.model.tracing import CaptureRequest
from sequifier.training.coordinator import run_training as run_training
from sequifier.typechecking import beartype


@dataclass
class LoadedInferenceModel:
    """Execution metadata alongside the sole weight-owning network."""

    network: Any
    config: Any
    interface_name: str

    @property
    def interface(self) -> Any:
        return self.config.interface(self.interface_name)

    @property
    def categorical_columns(self) -> list[str]:
        return list(self.interface.categorical_columns)

    @property
    def target_decoder_ids(self) -> dict[str, list[int]]:
        return dict(self.interface.target_decoder_ids)


@beartype
def train(
    args: Any, args_config: dict[str, Any], *, preview: bool = False, lineage=None
) -> None:
    config_path = args.config_path or "configs/train.yaml"
    from sequifier.planning.training import (
        command_identity,
        completed_request,
        training_plan,
    )

    config_files = []
    authored, metadata, request = load_training_request(
        config_path, args_config, args.skip_metadata, input_paths=config_files
    )
    identity = command_identity(authored, metadata, request)
    from sequifier.planning.artifacts import ProjectFiles

    project = ProjectFiles(authored.run.project_root)
    identity["config_files"] = project.require(config_files)
    identity["config_path"] = project.name(Path(config_path).resolve())
    from sequifier.training.distributed_strategy import on_writer
    from sequifier.training.launch import command_writer

    with command_writer(authored.run, preview=preview) as writer:
        if on_writer(
            writer,
            lambda: completed_request(
                authored.run,
                identity,
                preview=preview,
                replace=getattr(args, "replace", False),
                lineage=lineage,
            ),
        ):
            return
        if preview and not lineage:
            from sequifier.planning.training import preview_new_training

            if preview_new_training(authored):
                return
        random_request = (
            authored if authored.run.reproducibility.seed == "random" else None
        )
        if random_request is not None:
            from sequifier.artifacts.run_checkpoint import read_resume_seed
            from sequifier.config.command_ownership import bind_request_seed
            from sequifier.config.train_config import SequifierConfig

            seed = read_resume_seed(authored.run, identity=identity)
            authored = SequifierConfig.model_validate(
                bind_request_seed(request, 0 if seed is None else seed)
            )
        config = resolve_training_request(
            authored, metadata, args.skip_metadata
        ).resolved
        if random_request is not None:
            config._random_seed_inputs = (
                random_request,
                metadata if args.skip_metadata else None,
            )
        config._command_identity = identity
        if preview:
            if lineage:
                from sequifier.planning.training import show_global_training_preview

                show_global_training_preview(
                    config, lineage, getattr(args, "replace", False)
                )
            else:
                training_plan(config).show_preview(config)
        else:
            run_training(config)


@beartype
def load_inference_model(
    model: ResolvedInferenceModel,
    device: str,
    infer_with_dropout: bool,
) -> LoadedInferenceModel:
    execution, name = model.execution, model.interface_name
    assert model.artifact is not None and execution is not None and name is not None
    network = restore_execution_network(model.artifact, execution, device)
    network.eval()
    if infer_with_dropout:
        for module in network.modules():
            from sequifier.model.layers import SelfAttention

            if isinstance(module, (nn.Dropout, nn.MultiheadAttention, SelfAttention)):
                module.train()
    return LoadedInferenceModel(network, execution, name)


def _tensor_batches(
    model: LoadedInferenceModel,
    x: list[dict[str, np.ndarray]],
    metadata: list[dict[str, np.ndarray]],
    device: str,
    column_data_types: dict[str, torch.dtype],
):
    categorical = set(model.categorical_columns)
    layer_types = model.config.options.layer_type_dtypes or {}
    reference_dtype = get_torch_dtype(layer_types.get("linear", "float32"))
    target_device = torch.device(device)
    for index, features in enumerate(x):
        values = {
            column: transfer_tensor(
                torch.from_numpy(array),
                target_device,
                dtype=(
                    torch.uint8
                    if column.startswith("__image:")
                    or column == "__preconditioning_image"
                    else torch.int64
                    if column in categorical
                    else column_data_types.get(column, reference_dtype)
                ),
            )
            for column, array in features.items()
        }
        metadata_values = {
            column: torch.from_numpy(array).to(device)
            for column, array in (metadata[index] if metadata else {}).items()
        }
        yield values, metadata_values


@beartype
def infer_with_embedding_model(
    model: LoadedInferenceModel,
    x: list[dict[str, np.ndarray]],
    device: str,
    metadata: list[dict[str, np.ndarray]],
    column_data_types: dict[str, torch.dtype],
) -> np.ndarray:
    sites = tuple(
        embedding_layer_trace_site(name) for name in model.config.embedding_layer_names
    )
    outputs = []
    with torch.no_grad():
        for features, metadata_values in _tensor_batches(
            model, x, metadata, device, column_data_types
        ):
            route = model.network.resolve_interface(model.interface_name)
            if route.horizontal:
                from sequifier.export.embedding import EmbeddingNetwork

                view = EmbeddingNetwork(
                    model.network,
                    model.interface_name,
                    tuple(model.config.embedding_layer_names),
                )
                array = view(features, metadata_values).transpose(0, 1).cpu().numpy()
                outputs.append(array.reshape(-1, array.shape[-1]))
                continue
            traced = model.network.trace(
                features,
                metadata_values,
                CaptureRequest(sites=sites),
                interface_name=model.interface_name,
            )
            embedding = torch.cat(
                [
                    traced.captures[site][:, -route.prediction_length :]
                    for site in sites
                ],
                dim=-1,
            )
            array = embedding.cpu().float().numpy()
            outputs.append(array.reshape(-1, array.shape[-1]))
    return np.concatenate(outputs, axis=0)


def infer_observed_memory(model, features, metadata, device, column_data_types):
    route = model.network.resolve_interface(model.interface_name)
    batches = []
    with torch.no_grad():
        for inputs, masks in _tensor_batches(
            model, features, metadata, device, column_data_types
        ):
            memory = route.observed_memory(inputs, masks)
            if memory.element_size() < 4:
                memory = memory.float()
            batches.append(memory.cpu().numpy())
    return np.concatenate(batches)


@beartype
def infer_with_generative_model(
    model: LoadedInferenceModel,
    x: list[dict[str, np.ndarray]],
    device: str,
    size: int,
    target_columns: list[str],
    metadata: list[dict[str, np.ndarray]],
    column_data_types: dict[str, torch.dtype],
) -> dict[str, np.ndarray]:
    outputs: list[dict[str, Tensor]] = []
    with torch.no_grad():
        for features, metadata_values in _tensor_batches(
            model, x, metadata, device, column_data_types
        ):
            route = model.network.resolve_interface(model.interface_name)
            if route.horizontal:
                logits = forecast_groups(
                    model.network, features, metadata_values, model.interface_name
                )
            else:
                result = model.network(
                    features, metadata_values, interface_name=model.interface_name
                )
                logits = {
                    name: v[:, result.prediction_positions]
                    for name, v in result.logits.items()
                }
            batch = {}
            for name, value in logits.items():
                if name != GROUP_CHOICES:
                    value = value.float()
                if route.target_column_types.get(name) == "categorical":
                    value = torch.log_softmax(value, dim=-1)
                batch[name] = value.cpu()
            outputs.append(batch)
    return {
        target: np.concatenate(
            [batch[target].flatten(0, 1).numpy() for batch in outputs],
            axis=0,
        )[:size]
        for target in outputs[0]
        if target in target_columns
        or target == GROUP_CHOICES
        or target.startswith("depth_occupancy:")
    }
