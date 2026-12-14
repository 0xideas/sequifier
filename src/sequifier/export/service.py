"""Plan and publish portable models and interface-bound ONNX graphs."""

from __future__ import annotations

import json
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from sequifier.artifacts.model_artifact import (
    restore_model_artifact,
    save_model_artifact,
)
from sequifier.artifacts.model_export import onnx_model_config
from sequifier.export.embedding import EmbeddingModelExporter
from sequifier.export.onnx import OnnxModelExporter
from sequifier.io.output_paths import model_export_directory
from sequifier.model.embedding import ONNX_EMBEDDING_LAYER_NAMES_KEY
from sequifier.model.execution_schema import MODEL_CONFIG_KEY
from sequifier.runtime.random_state import evaluation_rng
from sequifier.special_tokens import ONNX_CATEGORICAL_TARGET_CODECS_KEY


@dataclass(frozen=True)
class ExportTarget:
    selection: str
    purpose: str
    interface: str | None = None


def graph_interfaces(config):
    """Select the interfaces used by each graph's execution contract."""
    prediction = {
        dataset.model_interface for dataset in config.dataset_training.values()
    }
    policy = {
        phase.model_interface
        for phase in config.training_plan
        if phase.algorithm != "supervised"
    }
    settings = config.run.export
    if settings.prediction and settings.prediction.onnx:
        if settings.prediction.onnx_task != "policy":
            yield from (("prediction", name) for name in sorted(prediction))
        if settings.prediction.onnx_task != "forecast":
            yield from (("policy", name) for name in sorted(policy))
    if settings.embedding and settings.embedding.onnx:
        yield from (("embedding", name) for name in sorted(prediction | policy))


def export_plan(config, selections):
    """Map each requested logical output to the physical file that serves it."""
    canonical = Path(config.outputs.model_path)
    directory = model_export_directory(config)
    settings = config.run.export
    portable = any(
        formats and formats.pt for formats in (settings.prediction, settings.embedding)
    )
    paths = {ExportTarget("selected", "pt"): canonical}
    owners = {tuple(selections["selected"]): "selected"}
    graphs = list(graph_interfaces(config))
    for selection in settings.selections:
        if selection not in selections:
            if selection == "best":
                raise ValueError("Best weights require a finite evaluation")
            raise ValueError(f"No {selection} model weights available for export")
        owner = owners.setdefault(tuple(selections[selection]), selection)
        stem = f"{canonical.stem}-{owner}"
        if portable:
            paths[ExportTarget(selection, "pt")] = (
                canonical if owner == "selected" else directory / f"{stem}.pt"
            )
        for purpose, interface in graphs:
            paths[ExportTarget(selection, purpose, interface)] = (
                directory / f"{stem}-{purpose}-{interface}.onnx"
            )
    return paths


def export_paths_by_selection(config, selections):
    paths = {}
    for target, path in export_plan(config, selections).items():
        paths.setdefault(target.selection, []).append(str(path))
    return paths


@contextmanager
def export_set(config, *, replace=False):
    """Replace the optional export directory once all requested members are ready."""
    from sequifier.io.atomic import publish_directory
    from sequifier.planning.ownership import output_directory

    destination = model_export_directory(config)
    if destination.exists() and not replace:
        from sequifier.io.output_paths import run_manifest_path
        from sequifier.planning.catalog import current_receipt

        report = current_receipt(
            config.project_root, run_manifest_path(config), "train"
        )
        identity = config._command_identity or {}
        replace = bool(
            report
            and report["settings"].get("config_path") == identity.get("config_path")
            and (Path(config.project_root) / report["model_path"]).absolute()
            == Path(config.outputs.model_path).absolute()
        )
        if not replace:
            raise FileExistsError(destination)
    output_directory(destination.parent)
    with TemporaryDirectory(
        prefix=f".{destination.name}-", dir=destination.parent
    ) as work:
        stage = Path(work) / "exports"
        stage.mkdir()
        yield stage
        if any(stage.iterdir()):
            publish_directory(stage, destination, replace=replace)
        elif destination.exists():
            destination.rename(Path(work) / "retired")


def _export_graphs(config, artifact, targets):
    """Trace each graph from these weights and its selected interface."""
    network = execution = None
    exporter = OnnxModelExporter()
    for target, path in targets:
        name = target.interface
        if target.purpose == "policy":
            from sequifier.export.policy import export_policy_graph

            export_policy_graph(config, artifact, name, path)
            continue
        if network is None:
            network, execution, _ = restore_model_artifact(artifact)
            network.eval()
        assert execution is not None
        interface = execution.interface(name)
        metadata = {
            MODEL_CONFIG_KEY: onnx_model_config(artifact.model_config.values, name),
            ONNX_CATEGORICAL_TARGET_CODECS_KEY: json.dumps(
                interface.target_decoder_ids
            ),
        }
        module, bound_name = network, name
        if target.purpose == "embedding":
            module = EmbeddingModelExporter().build(network, name, execution)
            bound_name = None
            metadata[ONNX_EMBEDDING_LAYER_NAMES_KEY] = json.dumps(
                execution.embedding_layer_names
            )
        graph = getattr(config.run.export, target.purpose).onnx
        exporter.export(
            module,
            interface,
            path,
            interface_name=bound_name,
            batch_size=graph.batch_size,
            context_length=execution.options.context_length,
            training=graph.with_dropout,
            metadata=metadata,
        )


def _with_embedding_sites(artifact, layers):
    if artifact.model_config.values["embedding_layer_names"] == layers:
        return artifact
    contract = replace(
        artifact.model_config,
        values={**artifact.model_config.values, "embedding_layer_names": layers},
    )
    return replace(artifact, model_config=contract)


def publish_exports(
    config, selections, artifact_for, *, canonical=True, optional=True, replace=False
):
    """Publish requested outputs once per distinct weight selection."""
    plan = export_plan(config, selections)
    model_path = Path(config.outputs.model_path)
    destinations = tuple(dict.fromkeys(plan.values()))
    groups = {}
    for target, path in plan.items():
        enabled = canonical if path == model_path else optional
        if enabled:
            groups.setdefault(tuple(selections[target.selection]), {}).setdefault(
                path, target
            )
    stage_optional = optional and (
        model_export_directory(config).exists()
        or any(path != model_path for path in destinations)
    )
    publication = (
        export_set(config, replace=replace) if stage_optional else nullcontext(None)
    )
    selected = None
    with publication as directory:
        for targets in groups.values():
            selection = next(iter(targets.values())).selection
            artifact = _with_embedding_sites(
                artifact_for(selection), config.run.export.embedding_layer_names
            )
            graphs = []
            for path, target in targets.items():
                if path == model_path:
                    selected = artifact
                    continue
                assert directory is not None
                destination = directory / path.name
                if target.purpose == "pt":
                    save_model_artifact(artifact, destination)
                else:
                    graphs.append((target, destination))
            if graphs:
                with evaluation_rng(torch.device("cpu")):
                    _export_graphs(config, artifact, graphs)
    if selected is not None:
        save_model_artifact(selected, model_path)
    return destinations
