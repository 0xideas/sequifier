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
from sequifier.io.output_paths import (
    alternate_model_path,
    model_export_directory,
    run_manifest_path,
)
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
    settings = config.run.export
    if not any(
        item and item.onnx for item in (settings.prediction, settings.embedding)
    ):
        return

    prediction = {
        dataset.model_interface for dataset in config.dataset_training.values()
    }
    policy = {
        phase.model_interface
        for phase in config.training_plan
        if phase.algorithm != "supervised"
    }
    # The resolved plan stops at the first rollout consumer. Publication and
    # repair also need the remaining roles, after the temporary views are gone.
    if plan := config._rollout_plan:
        from sequifier.config.training_resolution import (
            dataset_interface_name,
            phase_interface,
        )

        for phase in plan.ordered_phases[len(config.training_plan) :]:
            if phase.algorithm == "supervised":
                prediction.update(
                    dataset_interface_name(
                        plan.datasets[ref.dataset], config.interfaces
                    )
                    for ref in phase.data_sources
                )
            else:
                policy.add(phase_interface(plan, phase, interfaces=config.interfaces))

    if settings.prediction and settings.prediction.onnx:
        if settings.prediction.onnx_task != "policy":
            yield from (("prediction", name) for name in sorted(prediction))
        if settings.prediction.onnx_task != "forecast":
            yield from (("policy", name) for name in sorted(policy))
    if settings.embedding and settings.embedding.onnx:
        yield from (("embedding", name) for name in sorted(prediction | policy))


def portable_paths(config, selections):
    """Alias roles from the same training update to a single portable model."""
    canonical = Path(config.outputs.model_path)
    owners = {tuple(selections["selected"]): canonical}
    paths = {"selected": canonical}
    for name in ("best", "last"):
        if name in selections:
            paths[name] = owners.setdefault(
                tuple(selections[name]), alternate_model_path(config, name)
            )
    return paths


def export_plan(config, selections):
    """Each available selection has a PT and the same configured set of graphs."""
    directory = model_export_directory(config)
    graphs = list(graph_interfaces(config))
    paths = {}
    for selection, model in portable_paths(config, selections).items():
        paths[ExportTarget(selection, "pt")] = model
        for purpose, interface in graphs:
            paths[ExportTarget(selection, purpose, interface)] = (
                directory / f"{model.stem}-{purpose}-{interface}.onnx"
            )
    return paths


def export_paths_by_selection(config, selections):
    paths = {}
    for target, path in export_plan(config, selections).items():
        paths.setdefault(target.selection, []).append(str(path))
    return paths


def _previous_exports(config):
    """Only retire models, graphs and external tensors from the same owner."""
    from sequifier.planning.artifacts import ProjectFiles
    from sequifier.planning.catalog import current_receipt

    project = ProjectFiles(config.project_root)
    report = current_receipt(project.root, run_manifest_path(config), "train")
    if (
        report
        and report["settings"].get("config_path")
        == (config._command_identity or {}).get("config_path")
        and project.path(report["model_path"]) == Path(config.outputs.model_path)
    ):
        owned = {project.path(name) for name in report["exports"]}
        for files in report["computation"]["external_files"].values():
            owned.update(project.path(name) for name in files)
        return owned
    return set()


def _validate_graph_directory(destination, owned):
    if destination.is_symlink():
        raise FileExistsError(f"Model export directory is a symlink: {destination}")
    if not destination.exists():
        return
    if not owned or not destination.is_dir():
        raise FileExistsError(f"Unowned model export directory: {destination}")
    # Graphs and their tensor files are published as a flat directory.
    for path in destination.iterdir():
        if path not in owned or path.is_symlink() or not path.is_file():
            raise FileExistsError(f"Unowned model export entry: {path}")


@contextmanager
def export_set(destination, owned):
    """Replace the graph directory once all configured members are ready."""
    from sequifier.io.atomic import publish_directory
    from sequifier.planning.ownership import output_directory

    _validate_graph_directory(destination, owned)
    output_directory(destination.parent)
    with TemporaryDirectory(
        prefix=f".{destination.name}-", dir=destination.parent
    ) as work:
        stage = Path(work) / "exports"
        stage.mkdir()
        yield stage
        # Tracing can take a while. Check again before retiring the old tree.
        _validate_graph_directory(destination, owned)
        if any(stage.iterdir()):
            publish_directory(stage, destination, replace=bool(owned))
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
    config,
    selections,
    artifact_for,
    *,
    canonical=True,
    portable=True,
    optional=True,
):
    """Publish each distinct state once, with the canonical PT written last."""
    destinations = {}
    for target, path in export_plan(config, selections).items():
        destinations.setdefault(path, target)
    model_path = Path(config.outputs.model_path)
    graph_directory = model_export_directory(config)
    alternatives = {alternate_model_path(config, name) for name in ("best", "last")}
    previous = set()
    if graph_directory.exists() or any(path.exists() for path in alternatives):
        previous = _previous_exports(config)
    if portable:
        for path in alternatives.intersection(destinations.keys() | previous):
            if path.is_symlink() or (path.exists() and path not in previous):
                raise FileExistsError(path)

    groups = {}
    for path, target in destinations.items():
        enabled = optional
        if target.purpose == "pt":
            enabled = canonical if path == model_path else portable
        if enabled:
            groups.setdefault(target.selection, []).append((path, target))
    owned_graphs = {path for path in previous if path.parent == graph_directory}
    stage_graphs = optional and (
        bool(owned_graphs) or any(path.suffix == ".onnx" for path in destinations)
    )
    publication = (
        export_set(graph_directory, owned_graphs) if stage_graphs else nullcontext(None)
    )
    models = {}
    with publication as directory:
        for selection, targets in groups.items():
            artifact = _with_embedding_sites(
                artifact_for(selection), config.run.export.embedding_layer_names
            )
            graphs = []
            for path, target in targets:
                if target.purpose == "pt":
                    models[path] = artifact
                else:
                    assert directory is not None
                    graphs.append((target, directory / path.name))
            if graphs:
                with evaluation_rng(torch.device("cpu")):
                    _export_graphs(config, artifact, graphs)
    selected = models.pop(model_path, None)
    for path, artifact in models.items():
        save_model_artifact(artifact, path)
    if selected is not None:
        save_model_artifact(selected, model_path)
    if portable:
        for path in alternatives.intersection(previous).difference(destinations):
            path.unlink(missing_ok=True)
    return tuple(destinations)
