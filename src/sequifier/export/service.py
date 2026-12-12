"""Coordinated, non-mutating model export."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol

import torch

from sequifier.artifacts.model_export import model_execution_config, onnx_model_config
from sequifier.export.embedding import EmbeddingModelExporter
from sequifier.export.onnx import OnnxModelExporter
from sequifier.export.pytorch import PyTorchModelExporter
from sequifier.io.output_paths import model_export_directory
from sequifier.logging_paths import model_artifact_path
from sequifier.model.embedding import ONNX_EMBEDDING_LAYER_NAMES_KEY
from sequifier.model.execution import ModelExecution
from sequifier.model.execution_schema import MODEL_CONFIG_KEY
from sequifier.model.factory import build_transformer_network
from sequifier.runtime.random_state import RandomStateManager
from sequifier.special_tokens import ONNX_CATEGORICAL_TARGET_CODECS_KEY


@dataclass(frozen=True)
class ExportOptions:
    suffix: str
    epoch: int


@dataclass(frozen=True)
class ExportResult:
    paths: tuple[Path, ...] = ()
    network: Any | None = field(default=None, compare=False)


def export_paths(config, options):
    """Requested supervised exports, keyed by purpose, format and dataset."""
    paths = {}
    for purpose in ("prediction", "embedding"):
        formats = getattr(config.run.export, purpose)
        if formats is None:
            continue
        suffix = options.suffix + ("-embedding" if purpose == "embedding" else "")
        for extension in ("pt", "onnx"):
            if getattr(formats, extension) is None:
                continue
            datasets = list(config.dataset_training) if extension == "onnx" else [None]
            for dataset in datasets:
                name = model_artifact_path(
                    config.project_root,
                    config.model_name,
                    f"{suffix}-{options.epoch}",
                    extension,
                    study_name=config.study_name,
                    dataset_name=dataset,
                    dataset_count=len(datasets),
                ).name
                paths[purpose, extension, dataset] = (
                    model_export_directory(config) / name
                )
    return paths


@contextmanager
def export_set(config, rank=0, *, replace=False):
    """Replace all explicitly requested exports together, including ONNX external data."""
    from sequifier.io.atomic import publish_directory
    from sequifier.planning.ownership import output_directory

    if rank != 0:
        yield None
        return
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
    output_directory(destination.parent)
    with TemporaryDirectory(
        prefix=f".{destination.name}-", dir=destination.parent
    ) as work:
        stage = Path(work) / "exports"
        stage.mkdir()
        yield stage
        if any(stage.iterdir()) or destination.exists():
            publish_directory(stage, destination, replace=replace)
            if not any(destination.iterdir()):
                destination.rmdir()


class Exporter(Protocol):
    def export(
        self, network: Any, config: Any, destination: Path, options: ExportOptions
    ) -> Path: ...


class ExportService:
    def __init__(self, config: Any, rank: int) -> None:
        self.config = config
        self.rank = rank
        self.pytorch = PyTorchModelExporter()
        self.onnx = OnnxModelExporter()
        self.embedding = EmbeddingModelExporter()

    def export(self, network, state_dict, options, *, directory=None):
        manager = RandomStateManager(torch.device("cpu"))
        state = manager.capture_local()
        try:
            return self._export(network, state_dict, options, directory)
        finally:
            manager.restore(state)

    def _export(
        self,
        network: Any,
        state_dict: dict[str, Any],
        options: ExportOptions,
        directory: Path | None,
    ) -> ExportResult:
        if self.rank != 0:
            return ExportResult()
        del network
        execution = ModelExecution.from_config(self.config)
        export_network = build_transformer_network(
            execution, device=torch.device("cpu"), initialize=False
        )
        export_network.load_state_dict(state_dict)
        from sequifier.model.factory import validate_hash_contracts

        validate_hash_contracts(export_network, execution)
        export_network.eval()
        paths: list[Path] = []
        export = self.config.run.export
        destinations = {
            key: directory / path.name if directory is not None else path
            for key, path in export_paths(self.config, options).items()
        }
        if path := destinations.get(("prediction", "pt", None)):
            exported_path = self.pytorch.export(
                export_network, self.config, path, options
            )
            paths.append(exported_path)
        if path := destinations.get(("embedding", "pt", None)):
            embedding_options = ExportOptions(
                f"{options.suffix}-embedding", options.epoch
            )
            paths.append(
                self.pytorch.export(
                    export_network, self.config, path, embedding_options
                )
            )
        prediction_graph = export.prediction.onnx if export.prediction else None
        embedding_graph = export.embedding.onnx if export.embedding else None
        if prediction_graph or embedding_graph:
            contract = model_execution_config(execution)
            settings = execution.options
            datasets = self.config.dataset_training
            for dataset_name, dataset in datasets.items():
                name = dataset.model_interface
                interface = execution.interface(name)
                metadata = {
                    MODEL_CONFIG_KEY: onnx_model_config(contract, name),
                    ONNX_CATEGORICAL_TARGET_CODECS_KEY: json.dumps(
                        interface.target_decoder_ids
                    ),
                }
                if path := destinations.get(("prediction", "onnx", dataset_name)):
                    assert prediction_graph is not None
                    paths.append(
                        self.onnx.export(
                            export_network,
                            interface,
                            path,
                            interface_name=name,
                            batch_size=prediction_graph.batch_size,
                            context_length=settings.context_length,
                            training=prediction_graph.with_dropout,
                            metadata=metadata,
                        )
                    )
                if path := destinations.get(("embedding", "onnx", dataset_name)):
                    assert embedding_graph is not None
                    embedding = self.embedding.build(export_network, name, execution)
                    paths.append(
                        self.onnx.export(
                            embedding,
                            interface,
                            path,
                            interface_name=None,
                            batch_size=embedding_graph.batch_size,
                            context_length=settings.context_length,
                            training=embedding_graph.with_dropout,
                            metadata={
                                **metadata,
                                ONNX_EMBEDDING_LAYER_NAMES_KEY: json.dumps(
                                    execution.embedding_layer_names
                                ),
                            },
                        )
                    )
        return ExportResult(
            paths=tuple(
                model_export_directory(self.config) / path.name for path in paths
            ),
            network=export_network,
        )
