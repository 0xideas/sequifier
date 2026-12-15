"""Execution options consumed by every inference route."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import ConfigDict, Field, PrivateAttr, field_validator, model_validator

from sequifier.config.column_names import validate_column_names
from sequifier.config.command_ownership import InferenceRunSettings
from sequifier.config.naming import ConfigModel
from sequifier.helpers import normalize_path
from sequifier.io.output_paths import (
    inference_part_path,
    validate_inference_destination,
)

if TYPE_CHECKING:
    from sequifier.artifacts.model_artifact import ModelArtifact
    from sequifier.model.execution import ModelExecution
    from sequifier.model.execution_schema import ExecutionSchema


class InferenceExecutionConfig(ConfigModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    run: InferenceRunSettings = Field(default_factory=InferenceRunSettings)
    model_paths: list[str] = Field(min_length=1, max_length=1)
    shard_size: int | None = Field(default=None, gt=0)
    model_interface: str | None = None
    read_format: str = "parquet"
    write_format: str = "csv"
    output_path: str | None = None
    split: str | None = None
    input_layout: Literal["auto", "raw", "indexed"] = "auto"
    static_data_path: str | None = None
    mask_column: str | None = None
    _publication: dict | None = PrivateAttr(default=None)
    _sequence_dependencies: tuple[str, ...] | None = PrivateAttr(default=None)

    if TYPE_CHECKING:
        data_path: Any
        task: Any
        rollout: Any

    @field_validator("read_format")
    @classmethod
    def validate_read_format(cls, v: str) -> str:
        if v not in ["csv", "parquet", "pt", "sequence"]:
            raise ValueError(
                "Currently only 'csv', 'parquet', 'pt' and 'sequence' are supported for "
                "inference input"
            )
        return v

    @field_validator("mask_column")
    @classmethod
    def validate_mask_column(cls, value):
        if value is not None:
            validate_column_names([value], "mask_column")
        return value

    @field_validator("write_format")
    @classmethod
    def validate_write_format(cls, v: str) -> str:
        if v not in ["csv", "parquet"]:
            raise ValueError(
                "Currently only 'csv' and 'parquet' are supported for inference output"
            )
        return v

    @field_validator("model_paths")
    @classmethod
    def validate_paths(cls, value):
        if any(not path.strip() for path in value):
            raise ValueError("model_paths requires at least one nonempty artifact path")
        return value

    @field_validator("model_interface")
    @classmethod
    def validate_interface(cls, value):
        if value is not None and not value.isidentifier():
            raise ValueError("model_interface must be a valid identifier without '.'")
        return value

    @property
    def project_root(self):
        return self.run.project_root

    @property
    def device(self):
        return self.run.execution.device

    @property
    def seed(self):
        return self.run.reproducibility.seed

    @property
    def enforce_determinism(self):
        return self.run.reproducibility.enforce_determinism

    @property
    def inference_batch_size(self):
        return self.run.execution.batch_size

    @model_validator(mode="after")
    def validate_resources(self):
        if self.run.execution.parallel and self.rollout is not None:
            raise ValueError("parallel inference requires offline inputs")
        rollout = self.rollout
        if rollout is not None:
            manifest = rollout.output.manifest_path
            paths = [manifest, manifest + ".parts"]
            from sequifier.io.output_paths import validate_path_conflicts

            destinations = [normalize_path(p, self.project_root) for p in paths if p]
            validate_path_conflicts(destinations, (), label="rollout output")
            for destination in destinations:
                self.validate_output_destination(destination, label="rollout output")
        elif self.output_path is not None:
            destination = inference_part_path(
                Path(self.project_root) / self.output_path, 0
            )
            self.validate_output_destination(destination.parent, label="output_path")
        return self

    def validate_output_destination(
        self, destination: str | Path, *, label: str
    ) -> None:
        inputs = self.input_paths()
        validate_inference_destination(
            destination,
            inputs,
            label=label,
        )

    def input_paths(self) -> list[str]:
        from sequifier.io.prepare_inference import (
            is_sequence_input,
            prediction_static_fields,
        )

        inputs = list(self.model_paths)
        data = (
            Path(normalize_path(self.data_path, self.project_root))
            if self.data_path
            else None
        )
        if self.data_path:
            from sequifier.config.metadata import indexed_reference

            inputs.append(str(indexed_reference(self.data_path)[0]))
        metadata = getattr(self, "dataset_metadata", None)
        sequence = bool(
            data
            and self.input_layout == "raw"
            and is_sequence_input(data, self.read_format)
        )
        selected_static = bool(
            metadata and prediction_static_fields(self, metadata, recorded=sequence)
        )
        if self.static_data_path and selected_static:
            inputs.append(self.static_data_path)
        normalized = [normalize_path(path, self.project_root) for path in inputs]
        indexed = getattr(self, "_indexed_view", None)
        if indexed is not None:
            normalized.extend(str(path) for path in indexed.dependencies())
        if sequence:
            from sequifier.trajectory.manifest import sequence_files

            assert data is not None
            members = self._sequence_dependencies
            if members is None:
                members = tuple(
                    str(path)
                    for path in sequence_files(
                        data.absolute(),
                        include_static=selected_static and not self.static_data_path,
                    )
                )
                if metadata is not None:
                    self._sequence_dependencies = members
            normalized.extend(members)
        return normalized


def inference_image_store(config, metadata, indexed=None):
    """Bind authored media locations while preserving indexed storage semantics."""
    from sequifier.config.image_config import bind_image_paths
    from sequifier.io.images import ImageStore

    sources, prefix = metadata.image_sources, metadata.preconditioning_image
    if not sources and prefix is None:
        return None
    if indexed is not None and not (
        config.image_paths or config.preconditioning_image_paths
    ):
        return indexed.image_store(sources, prefix)
    sources, prefix = bind_image_paths(
        sources, prefix, config.image_paths, config.preconditioning_image_paths
    )
    if indexed is not None:
        return indexed.image_store(sources, prefix, project_root=config.project_root)
    return ImageStore(sources, prefix, config.project_root)


def resolve_inference_model(values, *, interface_name, task):
    """Apply task-specific interface selection before resolving portable execution."""
    from sequifier.artifacts.model_config import model_execution_from_model_config

    interfaces = values.get("interfaces")
    if (
        interface_name is None
        and task != "forecast"
        and isinstance(interfaces, dict)
        and len(interfaces) > 1
        and any(
            interface.get("policy") is not None for interface in interfaces.values()
        )
    ):
        raise ValueError(
            "Select model_interface for a multi-interface artifact with a policy binding"
        )
    return model_execution_from_model_config(values, interface_name=interface_name)


@dataclass(frozen=True)
class ResolvedInferenceModel:
    path: str
    execution: ModelExecution
    interface_name: str
    artifact: ModelArtifact | None = None
    onnx_schema: ExecutionSchema | None = None
    external_files: tuple[str, ...] = ()

    @classmethod
    def load(cls, path, *, interface_name, task):
        from sequifier.artifacts.model_artifact import read_execution_artifact

        artifact = schema = None
        external_files = ()
        if path.lower().endswith(".pt"):
            artifact = read_execution_artifact(path)
            values = artifact.model_config.values
        elif path.lower().endswith(".onnx"):
            import onnx

            from sequifier.export.onnx import (
                external_tensor_files,
                validate_graph_contract,
            )
            from sequifier.model.embedding import ONNX_EMBEDDING_LAYER_NAMES_KEY
            from sequifier.model.execution_schema import (
                EMBEDDING_OUTPUT_NAME,
                EXECUTION_SCHEMA_KEY,
                MODEL_CONFIG_KEY,
                POLICY_GRAPH_KEY,
                ExecutionSchema,
            )

            graph = onnx.load(path, load_external_data=False)
            external_files = external_tensor_files(path, graph)
            properties = {item.key: item.value for item in graph.metadata_props}
            schema = ExecutionSchema.from_dict(
                json.loads(properties.get(EXECUTION_SCHEMA_KEY, "null"))
            )
            validate_graph_contract(graph, schema)
            # A forecast target can itself be named "embedding". The exported
            # tensor name distinguishes it from the representation graph.
            if POLICY_GRAPH_KEY in properties:
                graph_task = "policy"
            elif ONNX_EMBEDDING_LAYER_NAMES_KEY in properties or any(
                output["name"] == EMBEDDING_OUTPUT_NAME for output in schema.outputs
            ):
                if (
                    len(schema.outputs) != 1
                    or schema.outputs[0]["name"] != EMBEDDING_OUTPUT_NAME
                    or schema.outputs[0].get("key") != "embedding"
                    or len(schema.outputs[0]["shape"]) != 3
                ):
                    raise ValueError("Invalid ONNX embedding output schema")
                graph_task = "embedding"
            else:
                graph_task = "forecast"
            if task is not None and task != graph_task:
                raise ValueError(
                    f"ONNX artifact provides {graph_task} but inference requests {task}"
                )
            task = graph_task
            if MODEL_CONFIG_KEY not in properties:
                raise ValueError(
                    f"{path}: ONNX graph is missing the Sequifier model configuration"
                )
            values = json.loads(properties[MODEL_CONFIG_KEY])
            for interface in values["interfaces"].values():
                interface["id_maps"] = {
                    column: dict(entries)
                    for column, entries in interface["id_maps"].items()
                }
            if task == "policy":
                from sequifier.contract_versions import (
                    ContractVersions,
                    require_contract_version,
                )

                policy = json.loads(properties[POLICY_GRAPH_KEY])
                require_contract_version(
                    "ONNX policy", policy["version"], ContractVersions.POLICY_ONNX
                )
                if interface_name is not None and policy["interface"] != interface_name:
                    raise ValueError("Requested interface differs from the ONNX policy")
                interface_name = policy["interface"]
        else:
            raise ValueError(f"Unsupported inference model format: {path}")
        execution, interface_name = resolve_inference_model(
            values, interface_name=interface_name, task=task
        )
        return cls(path, execution, interface_name, artifact, schema, external_files)
