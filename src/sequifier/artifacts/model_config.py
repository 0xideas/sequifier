"""Reconstruct an execution-only resolved model config from a lean PT bundle."""

from __future__ import annotations

import json

from sequifier.config.components import BackboneComponentConfig
from sequifier.config.metadata import RawInputMetadata, validate_tensor_payload_contract
from sequifier.config.model_interface import (
    ResolvedInterfaceStorage,
    ResolvedModelInterface,
)
from sequifier.diagnostics import InputError, brief
from sequifier.helpers import ModelWindowView, StoredWindowLayout
from sequifier.model.execution import ModelExecution, interface_architecture_contract
from sequifier.model.execution_options import ModelExecutionOptions
from sequifier.model.execution_schema import ExecutionSchema
from sequifier.objectives import target_offset_for_objective
from sequifier.planning.artifacts import setting_difference
from sequifier.typechecking import beartype


def validate_execution_attachment(
    source: dict, current_execution: ModelExecution, *, phase_handoff=False
) -> None:
    """Require existing prediction semantics when reusing complete model weights."""
    from pydantic_core import to_jsonable_python

    from sequifier.artifacts.model_export import model_execution_config
    from sequifier.model.horizontal import horizontal_layout

    source_config = restore_model_execution(source)
    source = model_execution_config(source_config)
    current = model_execution_config(current_execution)
    if source["backbone"]["architecture"] != current["backbone"]["architecture"]:
        diff = setting_difference(
            source["backbone"]["architecture"],
            current["backbone"]["architecture"],
            "backbone.architecture",
        )
        raise InputError(
            f"Model attachment cannot change backbone architecture: {diff}"
        )
    if (
        not phase_handoff
        and source["layer_type_dtypes"] != current["layer_type_dtypes"]
    ):
        raise ValueError("model attachment cannot silently change parameter precision")
    if source["context_length"] != current["context_length"]:
        raise InputError(
            f"Model attachment cannot change context length from {source['context_length']} to {current['context_length']}"
        )

    if source["forward_attention"] != current["forward_attention"]:
        raise ValueError("model attachment cannot change forward attention")
    for name, interface in source["interfaces"].items():
        if name not in current["interfaces"]:
            raise ValueError(f"initial model interface {name!r} was dropped")
        saved = interface_architecture_contract(interface)
        attached = interface_architecture_contract(current["interfaces"][name])
        for target, distribution in saved["prediction_distributions"].items():
            if to_jsonable_python(distribution) != to_jsonable_python(
                attached["prediction_distributions"].get(target)
            ):
                raise ValueError(
                    f"initial model prediction parameters differ at {name}.{target}"
                )
        for key in (
            "input_columns",
            "target_columns",
            "prediction_links",
            "column_data_types",
            "categorical_label_types",
            "ingestion",
            "decoder",
            "id_maps",
            "discretization_config",
            "n_classes",
            "target_decoder_ids",
            "selected_columns_statistics",
            "normalize_real_columns",
            "depth_layouts",
            "static_conditioning",
            "feature_layout",
        ):
            previous = to_jsonable_python(saved[key])
            requested = to_jsonable_python(attached[key])
            if previous != requested:
                diff = setting_difference(
                    previous, requested, f"interfaces.{name}.{key}"
                )
                raise InputError(f"Initial model execution differs at {diff}")
        # A policy binding can change the owner of a target even if the input
        # groups and all parameter shapes are unchanged.
        original = horizontal_layout(source_config.interface(name))
        if original is not None:
            layout = horizontal_layout(current_execution.interface(name))
            if layout is None or layout.target_groups != original.target_groups:
                raise ValueError(
                    f"model attachment cannot change horizontal target groups on {name!r}"
                )


def validate_interface_storage_versions(values: dict, depth_layouts=None) -> None:
    if missing := {"storage_layout", *RawInputMetadata.model_fields} - values.keys():
        raise InputError(
            f"Model interface is missing preprocessing fields: {brief(sorted(missing))}"
        )
    StoredWindowLayout(**values["storage_layout"])
    validate_tensor_payload_contract(
        values.get("tensor_payload_kind"),
        values.get("tensor_payload_version"),
        values.get("depth_layouts") if depth_layouts is None else depth_layouts,
        projected=True,
    )


def split_interface_storage(
    values: dict,
) -> tuple[dict, ResolvedInterfaceStorage]:
    """Extract the preprocessing storage contract from a validated interface."""
    model_values = dict(values)
    storage = {
        name: model_values.pop(name)
        for name in ResolvedInterfaceStorage.model_fields
        if name in model_values
    }
    return model_values, ResolvedInterfaceStorage.model_validate(storage)


def validate_interface_versions(interface: dict) -> None:
    validate_interface_storage_versions(interface)
    from sequifier.model.execution_schema import ExecutionSchema

    ExecutionSchema.from_dict(interface["execution_schema"])


@beartype
def model_execution_from_model_config(
    values: dict,
    *,
    interface_name: str | None = None,
) -> tuple[ModelExecution, str]:
    """Resolve a single interface for a prediction or data preparation request."""
    execution = restore_model_execution(values, interface_name=interface_name)
    if interface_name is None and len(execution.interfaces) > 1:
        raise ValueError(
            "Select model_interface (artifact.interface for inference) for a "
            f"multi-interface artifact: {brief(execution.interface_names)}"
        )
    return execution, execution.interface(interface_name).name


@beartype
def restore_model_execution(
    values: dict, *, interface_name: str | None = None
) -> ModelExecution:
    """Restore the whole bundle without implicitly choosing a prediction route."""

    interface_values = values.get("interfaces")
    if not isinstance(interface_values, dict) or not interface_values:
        raise ValueError("model_config.interfaces must be a non-empty mapping")
    if interface_name is not None and interface_name not in interface_values:
        raise ValueError(f"Unknown PT model interface {interface_name!r}")

    backbone = BackboneComponentConfig.model_validate(values["backbone"])
    context_length = int(values["context_length"])
    target_offset = int(values["target_offset"])
    objective = str(values["training_objective"])
    options = ModelExecutionOptions(
        training_objective=objective,
        forward_attention=values["forward_attention"],
        context_length=context_length,
        target_offset=target_offset,
        layer_type_dtypes=values["layer_type_dtypes"],
        max_concat_tensors=values["max_concat_tensors"],
    )
    resolved_interfaces = {}
    interface_storage = {}
    window_view = ModelWindowView(
        context_length=context_length,
        objective=objective,
        target_offset=target_offset_for_objective(objective, target_offset),
    )
    interface_order = list(interface_values)
    if interface_name is not None:
        interface_order.remove(interface_name)
        interface_order.insert(0, interface_name)
    for name in interface_order:
        interface = interface_values[name]
        validate_interface_versions(interface)
        interface, storage = split_interface_storage(interface)
        storage.validate_view(window_view)
        interface_storage[name] = storage
        fields = dict(interface)
        actual_schema = ExecutionSchema.from_dict(fields.pop("execution_schema"))
        resolved = ResolvedModelInterface.model_validate(
            {**fields, "name": name, "window_view": window_view}
        )
        expected_schema = ExecutionSchema.from_interface(
            resolved, context_length, decoder_dtype=options.decoder_dtype
        )
        if json.dumps(actual_schema.to_dict(), sort_keys=True) != json.dumps(
            expected_schema.to_dict(), sort_keys=True
        ):
            raise ValueError(f"Execution schema contradicts interface {name!r}")
        resolved_interfaces[name] = resolved
    config = ModelExecution(
        backbone,
        resolved_interfaces,
        options,
        interface_storage=interface_storage,
        embedding_layer_names=values["embedding_layer_names"],
    )
    return config.validate()


def _attachment_architecture(model):
    values = model.model_dump(
        exclude={
            "backbone": {"repository"},
            "interfaces": {"__all__": {"prediction_distributions"}},
        }
    )
    values["interfaces"] = {
        name: interface_architecture_contract(interface)
        for name, interface in values["interfaces"].items()
    }
    return values


def extend_prediction_distributions(execution, declared_model):
    """Allow explicit new scale parameters while preserving an initialized model."""
    from sequifier.config.train_config import OwnedModelSpec

    if isinstance(declared_model, OwnedModelSpec):
        declared_model = declared_model.architecture_model()

    declared = _attachment_architecture(declared_model)
    existing = _attachment_architecture(execution.model)
    for name, interface in declared["interfaces"].items():
        if name in existing["interfaces"]:
            tokens = interface["categorical_decoder_special_tokens"]
            for target, value in existing["interfaces"][name][
                "categorical_decoder_special_tokens"
            ].items():
                tokens.setdefault(target, value)
    if declared != existing:
        diff = setting_difference(existing, declared, "model")
        raise InputError(
            f"Declared model architecture differs from initialize_from model: {diff}"
        )
    for name, declared in declared_model.interfaces.items():
        interface = execution.interface(name)
        distributions = dict(interface.prediction_distributions)
        for target, field in declared.prediction_distributions.items():
            if target in distributions and distributions[target] != field:
                raise ValueError(
                    f"{name}.{target}: declared prediction parameters differ from initialize_from"
                )
            if (
                target not in interface.target_columns
                or interface.target_column_types.get(target) != "real"
            ):
                raise ValueError(
                    f"{name}.{target}: prediction_distributions requires a real model target"
                )
            distributions[target] = field
        interface.prediction_distributions = distributions
    return execution


def load_attached_model_weights(network, artifact):
    """Restore source weights, initializing only newly declared model scale parameters."""
    from sequifier.model.prediction_distribution import PredictionScales

    expected = network.state_dict()
    source = artifact.model_state_dict
    missing = expected.keys() - source.keys()
    allowed = set()
    for name, route in network.interfaces.items():
        scales = route.prediction_scales
        if not isinstance(scales, PredictionScales):
            continue
        original = artifact.model_config.values["interfaces"][name].get(
            "prediction_distributions", {}
        )
        allowed.update(
            f"interfaces.{name}.prediction_scales.log_scales.{target}"
            for target in scales.log_scales
            if target not in original
        )
    if missing - allowed:
        raise InputError(
            f"initial model is missing weights: {brief(sorted(missing - allowed))}"
        )
    network.load_state_dict(
        {**{key: expected[key] for key in missing}, **source}, strict=True
    )
