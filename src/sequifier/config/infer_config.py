import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, Literal, Optional, TypeVar

from pydantic import ConfigDict, Field, PrivateAttr, field_validator, model_validator

from sequifier.config.column_names import NEXT_ACTION_OFFSET, PREDICTION_COORDINATES
from sequifier.config.composition import (
    load_composed_yaml_config,
    merge_config_fragments,
)
from sequifier.config.image_config import MediaPath
from sequifier.config.inference_common import (
    InferenceExecutionConfig,
    ResolvedInferenceModel,
    inference_image_store,
)
from sequifier.config.metadata import (
    DatasetMetadata,
    FeatureSelection,
    dataset_tensor_kind,
    dataset_tensor_version,
    indexed_reference,
    load_dataset_metadata,
)
from sequifier.config.model_interface import (
    GenerationInput,
    ResolvedInterfaceStorage,
    ResolvedModelInterface,
    validate_generation_inputs,
)
from sequifier.config.policy_infer_config import (
    PolicyInferenceConfig,
    ResolvedPolicyInferenceConfig,
)
from sequifier.config.rollout_config import RolloutConfig
from sequifier.diagnostics import InputError, brief, mapping_diff
from sequifier.helpers import (
    ModelWindowView,
    StoredWindowLayout,
    canonicalize_polars_dtype_name,
    derive_target_column_types,
    normalize_path,
    resolve_window_view,
    try_catch_excess_keys,
)
from sequifier.io.window_placement import PredictionAlignment
from sequifier.objectives import (
    ALLOWED_OBJECTIVE_NAMES,
    OBJECTIVE_NAME_MESSAGE,
    get_objective_class,
    target_offset_for_objective,
)
from sequifier.typechecking import beartype


def _is_temporal_dtype_name(dtype_name: str) -> bool:
    """Return whether a metadata dtype is a supported timestamp type."""
    return dtype_name.strip().startswith(("Date", "Datetime"))


def _canonicalize_inference_dtype_name(dtype_name: str) -> str:
    """Preserve timestamp metadata while canonicalizing model-compatible dtypes."""
    if _is_temporal_dtype_name(dtype_name):
        return dtype_name.strip()
    return canonicalize_polars_dtype_name(dtype_name)


def _reject_temporal_model_columns(
    columns: list[str], column_data_types: dict[str, str]
) -> None:
    temporal = [
        name
        for name in dict.fromkeys(columns)
        if name in column_data_types
        and _is_temporal_dtype_name(column_data_types[name])
    ]
    if temporal:
        raise ValueError(
            f"Timestamp columns cannot be used as inference inputs or targets: {temporal}"
        )


@beartype
def _comparable_value(field: str, value: Any) -> Any:
    if field == "column_data_types" and isinstance(value, dict):
        return {
            column: _canonicalize_inference_dtype_name(dtype)
            for column, dtype in value.items()
        }
    return value


def bind_indexed_input_resources(
    metadata: DatasetMetadata, stored: DatasetMetadata, *, static_inputs: list[str]
) -> DatasetMetadata:
    """Use the selected feature layout and the input dataset's local resources."""
    kind = dataset_tensor_kind(metadata.depth_layouts)
    return metadata.model_copy(
        update={
            "tensor_payload_kind": kind,
            "tensor_payload_version": dataset_tensor_version(kind),
            "raw_mask_column": stored.raw_mask_column,
            "mask_exempt_columns": stored.mask_exempt_columns,
            **stored.select_media(
                metadata.image_sources, metadata.preconditioning_image is not None
            ),
            "static_features_path": stored.static_features_path
            if static_inputs
            or (stored.indexed_inline_media and metadata.preconditioning_image)
            else None,
        }
    )


@beartype
def _merge_loaded_execution_values(
    values: dict[str, Any], loaded: dict[str, Any], source: str
) -> None:
    """Fill omitted model fields and reject authored compatibility mismatches."""

    for field, loaded_value in loaded.items():
        configured_value = values.get(field)
        if configured_value is not None:
            loaded_field = _comparable_value(field, loaded_value)
            configured_field = _comparable_value(field, configured_value)
            if configured_field != loaded_field:
                from sequifier.planning.artifacts import setting_difference

                if isinstance(loaded_field, dict) and isinstance(
                    configured_field, dict
                ):
                    diff = mapping_diff(loaded_field, configured_field)
                    raise InputError(
                        f"Inference config field {field!r} does not match {source}: {diff}"
                    )
                diff = setting_difference(loaded_field, configured_field, field)
                raise InputError(
                    f"Inference config does not match {source}. {diff or field}"
                )
        values[field] = loaded_value


def _execution_values(
    settings: Any, interface: Any, *, policy: bool = False
) -> dict[str, Any]:
    return {
        "model_interface": interface.name,
        "input_columns": list(interface.input_columns),
        **({} if policy else {"generation_inputs": dict(interface.generation_inputs)}),
        "static_columns": (
            list(interface.static_conditioning.columns)
            if interface.static_conditioning
            else []
        ),
        "target_columns": list(interface.target_columns),
        "column_data_types": dict(interface.column_data_types),
        "target_column_types": dict(interface.target_column_types),
        "training_objective": settings.training_objective,
        "context_length": settings.context_length,
        "target_offset": NEXT_ACTION_OFFSET if policy else settings.target_offset,
        "prediction_length": interface.decoder.prediction_length,
        "decoder_support_length": interface.decoder.support_length,
    }


InferenceMetadataLayout = Literal["raw", "indexed", "stored"]


def _metadata_layout(request, view) -> InferenceMetadataLayout:
    if view is not None:
        return "raw" if view.view["view"] == "predict" else "indexed"
    if request.input_layout == "raw":
        return "raw"
    if request.task == "policy" or request.rollout is not None:
        raise ValueError(
            "Policy inference and environment rollouts require an indexed split "
            "or fresh input with input.layout: raw"
        )
    return "stored"


@dataclass(frozen=True)
class InferenceMetadataSource:
    interface: ResolvedModelInterface
    storage: ResolvedInterfaceStorage
    label: str

    @classmethod
    def from_model(cls, model: ResolvedInferenceModel):
        name = model.interface_name
        return cls(
            model.execution.interface(name),
            model.execution.interface_storage[name],
            model.path,
        )

    def validate(
        self,
        metadata: DatasetMetadata,
        layout: InferenceMetadataLayout,
        *,
        prediction=False,
    ):
        selection = self.interface.feature_selection
        if prediction:
            from sequifier.config.policy_inputs import observation_columns

            # A prediction table may omit labels and inputs derived by the policy.
            required = (
                observation_columns(selection.inputs, self.interface.policy)
                if self.interface.policy is not None
                else selection.inputs
            )
            conditioning = self.interface.static_conditioning
            if (
                missing := set(
                    required + (conditioning.columns if conditioning else [])
                )
                - metadata.column_data_types.keys()
            ):
                raise InputError(
                    f"Metadata lacks selected columns: {brief(sorted(missing))}"
                )
            stored = metadata.column_data_types
            selection = FeatureSelection(
                [name for name in selection.inputs if name in stored],
                [name for name in selection.targets if name in stored],
                [name for name in selection.static if name in stored],
                selection.images,
                selection.use_prefix,
            )
        columns = selection.columns
        expected = self.interface.select_features(
            columns,
            selection.images,
            selection.use_prefix,
            model_inputs=selection.inputs + selection.targets,
        ).signature()
        actual = selection.resolve(metadata).signature()
        expected.update(self.storage.raw_input_contract(columns))
        actual.update(metadata.raw_input_contract(columns))
        if prediction and layout == "raw":
            # A prediction view may add a mask just as direct raw input can.
            expected["raw_mask_column"] = self.storage.resolve_mask_column(
                metadata.raw_mask_column
            )
        for field, value in expected.items():
            if value != actual[field]:
                raise ValueError(
                    f"Inference metadata field {field!r} does not match {self.label}."
                )
        if layout == "stored":
            stored = self.storage.storage_layout
            if metadata.max_target_offset != stored.max_target_offset:
                raise ValueError(
                    f"Inference metadata storage_layout does not match {self.label}."
                )


def _model_input(config, source: InferenceMetadataSource):
    """Select the input using the model's frozen metadata and validate an indexed view."""
    from sequifier.io.prepare_inference import resolve_inference_view

    if config.data_path is None:
        if config.input_layout == "raw":
            raise ValueError("Raw inference requires input.path")
        config.data_path = _metadata_input_path(source.storage, config.split)
    view = resolve_inference_view(config)
    layout = _metadata_layout(config, view)
    metadata = source.interface.preprocessing_metadata(
        source.storage, raw=layout != "stored"
    )
    if view is not None:
        source.validate(view.metadata(), layout, prediction=True)
    return metadata, view, layout


def _validate_window_features(
    data_path: str,
    stored: DatasetMetadata,
    selected_metadata: DatasetMetadata,
    selection: FeatureSelection,
) -> None:
    """Check selected feature meanings for both merged and sharded windows."""
    required_semantics = {
        "id_maps",
        "selected_columns_statistics",
        "normalize_real_columns",
    }
    missing_semantics = sorted(required_semantics - stored.model_fields_set)
    if missing_semantics:
        raise ValueError(
            f"Inference data {data_path!r} has metadata.json missing "
            f"semantic fields {missing_semantics}; reprocess this data to verify "
            "its category and normalization meanings."
        )

    # Validate labels when supplied. A target that also feeds the model is
    # still required, as are all static conditioning features.
    required = set(selection.inputs) | set(selection.static)
    columns = [
        name
        for name in selection.columns
        if name in required or name in stored.column_data_types
    ]
    fields = columns, selection.images, selection.use_prefix
    expected = selected_metadata.feature_contract(*fields, raw_inputs=True)
    actual = stored.feature_contract(*fields, raw_inputs=True)
    mismatches = [key for key, value in expected.items() if actual[key] != value]
    if selection.static and (
        not set(selection.static) <= set(stored.static_columns)
        or stored.static_features_path is None
    ):
        mismatches.append("static_features")
    if stored.tensor_payload_kind != selected_metadata.tensor_payload_kind:
        mismatches.append("tensor_payload_kind")
    if stored.max_target_offset != selected_metadata.max_target_offset:
        mismatches.append("storage_layout")
    if mismatches:
        raise ValueError(
            f"Inference data {data_path!r} has metadata fields that do not "
            f"match the selected metadata: {mismatches}."
        )


@beartype
def _assert_folder_metadata_matches(
    data_path: str,
    selected_metadata: DatasetMetadata,
    selection: FeatureSelection,
    *,
    placement: DatasetMetadata,
) -> DatasetMetadata | None:
    """Validate a preprocessed folder's contract against selected metadata."""
    if not os.path.isdir(data_path):
        return None

    metadata_path = os.path.join(data_path, "metadata.json")
    if not os.path.isfile(metadata_path):
        raise ValueError(
            f"Inference data folder {data_path!r} has no metadata.json; "
            "the stored-window contract cannot be validated."
        )
    folder_metadata = load_dataset_metadata(metadata_path)
    _validate_window_features(data_path, folder_metadata, selected_metadata, selection)
    mismatches = []
    expected_layout = placement.storage_layout
    if folder_metadata.split_index is not None:
        expected_layout = placement.layout_for_split(folder_metadata.split_index)
    if folder_metadata.window_length < expected_layout.window_length:
        mismatches.append("storage_layout")
    if (
        folder_metadata.prediction_aligned_splits != placement.prediction_aligned_splits
        or folder_metadata.prediction_length != placement.prediction_length
        or folder_metadata.target_offset != placement.target_offset
        or folder_metadata.prediction_alignment_steps
        != placement.prediction_alignment_steps
        or (
            folder_metadata.split_index is not None
            and placement.split_index is not None
            and folder_metadata.split_index != placement.split_index
        )
    ):
        mismatches.append("prediction_alignment")
    if mismatches:
        raise ValueError(
            f"Inference data folder {data_path!r} has metadata fields that do not "
            f"match the selected metadata: {mismatches}."
        )
    return folder_metadata


def _merged_window_metadata(
    data_path: str,
    config: "InferenceConfig",
    placement: DatasetMetadata,
    metadata: DatasetMetadata,
    selection: FeatureSelection,
) -> tuple[DatasetMetadata, str | None]:
    """Use the metadata that owns this split, including its local resources."""
    path = Path(data_path).parent / "metadata.json"
    if path.is_file():
        stored = load_dataset_metadata(str(path))
        if stored.split_index_for_path(data_path, config.project_root) is not None:
            _validate_window_features(data_path, stored, metadata, selection)
            return stored, str(path)

    needs_static = bool(selection.static) and not config.static_features_path
    needs_indexes = any(
        source.time_index_path or source.video_index_paths
        for name, source in placement.image_sources.items()
        if name in selection.images
    )
    if (needs_static or needs_indexes) and placement.split_index_for_path(
        data_path, config.project_root
    ) is None:
        raise ValueError(
            f"Inference file {data_path!r} needs metadata.json listing this split "
            "to resolve its static features or media indexes"
        )
    return placement, None


def _resolve_policy_inference(
    request: PolicyInferenceConfig,
) -> ResolvedPolicyInferenceConfig:
    (model_path,) = request.model_paths
    parallel = request.run.execution.parallel
    devices = parallel.devices if parallel else [request.device]
    if model_path.lower().endswith(".onnx") and any(
        device.split(":")[0] not in {"cpu", "cuda"} for device in devices
    ):
        raise ValueError("ONNX policy inference requires CPU or CUDA")
    model = ResolvedInferenceModel.load(
        normalize_path(model_path, request.project_root),
        interface_name=request.model_interface,
        task=request.task,
    )
    execution, selected = model.execution, model.interface_name
    interface = execution.interface(selected)
    policy = interface.policy
    if policy is None:
        raise ValueError("Selected interface has no policy binding")
    if (
        request.rollout is not None
        and request.rollout.environment.units != policy.units
    ):
        raise InputError(
            f"Rollout environment units differ from policy artifact: {mapping_diff(policy.units, request.rollout.environment.units)}"
        )
    reserved = set(PREDICTION_COORDINATES)
    if reserved & set(policy.actions) or (
        request.output_probabilities and "action_log_probability" in policy.actions
    ):
        raise ValueError(
            "policy action names overlap prediction identity/probability columns"
        )
    if request.output_probabilities and any(
        len({str(value) for value in field.values}) != len(field.values)
        for field in policy.actions.values()
        if field.type == "categorical"
    ):
        raise ValueError("action labels must have unique probability column names")
    metadata, indexed, _ = _model_input(
        request, InferenceMetadataSource.from_model(model)
    )
    authored = request.model_dump(exclude_unset=True)
    _merge_loaded_execution_values(
        authored,
        _execution_values(execution.options, interface, policy=True),
        f"policy artifact {model_path!r}",
    )
    config = ResolvedPolicyInferenceConfig.model_validate(authored)
    config._metadata = metadata
    config._model = model
    config._indexed_view = indexed
    return config


@beartype
def load_inferer_config(
    config_path: str,
    args_config: dict,
    *,
    workspace_stack=None,
    preview=False,
    replace=False,
    lineage=None,
) -> "ResolvedInferenceConfig | ResolvedPolicyInferenceConfig | None":
    """Compose inference YAML, load model defaults, and resolve metadata."""

    config_files = []
    config_values = load_composed_yaml_config(config_path, input_paths=config_files)

    from sequifier.config.command_ownership import apply_run_overrides

    config_values, cli_values = apply_run_overrides(config_values, args_config)
    from sequifier.config.inference_request import (
        REQUESTS,
        inference_overrides,
        normalize_request_inputs,
    )

    overrides = inference_overrides(
        cli_values, rollout=config_values.get("rollout") is not None
    )
    composed = merge_config_fragments((config_values, overrides))
    normalize_request_inputs(composed)
    from sequifier.config.command_ownership import bind_request_seed

    public_request = REQUESTS.validate_python(
        bind_request_seed(composed, 0) if workspace_stack is not None else composed
    )
    publication = dict(
        request=public_request,
        config_path=config_path,
        config_files=config_files,
        authored=composed,
    )
    workspace = None
    if workspace_stack is not None:
        from sequifier.io.inference_workspace import inference_workspace

        workspace = workspace_stack.enter_context(
            inference_workspace(
                **publication,
                preview=preview,
                replace=replace,
                lineage=lineage,
            )
        )
        if workspace is None:
            return None
        public_request.run.reproducibility.seed = workspace.record["seed"]
    config = _resolve_inference_request(public_request, config_path)
    if workspace is None:
        config._publication = publication
    if preview and workspace is not None:
        assert workspace.decision is not None
        from sequifier.planning.inference import show_inference_preview

        show_inference_preview(config, workspace.decision)
        return None
    return config


def _policy_training_route(values):
    """Select the same physical prepared part that the training dataset view owns."""
    from sequifier.config.train_config import load_train_config_with_source
    from sequifier.config.training_resolution import TrainingSources

    root = Path(values.get("run", {}).get("project_root", "."))
    path = (root / values["training_config_path"]).absolute()
    values["training_config_path"] = str(path)
    loaded = load_train_config_with_source(str(path), {}, False)
    config = loaded.config
    name = values.pop("dataset", None)
    if name is None and len(config.datasets) == 1:
        name = next(iter(config.datasets))
    if name not in config.datasets:
        raise ValueError(
            "Select an input.training_route.dataset from the training config"
        )
    sources = TrainingSources(
        config, Path(config.run.project_root).absolute(), loaded.metadata
    )
    dataset = config.datasets[name]
    interface = dataset.model_interface
    if interface is None and len(loaded.resolved.interfaces) == 1:
        interface = next(iter(loaded.resolved.interfaces))
    if interface:
        _merge_loaded_execution_values(
            values,
            _execution_values(
                loaded.resolved.execution.options,
                loaded.resolved.interface(interface),
                policy=True,
            ),
            f"training dataset {name!r}",
        )
    view = values.pop("part", None)
    if view is None and len(dataset.views) == 1:
        view = next(iter(dataset.views))
    if view is None and values.get("data_path"):
        view = next(iter(dataset.views))
    if view not in dataset.views:
        raise InputError(
            f"Select an input.training_route.view from {brief(dataset.views)}"
        )
    refs = sources.members[f"{name}.{view}"]
    if len(refs) != 1 and not values.get("data_path"):
        raise ValueError("A multi-part inference view requires an explicit input.path")
    ref = f"{name}.{refs[0]}"
    part = sources.parts[ref]
    if not values.get("data_path"):
        if part.indexed is None and part.spec.type != "prepared":
            raise ValueError(
                "A policy training route requires an indexed split or an explicit raw input"
            )
        path = sources.split_path(ref)
        if path is None:
            raise ValueError(f"{ref}: training view has no prepared data path")
        values["data_path"] = str(Path(path).absolute())


def _resolve_inference_request(public_request, config_path):
    authored_values = public_request.resolver_values()
    if authored_values.get("task") == "policy":
        if authored_values.get("training_config_path"):
            _policy_training_route(authored_values)
        return _resolve_policy_inference(
            PolicyInferenceConfig.model_validate(authored_values)
        )

    if route_path := authored_values.get("training_config_path"):
        root = authored_values.get("run", {}).get("project_root", ".")
        authored_values["training_config_path"] = str(
            (Path(root) / route_path).absolute()
        )
    request = InferenceConfig.model_validate(authored_values)
    authored_values["run"] = request.run.model_dump(mode="python", exclude_unset=True)

    project_root = request.project_root
    selected_metadata = None

    dataset_name = request.dataset
    training_config_path = request.training_config_path
    training_source = None
    if training_config_path is not None:
        from sequifier.config.train_config import load_train_config

        training = load_train_config(training_config_path, {}, False)
        datasets = training.dataset_training
        if dataset_name is not None:
            if dataset_name not in datasets:
                raise ValueError(f"Unknown inference dataset {dataset_name!r}")
            interface = training.dataset_interface(dataset_name)
            storage = training.dataset_storage(dataset_name)
            source = f"training config dataset {dataset_name!r}"
        elif authored_values.get("model_interface") is not None:
            interface_name = authored_values["model_interface"]
            if interface_name not in training.interfaces:
                raise ValueError(f"Unknown model interface {interface_name!r}")
            interface = training.interface(interface_name)
            storage = training.execution.interface_storage[interface_name]
            source = f"training config interface {interface_name!r}"
        elif len(datasets) == 1:
            dataset_name = next(iter(datasets))
            interface = training.dataset_interface(dataset_name)
            storage = training.dataset_storage(dataset_name)
            source = f"training config dataset {dataset_name!r}"
        else:
            raise ValueError(
                "A dataset or model_interface selection is required for the "
                "training config"
            )
        training_source = InferenceMetadataSource(interface, storage, source)
        _merge_loaded_execution_values(
            authored_values,
            _execution_values(training.execution.options, interface),
            source,
        )

        if dataset_name is not None:
            dataset = datasets[dataset_name]
            part_name = authored_values.get("part")
            if part_name is None and len(dataset.views) == 1:
                part_name = next(iter(dataset.views))
            if part_name is None:
                if request.data_path is None:
                    raise InputError(
                        f"Select an input.training_route.view from {brief(dataset.views)}"
                    )
                # Use the route to check the selected interface against the model.
                part = next(iter(dataset.parts.values()))
            else:
                if part_name not in dataset.views:
                    raise ValueError(f"Unknown input view {dataset_name}.{part_name}")
                members = dataset.views[part_name]
                if len(members) != 1 and request.data_path is None:
                    raise ValueError(
                        "A multi-part inference view requires an explicit input.path"
                    )
                part = dataset.parts[members[0]]
                if request.data_path is None:
                    authored_values["data_path"] = part.view_path
                    authored_values.setdefault("read_format", part.read_format)
            selected_metadata = part.metadata

    autoregressive_decoder_targets: set[str] = set()
    (model_path,) = request.model_paths
    model = ResolvedInferenceModel.load(
        normalize_path(model_path, project_root),
        interface_name=authored_values.get("model_interface"),
        task=request.task,
    )
    execution, interface_name = model.execution, model.interface_name
    interface = execution.interface(interface_name)
    autoregressive_decoder_targets.update(
        target
        for branch in interface.decoder_branches.values()
        if branch.type == "autoregressive_transformer"
        for target in branch.target_columns
    )
    label = f"Model artifact {model_path!r}"
    _merge_loaded_execution_values(
        authored_values, _execution_values(execution.options, interface), label
    )

    config = try_catch_excess_keys(config_path, InferenceConfig, authored_values)
    sampled_autoregressive = autoregressive_decoder_targets.intersection(
        config.sample_from_distribution_columns or ()
    )
    if sampled_autoregressive:
        raise InputError(
            "External per-column sampling is unsupported for autoregressive "
            "transformer decoder targets because later distributions depend on "
            "the internally generated prefix; requested "
            f"{brief(sorted(sampled_autoregressive))}."
        )
    source = InferenceMetadataSource.from_model(model)
    metadata, indexed_view, layout = _model_input(config, source)
    if training_source is not None:
        training_source.validate(metadata, layout)
    if selected_metadata is not None:
        source.validate(selected_metadata, layout)
    return _resolve_inference_config(
        config,
        metadata,
        model=model,
        route_metadata=selected_metadata,
        indexed_view=indexed_view,
    )


def _metadata_input_path(storage: ResolvedInterfaceStorage, split: str | None) -> str:
    names = storage.split_names
    if not names:
        raise ValueError("Select input.path because the model records no named splits")
    if split is None:
        if len(names) != 1:
            raise InputError(
                f"Select input.path or a named input.split from {brief(names)}"
            )
        return storage.split_paths[0]
    if split not in names:
        raise InputError(
            f"Unknown model split {split!r}. Available splits: {brief(names)}"
        )
    return storage.split_paths[names.index(split)]


@beartype
def _resolve_inference_config(
    config: Any,
    metadata: DatasetMetadata,
    *,
    model: ResolvedInferenceModel,
    route_metadata: DatasetMetadata | None = None,
    indexed_view: Any = None,
) -> "ResolvedInferenceConfig":
    """Return an inference config with all metadata-derived values populated."""

    if config.context_length is None or config.training_objective is None:
        raise ValueError("Inference requires context_length and training_objective")

    fresh = config.input_layout == "raw" or (
        indexed_view is not None and indexed_view.view["view"] == "predict"
    )
    available_column_data_types = config.column_data_types or metadata.column_data_types
    input_columns = (
        [
            column
            for column, dtype in available_column_data_types.items()
            if not _is_temporal_dtype_name(dtype)
            and column not in metadata.static_columns
        ]
        if config.input_columns is None
        else config.input_columns
    )
    static_columns = config.static_columns
    selection = FeatureSelection(
        input_columns,
        config.target_columns,
        static_columns,
        set(metadata.image_sources),
        metadata.preconditioning_image is not None,
    )
    _reject_temporal_model_columns(selection.columns, available_column_data_types)
    features = selection.resolve(
        metadata.model_copy(update={"column_data_types": available_column_data_types})
    )
    column_data_types = features.column_data_types
    categorical_columns, real_columns = features.split_columns(input_columns)
    if (
        not categorical_columns
        and not real_columns
        and not metadata.image_sources
        and metadata.preconditioning_image is None
    ):
        raise ValueError("No columns found in resolved inference config")

    if features.depth_layouts:
        if (
            config.read_format != "pt"
            and indexed_view is None
            and config.input_layout != "raw"
        ):
            raise ValueError("Preprocessed depth inputs require read_format: pt")
    target_column_types = config.target_column_types or derive_target_column_types(
        config.target_columns, column_data_types
    )
    window_view = ModelWindowView(
        context_length=config.context_length,
        objective=config.training_objective,
        target_offset=target_offset_for_objective(
            config.training_objective, config.target_offset
        ),
    )
    data_path = config.data_path
    normalized_data_path = normalize_path(data_path, config.project_root)
    folder_metadata = None
    merged_metadata_path = None
    if indexed_view is not None:
        placement_metadata = indexed_view.metadata()
    elif fresh:
        normalized_data_path = os.path.abspath(normalized_data_path)
        placement_metadata = metadata
    else:
        placement_metadata = route_metadata or metadata
        folder_metadata = _assert_folder_metadata_matches(
            normalized_data_path, metadata, selection, placement=placement_metadata
        )
        if folder_metadata is None:
            placement_metadata, merged_metadata_path = _merged_window_metadata(
                normalized_data_path, config, placement_metadata, metadata, selection
            )
    if (
        not fresh
        and "prediction_alignment_steps" in config.model_fields_set
        and config.prediction_alignment_steps
        != placement_metadata.prediction_alignment_steps
    ):
        raise ValueError(
            "Inference config prediction_alignment_steps does not match dataset "
            "metadata: configured "
            f"{config.prediction_alignment_steps}, "
            f"metadata {placement_metadata.prediction_alignment_steps}."
        )
    storage_layout = placement_metadata.storage_layout
    media_metadata = bind_indexed_input_resources(
        metadata, folder_metadata or placement_metadata, static_inputs=static_columns
    )
    split_index = placement_metadata.split_index_for_path(
        data_path, config.project_root
    )
    if split_index is None:
        split_index = placement_metadata.split_index
    if split_index is None and folder_metadata is not None:
        split_index = folder_metadata.split_index
    if split_index is not None and not fresh and indexed_view is None:
        storage_layout = placement_metadata.layout_for_split(split_index)
    if (
        folder_metadata is not None
        and folder_metadata.window_length > storage_layout.window_length
    ):
        storage_layout = folder_metadata.storage_layout
    if fresh:
        storage_layout = StoredWindowLayout(
            window_view.context_length + window_view.target_offset,
            window_view.target_offset,
        )
    elif indexed_view is not None:
        split_index = int(indexed_view.view["view"])
        storage_layout = indexed_view.layout(window_view)
    resolve_window_view(storage_layout, window_view)
    if (
        not fresh
        and placement_metadata.prediction_aligned_splits
        and not placement_metadata.split_paths
    ):
        folder_index = None
        if os.path.isdir(normalized_data_path):
            match = re.search(r"-split(\d+)$", os.path.basename(normalized_data_path))
            if match is not None:
                folder_index = int(match.group(1))
        if (
            split_index is not None
            and folder_index is not None
            and split_index != folder_index
        ):
            raise ValueError("Metadata split_index does not match data folder")
        split_index = split_index if split_index is not None else folder_index
        if split_index is None:
            raise ValueError(
                "Prediction aligned inference requires split_paths or a split_index "
                "in metadata (or a standard -splitN data folder)"
            )
    alignment = (
        None
        if fresh
        else PredictionAlignment.for_split(placement_metadata, split_index)
    )
    if alignment:
        alignment.validate_width(
            storage_layout.window_length, window_view, normalized_data_path
        )
        if config.generation_steps is not None:
            raise ValueError(
                "Prediction aligned inference does not support autoregressive output"
            )
        prediction_length = config.prediction_length
        if prediction_length is None:
            prediction_length = get_objective_class(
                config.training_objective
            ).default_prediction_length(window_view.context_length)
        alignment.validate_decoder(window_view, prediction_length, normalized_data_path)
        if config.window_stride is not None:
            raise ValueError(
                "Prediction aligned inference requires window_stride: null"
            )
    values = config.model_dump(mode="python")
    values["run"] = config.run.model_dump(mode="python", exclude_unset=True)
    values.update(
        {
            "prediction_alignment_steps": placement_metadata.prediction_alignment_steps,
            "data_path": normalized_data_path,
            "input_columns": input_columns,
            "static_columns": static_columns,
            "static_features_path": (
                config.static_features_path or media_metadata.static_features_path
            ),
            "column_data_types": column_data_types,
            "categorical_columns": categorical_columns,
            "real_columns": real_columns,
            "target_column_types": target_column_types,
            "storage_layout": storage_layout,
            "window_view": window_view,
            "dataset_metadata": media_metadata,
            "aligned_data_path": alignment is not None,
        }
    )
    resolved = ResolvedInferenceConfig.model_validate(values)
    # Resolve placement before parallel workers release the indexed view.
    if fresh:
        resolved._subsequence_spacing = (
            None if resolved.fresh_right_edge else resolved.fresh_stride
        )
    elif (
        resolved.generation_steps is not None
        and indexed_view is None
        and folder_metadata is None
        and resolved.read_format in ("csv", "parquet")
    ):
        # A single tabular file supplies only the first subsequence of each sequence.
        resolved._subsequence_spacing = None
    resolved._model = model
    resolved._indexed_view = indexed_view
    resolved._merged_metadata_path = merged_metadata_path
    return resolved


_DataPathT = TypeVar("_DataPathT")
_InputColumnsT = TypeVar("_InputColumnsT")
_ColumnTypesT = TypeVar("_ColumnTypesT")
_ObjectiveT = TypeVar("_ObjectiveT", bound=str | None)
_ContextLengthT = TypeVar("_ContextLengthT", bound=int | None)


class _InferenceConfigBase(
    InferenceExecutionConfig,
    Generic[_DataPathT, _InputColumnsT, _ColumnTypesT, _ObjectiveT, _ContextLengthT],
):
    """Shared fields and validation for authored and resolved inference config."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    task: Literal["forecast", "embedding"]
    training_objective: _ObjectiveT
    data_path: _DataPathT
    fresh_prediction_positions: Literal["right_edge", "observed"] | None = None
    training_config_path: Optional[str] = None
    dataset: Optional[str] = None
    part: Optional[str] = None

    generation_inputs: dict[str, GenerationInput] = Field(default_factory=dict)
    input_columns: _InputColumnsT
    static_columns: list[str] = Field(default_factory=list)
    static_features_path: Optional[str] = None
    image_paths: MediaPath = None
    preconditioning_image_paths: MediaPath = None
    target_columns: list[str]
    column_data_types: _ColumnTypesT
    target_column_types: _ColumnTypesT

    output_probabilities: bool = Field(default=False)
    decode_categories: bool = Field(default=True)
    context_length: _ContextLengthT = Field(gt=0)
    target_offset: int = Field(default=1, ge=0)
    window_stride: Optional[int] = Field(default=None, gt=0)
    prediction_length: Optional[int] = None
    decoder_support_length: int = Field(default=1, gt=0)
    prediction_alignment_steps: int = Field(default=1, gt=0)

    sample_from_distribution_columns: Optional[list[str]] = Field(default=None)
    infer_with_dropout: bool = Field(default=False)
    rollout: RolloutConfig | None = None
    generation_steps: int | None = Field(default=None, gt=0)
    _merged_metadata_path: str | None = PrivateAttr(default=None)

    def input_paths(self) -> list[str]:
        inputs = super().input_paths()
        if self._merged_metadata_path:
            inputs.append(self._merged_metadata_path)
        if self.static_features_path:
            inputs.append(normalize_path(self.static_features_path, self.project_root))
        if self.training_config_path:
            inputs.append(self.training_config_path)
        return inputs

    @model_validator(mode="after")
    @beartype
    def validate_route_selection(self):
        for usage, value in (
            ("dataset", self.dataset),
            ("part", self.part),
        ):
            if value is not None and ("." in value or not value.isidentifier()):
                raise ValueError(f"{usage} must be a valid identifier without '.'")
        return self

    @field_validator("training_objective")
    @classmethod
    @beartype
    def validate_authored_training_objective(cls, value: str | None) -> str | None:
        if value is not None and value not in ALLOWED_OBJECTIVE_NAMES:
            raise ValueError(
                f"Only {OBJECTIVE_NAME_MESSAGE} are allowed, found {value}"
            )
        return value

    @model_validator(mode="after")
    @beartype
    def validate_authored_paths(self):
        if self.context_length is None or self.training_objective is None:
            return self
        ModelWindowView(
            context_length=self.context_length,
            objective=self.training_objective,
            target_offset=target_offset_for_objective(
                self.training_objective, self.target_offset
            ),
        )
        return self


class InferenceConfig(
    _InferenceConfigBase[
        Optional[str],
        Optional[list[str]],
        Optional[dict[str, str]],
        str | None,
        int | None,
    ]
):
    """User-authored configuration for one inference run."""

    @model_validator(mode="after")
    def validate_embedding_options(self):
        generative_fields = {
            "sample_from_distribution_columns",
            "decode_categories",
            "output_probabilities",
            "generation_steps",
            "rollout",
        }
        if self.task == "embedding" and (
            invalid := self.model_fields_set & generative_fields
        ):
            raise InputError(
                f"embedding inference does not support {brief(sorted(invalid))}"
            )
        return self

    training_objective: str | None = None
    context_length: int | None = Field(default=None, gt=0)
    input_columns: list[str] | None = None
    target_columns: list[str] = Field(default_factory=list)
    data_path: Optional[str] = None
    column_data_types: Optional[dict[str, str]] = None
    target_column_types: Optional[dict[str, str]] = None


class ResolvedInferenceConfig(
    _InferenceConfigBase[str, list[str], dict[str, str], str, int]
):
    """Internal inference config after dataset metadata has been resolved."""

    categorical_columns: list[str]
    real_columns: list[str]
    storage_layout: StoredWindowLayout
    aligned_data_path: bool = False
    window_view: ModelWindowView
    dataset_metadata: DatasetMetadata = Field(exclude=True)
    _image_store: Any = PrivateAttr(default=None)
    _static_table: Any = PrivateAttr(default=None)
    _model: ResolvedInferenceModel = PrivateAttr()
    _indexed_view: Any = PrivateAttr(default=None)
    # Even at the default preprocessing stride, width + 1 items give starts 0, 1.
    _subsequence_spacing: int | None = PrivateAttr(default=1)

    @property
    def forward_forecast(self) -> bool:
        return (
            self.task == "forecast"
            and get_objective_class(self.training_objective).forward_looking
        )

    @property
    def fresh_right_edge(self) -> bool:
        if self.fresh_prediction_positions is None:
            return self.forward_forecast
        return self.fresh_prediction_positions == "right_edge"

    @property
    def fresh_stride(self) -> int:
        return self.window_stride or self.context_length

    @model_validator(mode="after")
    def validate_forecast_columns(self):
        invalid = {
            name
            for name in self.sample_from_distribution_columns or ()
            if name not in self.target_columns
            or self.target_column_types.get(name) != "categorical"
        }
        if invalid:
            raise InputError(
                "sample_from_distribution_columns must name categorical targets. "
                f"Invalid columns: {brief(sorted(invalid))}"
            )
        layouts = self.dataset_metadata.depth_layouts
        if self.task != "forecast" or not layouts:
            return self
        targets = set(self.target_columns)
        scalars = targets.difference(layouts.column_to_layout)
        for name, layout in layouts.items():
            deep = targets.intersection(layout.columns)
            if not deep or not scalars:
                continue
            if conflicts := scalars.intersection(layout.output_names(deep)):
                raise InputError(
                    f"Depth layout {name!r} conflicts with scalar targets "
                    f"on output columns {brief(sorted(conflicts))}"
                )
        return self

    @model_validator(mode="after")
    def validate_generation_contract(self):
        if self.generation_steps is None:
            return self
        if self.target_offset != 1:
            raise ValueError("Autoregressive generation requires target_offset=1")
        if not self.forward_forecast:
            raise ValueError(
                "Autoregressive generation requires a forward-looking forecast"
            )
        if self.generation_steps > 1:
            validate_generation_inputs(
                [*self.input_columns, *self.dataset_metadata.image_sources],
                self.target_columns,
                self.generation_inputs,
            )
            deep = {
                col
                for col, mode in self.generation_inputs.items()
                if mode != "prediction"
                and self.dataset_metadata.depth_layouts.is_deep_column(col)
            }
            if deep:
                raise InputError(
                    f"Custom generation behaviors require scalar columns or image views: {brief(sorted(deep))}"
                )
        return self

    @model_validator(mode="after")
    def validate_numeric_rollout(self):
        if self.rollout is None:
            return self
        if self.generation_steps is not None:
            raise ValueError(
                "rollout uses max_steps, not autoregressive/generation_steps"
            )
        if self.device != "cpu" or self.task != "forecast":
            raise ValueError("numeric rollout requires a CPU generative model")
        if (
            self.training_objective not in {"causal", "final_value"}
            or self.window_view.target_offset != 1
            or self.prediction_length not in (None, 1)
        ):
            raise ValueError(
                "forecast rollout requires a one-step causal/final_value forecast with target_offset=1"
            )
        if self.output_probabilities or self.sample_from_distribution_columns:
            raise ValueError(
                "numeric rollout does not support categorical probabilities or sampling"
            )
        paths = self.model_paths
        if len(paths) != 1:
            raise ValueError("rollout requires exactly one entry in model_paths")
        fields = self.input_columns + self.static_columns + self.target_columns
        if not self.input_columns or any(
            "float" not in self.column_data_types[column].lower() for column in fields
        ):
            raise ValueError(
                "numeric rollout supports real scalar inputs, static inputs, and targets only"
            )
        if set(self.input_columns) & set(self.static_columns):
            raise ValueError("rollout static and changing inputs must be disjoint")
        if any(kind != "real" for kind in self.target_column_types.values()):
            raise ValueError("numeric rollout requires real forecast targets")
        metadata = self.dataset_metadata
        if (
            metadata.image_sources
            or metadata.preconditioning_image is not None
            or metadata.depth_layouts.relevant_layouts(fields)
        ):
            raise ValueError("numeric rollout does not support image or depth inputs")
        self.rollout.validate_bindings(self.input_columns, self.target_columns)
        return self

    def image_store(self):
        if self._image_store is None:
            self._image_store = inference_image_store(
                self, self.dataset_metadata, self._indexed_view
            )
        return self._image_store

    @model_validator(mode="before")
    @classmethod
    @beartype
    def derive_optional_config_values(cls, values):
        if not isinstance(values, dict):
            return values
        values = dict(values)
        window_view = values.get("window_view")
        if "context_length" not in values and isinstance(window_view, dict):
            values["context_length"] = window_view.get("context_length")
        elif "context_length" not in values and isinstance(
            window_view, ModelWindowView
        ):
            values["context_length"] = window_view.context_length
        if "target_offset" not in values and isinstance(window_view, dict):
            values["target_offset"] = window_view.get("target_offset", 1)
        elif "target_offset" not in values and isinstance(window_view, ModelWindowView):
            values["target_offset"] = window_view.target_offset
        if (
            values.get("target_column_types") is None
            and values.get("column_data_types") is not None
        ):
            values["target_column_types"] = derive_target_column_types(
                values.get("target_columns", []),
                values["column_data_types"],
            )
        return values

    @model_validator(mode="after")
    @beartype
    def validate_required_paths(self):
        if self.data_path is None:
            raise ValueError(
                "data_path must be provided or resolved from preprocessing metadata"
            )
        return self

    @model_validator(mode="after")
    @beartype
    def normalize_prediction_length(self):
        if self.window_view.objective != self.training_objective:
            raise ValueError(
                "window_view objective must match training_objective "
                f"({self.window_view.objective} != {self.training_objective})."
            )
        objective_class = get_objective_class(self.training_objective)
        if self.prediction_length is None:
            self.prediction_length = objective_class.default_prediction_length(
                self.window_view.context_length
            )
        if self.generation_steps is not None and self.prediction_length != 1:
            raise ValueError("Autoregressive generation requires prediction_length=1")
        if objective_class.forward_looking:
            decoded_length = (
                self.window_view.context_length - self.decoder_support_length + 1
            )
            if not 1 <= self.prediction_length <= decoded_length:
                raise ValueError(
                    "Forward inference prediction_length must be between 1 and "
                    f"context_length - decoder_support_length + 1 ({decoded_length})"
                )
        objective_class.validate_prediction_length(
            self.prediction_length,
            self.window_view.context_length,
            usage="inference",
        )
        if objective_class.forward_looking:
            resolve_window_view(self.storage_layout, self.window_view)
        return self

    @field_validator("training_objective")
    @classmethod
    @beartype
    def validate_training_objective(cls, v):
        if v not in ALLOWED_OBJECTIVE_NAMES:
            raise ValueError(f"Only {OBJECTIVE_NAME_MESSAGE} are allowed, found {v}")
        return v

    @field_validator("output_probabilities")
    @classmethod
    @beartype
    def validate_output_probabilities(cls, v: bool, info: Any) -> bool:
        if v and info.data.get("task") == "embedding":
            raise ValueError(
                "For embedding models, 'output_probabilities' must be set to false"
            )
        return v

    @model_validator(mode="after")
    @beartype
    def validate_training_config_path(self):
        model_paths = self.model_paths
        if not any(path.lower().endswith(".pt") for path in model_paths):
            return self

        if self.training_config_path is not None and not os.path.exists(
            self.training_config_path
        ):
            raise ValueError(f"{self.training_config_path} does not exist")
        return self

    @field_validator("data_path")
    @classmethod
    @beartype
    def validate_data_path(cls, v: Optional[str], info: Any) -> Optional[str]:
        if v is None:
            return v
        v2 = normalize_path(v, info.data["run"].project_root)
        if not indexed_reference(v2)[0].exists():
            raise ValueError(f"{v2} does not exist")
        return v

    @field_validator("target_column_types")
    @classmethod
    @beartype
    def validate_target_column_types(
        cls, v: Optional[dict], info: Any
    ) -> Optional[dict]:
        if v is None:
            return v
        if not all(vv in ["categorical", "real"] for vv in v.values()):
            raise ValueError(
                "Target column types must be either 'categorical' or 'real'"
            )
        if list(v.keys()) != info.data.get("target_columns", []):
            raise ValueError(
                "target_columns and target_column_types must contain the same keys in the same order"
            )
        return v

    @field_validator("column_data_types")
    @classmethod
    @beartype
    def validate_column_types(cls, v: Optional[dict], info: Any) -> Optional[dict]:
        if v is None:
            return v
        normalized = {
            column: _canonicalize_inference_dtype_name(dtype)
            for column, dtype in v.items()
        }
        input_columns = info.data.get("input_columns") or []
        missing_input_columns = [
            column for column in input_columns if column not in normalized
        ]
        if missing_input_columns:
            raise InputError(
                "column_data_types must include every input column. "
                f"Missing: {brief(sorted(missing_input_columns))}"
            )
        return normalized

    @model_validator(mode="after")
    @beartype
    def reject_temporal_model_columns(self):
        if self.column_data_types is None:
            return self
        selected_columns = [
            *self.input_columns,
            *self.target_columns,
            *self.static_columns,
        ]
        if missing := set(self.target_columns) - self.column_data_types.keys():
            raise InputError(
                f"column_data_types must include every target: {brief(sorted(missing))}"
            )
        _reject_temporal_model_columns(selected_columns, self.column_data_types)
        return self
