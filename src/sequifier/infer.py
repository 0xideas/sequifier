import json
import os
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional

import numpy as np
import onnxruntime
import polars as pl
import torch
from beartype.typing import Iterator
from loguru import logger

from sequifier.config.column_names import OBSERVATION_MASK
from sequifier.config.depth_layout import depth_mask_metadata_key
from sequifier.config.infer_config import ResolvedInferenceConfig, load_inferer_config
from sequifier.config.inference_common import (
    InferenceExecutionConfig,
    ResolvedInferenceModel,
)
from sequifier.diagnostics import InputError, brief, field_diff
from sequifier.helpers import (
    PANDAS_TO_TORCH_TYPES,
    configure_determinism,
    configured_window_stride,
    construct_index_maps,
    normalize_path,
    resolve_unified_polars_numeric_dtype,
    resolve_window_sampling_plan,
    subset_to_input_columns,
    validate_stored_window_width,
)
from sequifier.io.inference_workspace import (
    bind_inference_inputs,
    inference_table_writer,
    prepared_table_shards,
    probability_table,
    publish_inference,
)
from sequifier.io.output_paths import inference_part_path
from sequifier.io.preprocessing import denormalize_values
from sequifier.io.pt_payload import StoredTensorBatch
from sequifier.io.static_features import table_for_config
from sequifier.model.execution_schema import ExecutionSchema
from sequifier.model.generation import (
    GROUP_CHOICES,
    GROUP_DRAWS,
    HISTORY_MEMORY,
    feedback_value,
    held_seed_values,
)
from sequifier.model.horizontal import horizontal_layout
from sequifier.objectives import get_objective_class
from sequifier.special_tokens import ONNX_CATEGORICAL_TARGET_CODECS_KEY, bert_mask_index
from sequifier.train import (
    infer_observed_memory,
    infer_with_embedding_model,
    infer_with_generative_model,
    load_inference_model,
)
from sequifier.typechecking import beartype

ONNX_NUMPY_DTYPES = {
    "tensor(float16)": np.float16,
    "tensor(float)": np.float32,
    "tensor(double)": np.float64,
    "tensor(int8)": np.int8,
    "tensor(int16)": np.int16,
    "tensor(int32)": np.int32,
    "tensor(int64)": np.int64,
    "tensor(uint8)": np.uint8,
    "tensor(uint16)": np.uint16,
    "tensor(uint32)": np.uint32,
    "tensor(uint64)": np.uint64,
    "tensor(bool)": np.bool_,
}


@beartype
def load_onnx_target_decoder_ids(
    session: onnxruntime.InferenceSession,
    target_columns: list[str],
    target_column_types: dict[str, str],
    schema: ExecutionSchema,
    forecast: bool,
) -> dict[str, list[int]]:
    """Load and validate categorical decoder-index mappings from ONNX metadata."""
    raw_codecs = session.get_modelmeta().custom_metadata_map.get(
        ONNX_CATEGORICAL_TARGET_CODECS_KEY
    )
    if raw_codecs is None:
        raise ValueError(
            "ONNX model is missing required metadata "
            f"{ONNX_CATEGORICAL_TARGET_CODECS_KEY!r}."
        )

    try:
        loaded_codecs = json.loads(raw_codecs)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(
            "ONNX categorical target codec metadata must be valid JSON."
        ) from exc

    if not isinstance(loaded_codecs, dict):
        raise ValueError("ONNX categorical target codec metadata must be an object.")

    categorical_targets = {
        column
        for column in target_columns
        if target_column_types[column] == "categorical"
    }
    if set(loaded_codecs) != categorical_targets:
        raise InputError(
            f"ONNX categorical target codecs do not match configured targets: {field_diff(categorical_targets, loaded_codecs)}"
        )

    target_decoder_ids: dict[str, list[int]] = {}
    for column, decoder_ids in loaded_codecs.items():
        if not isinstance(decoder_ids, list) or not decoder_ids:
            raise ValueError(
                f"ONNX categorical target codec for {column!r} must be a non-empty list."
            )
        if not all(
            isinstance(decoder_id, int) and not isinstance(decoder_id, bool)
            for decoder_id in decoder_ids
        ):
            raise ValueError(
                f"ONNX categorical target codec for {column!r} must contain integers."
            )
        if any(decoder_id < 0 for decoder_id in decoder_ids):
            raise ValueError(
                f"ONNX categorical target codec for {column!r} contains a negative ID."
            )
        if len(decoder_ids) != len(set(decoder_ids)):
            raise ValueError(
                f"ONNX categorical target codec for {column!r} contains duplicate IDs."
            )
        target_decoder_ids[column] = decoder_ids

    if forecast:
        output_names = {item["key"]: item["name"] for item in schema.outputs}
        outputs_by_name = {output.name: output for output in session.get_outputs()}
        for column, decoder_ids in target_decoder_ids.items():
            output = outputs_by_name.get(output_names.get(column))
            if output is None:
                raise ValueError(
                    f"ONNX model has no output for categorical target {column!r}."
                )
            output_width = output.shape[-1]
            if isinstance(output_width, int) and output_width != len(decoder_ids):
                raise ValueError(
                    f"ONNX output for {column!r} has width {output_width}, but its "
                    f"categorical target codec contains {len(decoder_ids)} IDs."
                )

    return target_decoder_ids


@beartype
def infer(
    args: Any, args_config: dict[str, Any], *, preview: bool = False, lineage=None
) -> None:
    """Load inference config and dispatch the worker."""
    if not preview:
        logger.info("--- Starting Inference ---")
    config_path = (
        args.config_path if args.config_path is not None else "configs/infer.yaml"
    )

    with ExitStack() as stack:
        config = load_inferer_config(
            config_path,
            args_config,
            workspace_stack=stack,
            preview=preview,
            replace=getattr(args, "replace", False),
            lineage=lineage,
        )
        if config is not None:
            bind_inference_inputs(config)
            _execute_inference(config)


def _execute_inference(config):
    from sequifier.config.policy_infer_config import ResolvedPolicyInferenceConfig

    if isinstance(config, ResolvedPolicyInferenceConfig):
        from sequifier.rl.inference import infer_policy

        infer_policy(config)
        return

    infer_worker(config)


def seed_inference(seed, strict):
    """Initialize the process before constructing any inference sessions."""
    configure_determinism(seed, strict)
    # ORT takes a signed int32. Preserve all 32 bits of the authored seed.
    ort_seed = seed if seed < 2**31 else seed - 2**32
    onnxruntime.set_seed(ort_seed)


@beartype
def load_pt_dataset(data_path: str) -> Iterator[Any]:
    """Yield the declared PT shards in split order."""
    from sequifier.config.depth_layout import DepthLayoutRegistryModel
    from sequifier.config.metadata import validate_persisted_metadata_versions
    from sequifier.io.pt_payload import load_pt_payload

    metadata, shards = prepared_table_shards(data_path, "pt")
    validate_persisted_metadata_versions(metadata)
    layouts = DepthLayoutRegistryModel.model_validate(metadata["depth_layouts"])
    for path, expected in shards.items():
        payload = load_pt_payload(
            path, layouts=layouts, n_classes=metadata["n_classes"]
        )
        _check_shard_samples(path, expected, payload.sequence_ids.numel())
        yield payload


@beartype
def load_parquet_folder_dataset(data_path: str) -> Iterator[Any]:
    """Yield the declared Parquet shards in split order."""
    from sequifier.io.sample_order import SAMPLE_KEY_COLUMNS

    _, shards = prepared_table_shards(data_path, "parquet")
    for path, expected in shards.items():
        frame = pl.read_parquet(path, glob=False)
        _check_shard_samples(path, expected, frame.n_unique(subset=SAMPLE_KEY_COLUMNS))
        yield frame


def _check_shard_samples(path, expected, actual):
    # One stored window may produce zero or many predictions after masking.
    if actual != expected:
        raise ValueError(f"{path}: expected {expected} stored windows, found {actual}")


@beartype
def _torch_column_types(config: ResolvedInferenceConfig) -> dict[str, torch.dtype]:
    return {
        col: PANDAS_TO_TORCH_TYPES[config.column_data_types[col]]
        for col in config.column_data_types
    }


@beartype
def _sequence_position_columns(
    config: ResolvedInferenceConfig, data: pl.DataFrame
) -> list[str]:
    return [
        str(i)
        for i in range(config.storage_layout.window_length - 1, -1, -1)
        if str(i) in data.columns
    ]


@beartype
def _configured_types_for_loaded_rows(
    config: ResolvedInferenceConfig, data: pl.DataFrame
) -> dict[str, str]:
    if "inputCol" not in data.columns:
        return {
            column: config.column_data_types[column]
            for column in config.input_columns
            if column in config.column_data_types
        }

    loaded_columns = [
        column
        for column in data.get_column("inputCol").unique().to_list()
        if column in config.column_data_types
    ]
    return {column: config.column_data_types[column] for column in loaded_columns}


@beartype
def apply_inference_column_types(
    data: pl.DataFrame, config: ResolvedInferenceConfig
) -> pl.DataFrame:
    """Cast loaded long-format sequence values to the configured unified dtype."""
    sequence_columns = _sequence_position_columns(config, data)
    if not sequence_columns:
        return data

    configured_types = _configured_types_for_loaded_rows(config, data)
    if not configured_types:
        return data

    unified_dtype = resolve_unified_polars_numeric_dtype(configured_types)
    casts = [
        pl.col(column).cast(unified_dtype)
        for column in sequence_columns
        if data.schema[column] != unified_dtype
    ]
    if not casts:
        return data
    return data.with_columns(casts)


@beartype
def apply_inference_tensor_types(
    sequences_dict: dict[str, torch.Tensor],
    column_data_types: dict[str, torch.dtype],
) -> dict[str, torch.Tensor]:
    """Cast loaded PT feature tensors to the configured per-column dtype."""
    return {
        column: tensor.to(dtype=column_data_types[column])
        if column in column_data_types and tensor.dtype != column_data_types[column]
        else tensor
        for column, tensor in sequences_dict.items()
    }


@dataclass(frozen=True)
class WindowedInferenceBatch:
    """Model-facing windows plus physical identities and adjusted starts."""

    inputs: dict[str, torch.Tensor]
    metadata: dict[str, torch.Tensor]
    sequence_ids: torch.Tensor
    subsequence_ids: torch.Tensor
    model_start_positions: torch.Tensor
    window_start_offsets: torch.Tensor
    split_start_positions: torch.Tensor
    split_end_positions: torch.Tensor
    # Minimum distance between stored starts, or None for disjoint outputs.
    subsequence_spacing: int | None = 1
    stride: int | None = None

    def output_coordinates(self, positions, valid, length):
        """Include only identifiers needed by the configured window placement."""
        rows = np.flatnonzero(valid) // length
        coordinates = {"sequenceId": self.sequence_ids.numpy()[rows]}
        if self.subsequence_spacing is not None and (
            length > self.subsequence_spacing or self.stride is not None
        ):
            coordinates["subsequenceId"] = self.subsequence_ids.numpy()[rows]
        if self.stride is not None and self.stride < length:
            coordinates["windowStartOffset"] = self.window_start_offsets.numpy()[rows]
        coordinates["itemPosition"] = positions[valid]
        return coordinates


@beartype
def _windowed_inference_batch_from_storage(
    config: ResolvedInferenceConfig,
    payload: StoredTensorBatch,
) -> WindowedInferenceBatch:
    from sequifier.io.window_sampling import (
        gather_window_inputs,
        target_valid_from_offsets,
    )

    payload = payload.with_resolved_mask(config.dataset_metadata)
    left_pad_lengths = payload.left_pad_lengths
    plan = resolve_window_sampling_plan(
        config.storage_layout,
        config.window_view,
        configured_window_stride(config),
    )
    if config.aligned_data_path:
        steps = config.prediction_alignment_steps
        spacing = config.prediction_length
        if spacing is None:
            raise ValueError("Aligned inference requires prediction_length")
        first_start = plan.max_input_start - (steps - 1) * spacing
        if first_start < 0:
            raise ValueError("Stored window is too narrow for aligned model views")
        stored_rows = torch.arange(
            len(left_pad_lengths), dtype=torch.int64
        ).repeat_interleave(steps)
        input_starts = (
            first_start + torch.arange(steps, dtype=torch.int64) * spacing
        ).repeat(len(left_pad_lengths))
    else:
        sample_index = plan.build_index(
            left_pad_lengths,
            target_valid_from_offsets(
                left_pad_lengths,
                payload.start_item_positions,
                payload.split_start_item_positions,
            ),
        )
        logical_indices = torch.arange(len(sample_index), dtype=torch.int64)
        stored_rows, input_starts = sample_index.resolve(logical_indices)
    inputs, metadata = gather_window_inputs(
        payload,
        config.input_columns,
        plan,
        stored_rows,
        input_starts,
        config.image_store(),
        config.dataset_metadata.mask_exempt_columns,
    )
    if config.window_view.objective == "policy":
        # As in PolicyObjective, a prediction needs a real decision origin.
        metadata["target_valid_mask"] &= metadata["attention_valid_mask"]
    static = config._static_table or table_for_config(config)
    if static is not None:
        inputs.update(static.lookup(payload.sequence_ids[stored_rows]))
    return WindowedInferenceBatch(
        inputs=inputs,
        metadata=metadata,
        sequence_ids=payload.sequence_ids[stored_rows],
        subsequence_ids=payload.subsequence_ids[stored_rows],
        model_start_positions=payload.start_item_positions[stored_rows] + input_starts,
        window_start_offsets=input_starts,
        split_start_positions=payload.split_start_item_positions[stored_rows],
        split_end_positions=payload.split_end_item_positions[stored_rows],
        subsequence_spacing=(
            None if config.aligned_data_path else config._subsequence_spacing
        ),
        stride=plan.stride
        if plan.stride is not None and plan.stride <= plan.max_input_start
        else None,
    )


@beartype
def _windowed_inference_batch_from_dataframe(
    config: ResolvedInferenceConfig,
    data: pl.DataFrame,
    column_data_types: dict[str, torch.dtype],
) -> WindowedInferenceBatch:
    if config.input_columns:
        subset = subset_to_input_columns(
            data, [*config.input_columns, OBSERVATION_MASK]
        )
        if not isinstance(subset, pl.DataFrame):
            raise TypeError("Expected eager preprocessed inference data")
        data = subset
    data = apply_inference_column_types(data, config)

    from sequifier.io.pt_payload import tabular_tensor_batch

    payload = tabular_tensor_batch(
        data,
        column_data_types,
        config.input_columns,
        config.storage_layout.window_length,
        sort_rows=False,
    )
    return _windowed_inference_batch_from_storage(config, payload)


@beartype
def _windowed_inference_batch_from_pt(
    config: ResolvedInferenceConfig,
    data: StoredTensorBatch,
    column_data_types: dict[str, torch.dtype],
) -> WindowedInferenceBatch:
    from sequifier.io.pt_payload import validate_tensor_inputs

    sequences = dict(data.sequences)
    layouts = config.dataset_metadata.depth_layouts
    selected = layouts.relevant_layouts(config.input_columns)
    masks = {name: data.depth_valid_masks[name] for name in selected.root}
    if config.input_columns or selected.root:
        validate_tensor_inputs(
            {c: sequences[c] for c in config.input_columns},
            masks,
            selected,
            n_classes=config.dataset_metadata.n_classes,
        )
    # Sanitize legal masked values before an input dtype override narrows them.
    for column, tensor in sequences.items():
        name = layouts.column_to_layout.get(column)
        if name is not None and name in masks:
            sequences[column] = torch.where(
                masks[name], tensor, torch.zeros_like(tensor)
            )
    sequences = apply_inference_tensor_types(sequences, column_data_types)
    for tensor in sequences.values():
        validate_stored_window_width(
            tensor,
            config.storage_layout.window_length,
        )
    return _windowed_inference_batch_from_storage(
        config, replace(data, sequences=sequences, depth_valid_masks=masks)
    )


@beartype
def _windowed_inference_batch(
    config: ResolvedInferenceConfig,
    data: Any,
    column_data_types: dict[str, torch.dtype],
) -> WindowedInferenceBatch:
    if isinstance(data, pl.DataFrame):
        return _windowed_inference_batch_from_dataframe(
            config,
            data,
            column_data_types,
        )
    if isinstance(data, StoredTensorBatch):
        return _windowed_inference_batch_from_pt(
            config,
            data,
            column_data_types,
        )
    raise TypeError(f"Unsupported preprocessed inference chunk: {type(data).__name__}")


def _indexed_inference_batches(config):
    view = config._indexed_view
    metadata = view.metadata()
    metadata = metadata.model_copy(
        update={
            "depth_layouts": metadata.depth_layouts.relevant_layouts(
                config.input_columns
            )
        }
    )
    entries = None
    if view.view["view"] == "predict":
        entries = view.prediction_entries(
            config.context_length,
            config.window_view.target_offset,
            config.fresh_stride,
            config.fresh_right_edge,
            config.forward_forecast,
        )
    return view.tensor_batches(
        metadata,
        config.input_columns,
        config.storage_layout.window_length,
        entries,
    )


@beartype
@publish_inference
def infer_worker(config: ResolvedInferenceConfig):
    """Load data, instantiate models, and run the configured inference mode."""
    indexed = getattr(config, "_indexed_view", None) is not None
    if getattr(config, "input_layout", "auto") == "raw" and not indexed:
        from sequifier.config.infer_config import bind_indexed_input_resources
        from sequifier.io.prepare_inference import fresh_view_from_raw

        with fresh_view_from_raw(config, required_columns=config.input_columns) as view:
            metadata = bind_indexed_input_resources(
                config.dataset_metadata,
                view.metadata(),
                static_inputs=config.static_columns,
            )
            config = config.model_copy(
                update={
                    "dataset_metadata": metadata,
                    "static_features_path": metadata.static_features_path,
                }
            )
            config._indexed_view = view
            return infer_worker(config)
    if indexed and config._indexed_view.buffered_static is not None:
        config._static_table = table_for_config(
            config, config._indexed_view.buffered_static
        )
    seed_inference(config.seed, config.enforce_determinism)
    logger.info(f"Reading data from '{config.data_path}'...")
    is_folder_input = not indexed and os.path.isdir(
        normalize_path(config.data_path, config.project_root)
    )
    dataset = None
    if not is_folder_input and not indexed:
        # Standalone Single-File Path Execution
        if config.read_format == "parquet":
            dataset = [pl.read_parquet(config.data_path)]
        elif config.read_format == "csv":
            dataset = [pl.read_csv(config.data_path)]

    if not is_folder_input and not indexed and config.read_format == "pt":
        from sequifier.io.pt_payload import load_pt_payload

        dataset = [
            load_pt_payload(
                config.data_path,
                layouts=config.dataset_metadata.depth_layouts,
                n_classes=config.dataset_metadata.n_classes,
            )
        ]

    if indexed:
        dataset = _indexed_inference_batches(config)
    elif is_folder_input:
        if config.read_format == "pt":
            dataset = load_pt_dataset(config.data_path)
        elif config.read_format == "parquet":
            dataset = load_parquet_folder_dataset(config.data_path)
    if dataset is None:
        raise ValueError(f"Unsupported input type or read format: {config.read_format}")
    model = config._model
    model_id = Path(model.path).stem
    logger.info(f"Inferring for {model_id}")
    if config.run.execution.parallel:
        from sequifier.io.parallel_inference import parallel_results

        batches = parallel_results(config, dataset)
    else:
        inferer = Inferer(config, model)
        column_types = _torch_column_types(config)
        if config.rollout is not None:
            return infer_numeric_rollout(
                config, inferer, model_id, dataset, column_types
            )
        score = infer_embedding if config.task == "embedding" else infer_generative
        batches = (score(config, inferer, data, column_types) for data in dataset)
    if not write_prediction_batches(config, model_id, batches):
        raise ValueError(f"Inference produced no valid {config.task} rows")

    logger.info("--- Inference Complete ---")


@beartype
def calculate_item_positions(
    start_positions: np.ndarray,
    context_length: int,
    prediction_length: int,
    training_objective: str,
    target_offset: int = 1,
) -> np.ndarray:
    """Return flattened absolute item positions for inference outputs."""
    objective_class = get_objective_class(training_objective)
    positions = objective_class.item_positions(
        start_positions,
        context_length,
        prediction_length,
    )
    if objective_class.forward_looking:
        positions = positions + target_offset - 1
    return positions


@beartype
def _flatten_valid_mask(
    config: ResolvedInferenceConfig,
    metadata: dict[str, Any],
    prediction_length: int,
    mask_key: str = "target_valid_mask",
) -> np.ndarray:
    valid_mask = metadata.get(mask_key)
    if isinstance(valid_mask, torch.Tensor):
        valid_mask = valid_mask.detach().cpu().numpy()  # type: ignore
    valid_mask = np.asarray(valid_mask, dtype=bool)

    if valid_mask.ndim != 2:
        raise ValueError(f"{mask_key} must be 2D, got shape {valid_mask.shape}.")

    return valid_mask[:, -prediction_length:].reshape(-1)


@beartype
def _apply_valid_prediction_mask(
    values: np.ndarray,
    valid_prediction_mask: np.ndarray,
    label: str,
) -> np.ndarray:
    values = np.asarray(values)
    if values.shape[0] != valid_prediction_mask.shape[0]:
        raise ValueError(
            f"{label} has {values.shape[0]} rows, but valid_prediction_mask has "
            f"{valid_prediction_mask.shape[0]} rows."
        )
    return values[valid_prediction_mask]


@beartype
def _apply_valid_prediction_mask_to_dict(
    values: Optional[dict[str, np.ndarray]],
    valid_prediction_mask: np.ndarray,
    label: str,
) -> Optional[dict[str, np.ndarray]]:
    if values is None:
        return None
    return {
        key: _apply_valid_prediction_mask(
            value, valid_prediction_mask, f"{label}.{key}"
        )
        for key, value in values.items()
    }


def _nullable_prediction_column(values: np.ndarray, present: np.ndarray) -> pl.Series:
    column = pl.Series(values)
    return column.zip_with(pl.Series(present), pl.Series([None], dtype=column.dtype))


@beartype
def _autoregressive_seed_dataframe(
    config: ResolvedInferenceConfig,
    data: pl.DataFrame,
) -> pl.DataFrame:
    """Keep each sequence's earliest subsequence independent of row order."""
    seeds = data.filter(
        pl.col("subsequenceId") == pl.col("subsequenceId").min().over("sequenceId")
    )
    if not config.input_columns:
        return seeds
    columns = [*config.input_columns, OBSERVATION_MASK]
    seed_data = subset_to_input_columns(seeds, columns)
    if not isinstance(seed_data, pl.DataFrame):
        raise TypeError("Expected eager preprocessed autoregressive data")
    expected_columns = set(config.input_columns)
    if OBSERVATION_MASK in seeds.get_column("inputCol"):
        expected_columns.add(OBSERVATION_MASK)
    for sequence_id, sequence_data in seed_data.group_by(
        "sequenceId",
        maintain_order=True,
    ):
        found_columns = set(sequence_data.get_column("inputCol").to_list())
        if found_columns != expected_columns:
            raise InputError(
                f"First autoregressive subsequence for sequenceId={sequence_id!r}: "
                f"{field_diff(expected_columns, found_columns)}"
            )
        if sequence_data.height != len(expected_columns):
            columns = sequence_data.get_column("inputCol")
            duplicates = columns.filter(columns.is_duplicated()).unique().to_list()
            raise InputError(
                f"Duplicate autoregressive inputs for sequenceId={sequence_id!r}: {brief(sorted(duplicates))}"
            )

    return seed_data


@beartype
def _inference_destination(
    project_root: str,
    write_format: str,
    artifact_type: str,
    model_id: str,
    data_id: int,
    target_column: str | None = None,
    output_path: str | None = None,
    *,
    inference_name: str | None = None,
) -> tuple[Path, str]:
    if output_path is not None:
        requested = inference_part_path(Path(project_root) / output_path, data_id)
        directory, filename = requested.parent, requested.name
        label = "output_path"
    else:
        name = f"{model_id}-{inference_name}" if inference_name else model_id
        kind = "embeddings" if artifact_type == "embeddings" else "predictions"
        directory = Path(project_root) / "outputs" / kind / name
        filename = f"part-{data_id:03d}.{write_format}"
        label = f"{artifact_type} output"
    if artifact_type == "probabilities":
        if target_column is None:
            raise ValueError("A probability output requires a target column")
        directory = directory / "probabilities" / target_column
        filename = f"part-{data_id:03d}.{write_format}"
    destination = directory / filename
    return destination, label


def inference_output_path(
    project_root: str,
    write_format: str,
    artifact_type: str,
    model_id: str,
    data_id: int,
    target_column: str | None = None,
    output_path: str | None = None,
    *,
    config: InferenceExecutionConfig | None = None,
) -> str:
    """Resolve a public output shard."""
    destination, label = _inference_destination(
        project_root,
        write_format,
        artifact_type,
        model_id,
        data_id,
        target_column,
        output_path,
        inference_name=config.run.inference_name if config else None,
    )
    if config is not None:
        config.validate_output_destination(destination, label=label)
    return str(destination)


def write_prediction_batches(config, model_id, batches) -> int:
    """Write aligned output parts and return the total number of primary rows."""
    kind = "embeddings" if config.task == "embedding" else "predictions"
    part = 0
    used = 0
    limit = config.shard_size
    rows = 0
    probability_targets = None
    with ExitStack() as stack:

        def open_table(target):
            path = inference_output_path(
                config.project_root,
                config.write_format,
                "probabilities" if target is not None else kind,
                model_id,
                part,
                target,
                output_path=config.output_path,
                config=config,
            )
            return stack.enter_context(
                inference_table_writer(path, config.write_format)
            )

        writers = {}
        for result in batches:
            if result is None:
                continue
            frame, probabilities = result
            for target, table in probabilities.items():
                if table.height != frame.height:
                    raise ValueError(
                        f"Probability table for {target!r} has {table.height} rows, "
                        f"expected {frame.height}"
                    )
            if frame.is_empty():
                continue
            if probability_targets is None:
                probability_targets = set(probabilities)
            elif probability_targets != probabilities.keys():
                raise ValueError(
                    "Probability targets changed between inference batches"
                )
            rows += frame.height
            offset = 0
            while offset < frame.height:
                if not writers:
                    writers = {
                        name: open_table(name) for name in (None, *probabilities)
                    }
                size = frame.height - offset
                if limit is not None:
                    size = min(size, limit - used)
                for target, append in writers.items():
                    table = frame if target is None else probabilities[target]
                    append(table.slice(offset, size))
                offset += size
                used += size
                if used == limit:
                    stack.close()
                    writers.clear()
                    used = 0
                    part += 1
    return rows


def infer_embedding(config, inferer, data, column_data_types):
    prediction_length = inferer.prediction_length
    windowed = _windowed_inference_batch(config, data, column_data_types)
    if windowed.sequence_ids.numel() == 0:
        return None
    embeddings = inferer.infer_embedding(
        {key: value.numpy() for key, value in windowed.inputs.items()},
        metadata={key: value.numpy() for key, value in windowed.metadata.items()},
        column_data_types=column_data_types,
    )
    model_start_positions = windowed.model_start_positions.numpy()
    if config.aligned_data_path:
        # The embedding at each selected model position represents the
        # context used to predict its corresponding target position.
        final_positions = calculate_item_positions(
            model_start_positions,
            config.window_view.context_length,
            prediction_length,
            config.training_objective,
            config.window_view.target_offset,
        )
        valid_prediction_mask = _flatten_valid_mask(
            config, windowed.metadata, prediction_length
        )
    else:
        base_offsets = np.arange(
            config.window_view.context_length - prediction_length,
            config.window_view.context_length,
        )
        base_positions_repeated = np.repeat(model_start_positions, prediction_length)
        final_positions = base_positions_repeated + np.tile(
            base_offsets, len(model_start_positions)
        )
        valid_prediction_mask = _flatten_valid_mask(
            config,
            windowed.metadata,
            prediction_length,
            mask_key="attention_valid_mask",
        )
    split_starts_repeated = np.repeat(
        windowed.split_start_positions.numpy(), prediction_length
    )
    split_ends_repeated = np.repeat(
        windowed.split_end_positions.numpy(), prediction_length
    )
    valid_prediction_mask &= (final_positions >= split_starts_repeated) & (
        final_positions < split_ends_repeated
    )
    coordinates = windowed.output_coordinates(
        final_positions, valid_prediction_mask, prediction_length
    )
    embeddings = _apply_valid_prediction_mask(
        embeddings, valid_prediction_mask, "embeddings"
    )
    embeddings_df = pl.DataFrame(
        {**coordinates, **{str(i): column for i, column in enumerate(embeddings.T)}}
    )
    return embeddings_df, {}


def _decoded_probabilities(index_map, decoder_ids, values):
    """Combine the probability mass of IDs sharing the fallback label."""
    labels = [index_map[i] for i in decoder_ids]
    other = [i for i, label in enumerate(labels) if label == "other"]
    if len(other) > 1:
        combined = values[..., other].sum(axis=-1)
        values = np.delete(values, other[1:], axis=-1)
        values[..., other[0]] = combined
        labels = list(dict.fromkeys(labels))
    return labels, values


def infer_generative(config, inferer, data, column_data_types):
    if config.generation_steps is not None and isinstance(data, pl.DataFrame):
        data = _autoregressive_seed_dataframe(config, data)
    windowed = _windowed_inference_batch(config, data, column_data_types)
    if windowed.sequence_ids.numel() == 0:
        return None
    total_steps = config.generation_steps or 1
    probs, preds = forecast_steps(
        config, inferer, windowed, column_data_types, total_steps
    )

    if total_steps == 1:
        output_count_per_window = inferer.prediction_length
        valid_prediction_mask = _flatten_valid_mask(
            config,
            windowed.metadata,
            inferer.prediction_length,
        )
        item_positions_for_preds = calculate_item_positions(
            windowed.model_start_positions.numpy(),
            config.window_view.context_length,
            inferer.prediction_length,
            config.training_objective,
            config.window_view.target_offset,
        )
    else:
        output_count_per_window = total_steps
        valid_prediction_mask = np.repeat(
            _flatten_valid_mask(config, windowed.metadata, 1),
            total_steps,
        )
        first_positions = (
            windowed.model_start_positions.numpy()
            + config.window_view.context_length
            + config.window_view.target_offset
            - 1
        )
        item_positions_for_preds = np.concatenate(
            [np.arange(start, start + total_steps) for start in first_positions]
        )

    coordinates = windowed.output_coordinates(
        item_positions_for_preds, valid_prediction_mask, output_count_per_window
    )

    if inferer.decode_categories:
        for target_column, predictions in preds.items():
            if target_column in inferer.index_map:
                preds[target_column] = np.array(
                    [inferer.index_map[target_column][i] for i in predictions.flat]
                ).reshape(predictions.shape)

    for target_column, predictions in preds.items():
        if (
            inferer.target_column_types.get(target_column) == "real"
            and target_column not in config.prediction_links
        ):
            preds[target_column] = inferer.invert_normalization(
                predictions, target_column
            )

    assert valid_prediction_mask is not None
    # A static head emits once per window. Only the last output row owns it.
    static_targets = set()
    for name, values in preds.items():
        if output_count_per_window > 1 and len(values) == windowed.sequence_ids.numel():
            static_targets.add(name)
            preds[name] = np.repeat(values.reshape(-1), output_count_per_window)
            if probs is not None and name in probs:
                values_per_window = probs[name]
                aligned = np.full(
                    (
                        len(values),
                        output_count_per_window,
                        values_per_window.shape[-1],
                    ),
                    np.nan,
                    dtype=values_per_window.dtype,
                )
                aligned[:, -1] = values_per_window
                probs[name] = aligned.reshape(-1, values_per_window.shape[-1])

    preds = _apply_valid_prediction_mask_to_dict(preds, valid_prediction_mask, "preds")
    probs = _apply_valid_prediction_mask_to_dict(probs, valid_prediction_mask, "probs")

    tables = {}
    if config.output_probabilities:
        assert probs is not None

        for target_column in inferer.target_columns:
            if inferer.target_column_types[target_column] == "categorical":
                decoder_ids = inferer.target_decoder_ids.get(
                    target_column, range(probs[target_column].shape[-1])
                )
                labels = decoder_ids
                values = probs[target_column]
                if inferer.decode_categories:
                    labels, values = _decoded_probabilities(
                        inferer.index_map[target_column], decoder_ids, values
                    )
                if values.ndim == 3:
                    layout = config.dataset_metadata.depth_layouts.layout_for_column(
                        target_column
                    )
                    if layout is None:
                        raise ValueError(
                            f"Depth probabilities require a layout for {target_column}"
                        )
                    labels = layout.output_names(labels)
                    values = values.reshape(len(values), -1)
                tables[target_column] = probability_table(labels, values)

    assert preds is not None
    columns = {}
    static_present = None
    if static_targets:
        last_window_row = np.zeros_like(valid_prediction_mask)
        last_window_row[output_count_per_window - 1 :: output_count_per_window] = True
        static_present = last_window_row[valid_prediction_mask]
    for target in inferer.target_columns:
        layout = config.dataset_metadata.depth_layouts.layout_for_column(target)
        if layout is None:
            values = preds[target].reshape(-1)
            columns[target] = (
                _nullable_prediction_column(values, static_present)
                if static_present is not None and target in static_targets
                else values
            )
            continue
        layout_name = config.dataset_metadata.depth_layouts.column_to_layout[target]
        occupied = (
            preds[f"depth_occupancy:{layout_name}"].reshape(-1, layout.max_depth_length)
            >= 0
        )
        values = preds[target].reshape(-1, layout.max_depth_length)
        for slot, name in enumerate(layout.output_names([target])):
            columns[name] = _nullable_prediction_column(
                values[:, slot], occupied[:, slot]
            )

    predictions = pl.DataFrame({**coordinates, **columns})
    return predictions, tables


def _forecast_feedback(config, column, value):
    link = config.prediction_links.get(column)
    if link is None:
        return value
    return feedback_value(torch.as_tensor(value), link).numpy()


def infer_numeric_rollout(config, inferer, model_id, dataset, column_data_types):
    """Run the opt-in single-seed path through the shared forecast coordinator."""
    from sequifier.config.rollout_config import CoordinateSeed
    from sequifier.model.execution_schema import ExecutionSchema
    from sequifier.rollout.coordinator import collect_rollout
    from sequifier.rollout.factories import load_adapter
    from sequifier.rollout.preprocessing import FixedNumericPreprocessing
    from sequifier.rollout.seeds import (
        forecast_source_seed,
        indexed_history,
        seed_origin,
    )
    from sequifier.trajectory.sequence_output import (
        publish_inference_rollout,
        trajectory_layout,
    )

    rollout = config.rollout
    metadata = config.dataset_metadata
    columns = list(
        dict.fromkeys(
            config.input_columns + config.static_columns + config.target_columns
        )
    )

    view = config._indexed_view
    action_columns = view.incoming_action_columns
    codec = FixedNumericPreprocessing(
        columns,
        metadata.selected_columns_statistics,
        metadata.normalize_real_columns,
        {
            column: torch.empty((), dtype=column_data_types[column]).numpy().dtype
            for column in columns
        },
        incoming_columns={*action_columns.values(), *metadata.feedback_initial_values},
    )

    coordinate = rollout.seed
    window_origin = {}
    if coordinate is None:
        row = rollout.seed_window_index
        for data_id, data in enumerate(dataset):
            windowed = _windowed_inference_batch(config, data, column_data_types)
            count = windowed.sequence_ids.numel()
            if row < count:
                break
            row -= count
        else:
            raise ValueError(
                f"rollout seed_window_index {rollout.seed_window_index} is outside the prepared dataset windows"
            )
        start = int(windowed.model_start_positions[row])
        coordinate = CoordinateSeed(
            sequenceId=int(windowed.sequence_ids[row]),
            itemPosition=start + config.window_view.context_length - 1,
        )
        window_origin = {
            "data_id": data_id,
            "seed_window_index": rollout.seed_window_index,
            "sequence_id": coordinate.sequenceId,
            "subsequence_id": int(windowed.subsequence_ids[row]),
            "model_start_position": start,
            "window_start_offset": int(windowed.window_start_offsets[row]),
        }
    rows = indexed_history(
        view,
        coordinate,
        config.window_view.context_length,
        forecast_layout=config.storage_layout,
    )
    origin = seed_origin(config, coordinate.sequenceId, coordinate.itemPosition)
    origin.update(window_origin)
    seed = forecast_source_seed(config, coordinate.sequenceId, rows, action_columns)
    layout = trajectory_layout(seed, config.target_columns, rollout.output)
    schema = (
        ExecutionSchema.from_interface(
            inferer.inference_model.interface, config.window_view.context_length
        )
        if inferer.inference_model_type == "pt"
        else inferer.execution_schema
    )
    if schema is None:
        raise ValueError("numeric rollout requires a model execution schema")

    def validate_history(history):
        features, masks = codec.model_inputs(history)
        schema.validate(
            {key: torch.from_numpy(value) for key, value in features.items()},
            {key: torch.from_numpy(value) for key, value in masks.items()},
        )

    def predict(history):
        inputs, masks = codec.model_inputs(history)
        predictions = inferer.forecast_outputs(inputs, masks, column_data_types)
        decoded = {}
        for column in config.target_columns:
            value = np.asarray(predictions[column])
            if value.size != 1:
                raise ValueError(
                    f"rollout predictor must produce one scalar for {column!r}"
                )
            value = _forecast_feedback(config, column, value)
            decoded[column] = np.asarray(codec.decode(column, value)).item()
        return decoded

    # Instantiate only after validating the seed; collect_rollout owns close(),
    # including reset, model, adapter, successor validation, and collection failures.
    adapter = load_adapter(rollout.environment)
    trajectory = collect_rollout(
        predict,
        adapter,
        seed,
        rollout,
        config.target_columns,
        rollout.max_steps,
        random_seed=config.seed,
        history_validator=validate_history,
        metadata={
            "model_id": model_id,
            "model_paths": config.model_paths,
            "model_interface": config.model_interface,
            "training_objective": config.training_objective,
            "target_offset": config.window_view.target_offset,
            "context_length": config.window_view.context_length,
            "preprocessing": codec.to_dict(),
            "rollout": rollout.model_dump(mode="json"),
            "collection_budget": rollout.max_steps,
            "seed": config.seed,
            "enforce_determinism": config.enforce_determinism,
            "seed_origin": origin,
        },
    )
    publish_inference_rollout(trajectory, config, layout)


def _append_forecast(history: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Advance the time axis, retaining each sample's physical slot axes."""
    next_frame = value.reshape(history[:, -1:].shape).astype(history.dtype, copy=False)
    return np.concatenate((history[:, 1:], next_frame), axis=1)


def _merge_forecast_steps(
    steps: list[dict[str, np.ndarray]], static_targets: set[str]
) -> dict[str, np.ndarray]:
    """Flatten sample and step axes while preserving slots and class scores."""
    if len(steps) == 1:
        return steps[0].copy()
    merged = {}
    for name in steps[0]:
        if name in static_targets:
            merged[name] = steps[-1][name]
        else:
            values = np.stack([step[name] for step in steps], axis=1)
            merged[name] = values.reshape(-1, *values.shape[2:])
    return merged


@beartype
def forecast_steps(
    config: Any,
    inferer: "Inferer",
    windowed: WindowedInferenceBatch,
    column_data_types: dict[str, torch.dtype],
    total_steps: int = 1,
) -> tuple[Optional[dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """Advance prepared windows and collect sample-major predictions for each step."""
    data, metadata = windowed.inputs, windowed.metadata
    X = {
        key: tensor.numpy()
        for key, tensor in data.items()
        if key in config.input_columns
        or key in config.static_columns
        or key.startswith("__image:")
        or key == "__preconditioning_image"
    }
    metadata_for_step = {key: tensor.numpy() for key, tensor in metadata.items()}
    behaviors = config.generation_inputs
    held, held_masks = {}, {}
    if total_steps > 1:
        held, held_masks = held_seed_values(
            tuple(name for name, mode in behaviors.items() if mode == "hold_last"),
            data,
            metadata,
        )
        if "observed_history" in behaviors.values():
            metadata_for_step[HISTORY_MEMORY] = inferer.observed_memory(
                X, metadata_for_step, column_data_types
            )
    layouts = config.dataset_metadata.depth_layouts
    input_layouts = layouts.relevant_layouts(config.input_columns)
    prediction_steps = []
    probability_steps = []

    for i in range(total_steps):
        outputs = inferer.forecast_outputs(X, metadata_for_step, column_data_types)
        preds_for_step, probabilities = inferer.decode_outputs(
            outputs, include_probabilities=config.output_probabilities
        )
        if probabilities is not None:
            probability_steps.append(probabilities)
        prediction_steps.append(preds_for_step)
        if i + 1 == total_steps:
            break

        next_metadata = metadata_for_step.copy()
        next_values = {
            col: _forecast_feedback(config, col, preds_for_step[col])
            for col in config.input_columns
            if behaviors.get(col, "prediction") == "prediction"
        }
        next_values.update({key: value.numpy() for key, value in held.items()})
        for key, value in held_masks.items():
            next_metadata[key] = _append_forecast(metadata_for_step[key], value.numpy())
        for name, layout in input_layouts.items():
            mask_key = depth_mask_metadata_key(name)
            mask = metadata_for_step[mask_key]
            occupied = (
                preds_for_step[f"depth_occupancy:{name}"].reshape(
                    mask.shape[0], layout.max_depth_length
                )
                >= 0
            )
            next_metadata[mask_key] = _append_forecast(mask, occupied)
            for col in layout.columns:
                values = next_values[col].reshape(occupied.shape)
                next_values[col] = np.where(occupied, values, 0)

        X = X.copy()
        for col, value in next_values.items():
            X[col] = _append_forecast(X[col], value)
        if "attention_valid_mask" in metadata_for_step:
            mask = metadata_for_step["attention_valid_mask"]
            next_metadata["attention_valid_mask"] = _append_forecast(
                mask, np.ones_like(mask[:, -1])
            )
        metadata_for_step = next_metadata

    static_targets = set(config.dataset_metadata.static_columns)
    final_preds = _merge_forecast_steps(prediction_steps, static_targets)
    for name in inferer.target_columns:
        if not layouts.is_deep_column(name):
            final_preds[name] = final_preds[name].reshape(-1)
    final_probs = (
        _merge_forecast_steps(probability_steps, static_targets)
        if probability_steps
        else None
    )
    return (final_probs, final_preds)


def _conditioned_onnx_sessions(path, providers, **options):
    """Open the seed encoder and the forecast step at the exported memory tensor."""
    import onnx

    graph = onnx.load(path)
    extractor = onnx.utils.Extractor(graph)
    inputs = [item.name for item in graph.graph.input]
    outputs = [item.name for item in graph.graph.output]

    def session(input_names, output_names):
        part = extractor.extract_model(input_names, output_names)
        part.metadata_props.extend(graph.metadata_props)
        used = {name for node in part.graph.node for name in node.input}
        for item in list(part.graph.input):
            if item.name not in used:
                part.graph.input.remove(item)
        return onnxruntime.InferenceSession(
            part.SerializeToString(), providers=providers, **options
        )

    return session(inputs, [HISTORY_MEMORY]), session(
        [*inputs, HISTORY_MEMORY], outputs
    )


def _validate_group_controls(schema, length, names):
    """Check ONNX sampling controls against the resolved feedback columns."""
    expected = ExecutionSchema((), (), {}, {})
    if names:
        expected = expected.with_group_sampling(length, names)
    draws = tuple(
        item for item in schema.inputs if GROUP_DRAWS in (item.key, item.name)
    )
    choices = tuple(
        item for item in schema.outputs if GROUP_CHOICES in (item["key"], item["name"])
    )
    if draws != expected.inputs or choices != expected.outputs:
        raise ValueError(
            f"ONNX horizontal sampling controls disagree with prediction length "
            f"{length} and feedback columns {names!r}"
        )


class Inferer:
    """Inference runtime for PT/ONNX sequifier models."""

    execution_schema: "ExecutionSchema | None" = None
    history_session: onnxruntime.InferenceSession | None = None
    sampled_prefix: tuple[str, ...] = ()

    @beartype
    def __init__(self, config: ResolvedInferenceConfig, model: ResolvedInferenceModel):
        """Open the selected backend using the resolved inference contract."""
        metadata = config.dataset_metadata
        assert config.prediction_length is not None
        self.training_objective = config.training_objective
        self.decode_categories = config.decode_categories
        self.selected_columns_statistics = metadata.selected_columns_statistics
        self.normalize_real_columns = metadata.normalize_real_columns
        self.target_columns = config.target_columns
        self.target_column_types = config.target_column_types
        self.index_map = construct_index_maps(
            metadata.id_maps,
            [
                name
                for name in self.target_columns
                if self.target_column_types[name] == "categorical"
            ],
            config.decode_categories,
            label_types=metadata.categorical_label_types,
        )
        self.device = config.device
        self.sample_from_distribution_columns = config.sample_from_distribution_columns
        self.prediction_length = config.prediction_length
        if config.task == "forecast":
            layout = horizontal_layout(model.execution.interface(model.interface_name))
            if layout is not None:
                self.sampled_prefix = layout.sampled_prefix
                if model.onnx_schema is not None:
                    _validate_group_controls(
                        model.onnx_schema, self.prediction_length, self.sampled_prefix
                    )
        self.inference_batch_size = config.inference_batch_size
        self.inference_model_type = Path(model.path).suffix.lower()[1:]
        if self.inference_model_type == "onnx":
            execution_providers = [
                "CUDAExecutionProvider"
                if config.device.startswith("cuda")
                else "CPUExecutionProvider"
            ]
            if any(
                provider not in onnxruntime.get_available_providers()
                for provider in execution_providers
            ):
                raise ValueError(
                    f"Requested ONNX providers are unavailable: {execution_providers}"
                )
            if config.device.startswith("cuda:"):
                execution_providers = [
                    (
                        "CUDAExecutionProvider",
                        {"device_id": int(config.device.split(":")[1])},
                    )
                ]
            kwargs = {}
            if config.infer_with_dropout:
                session_options = onnxruntime.SessionOptions()
                session_options.graph_optimization_level = (
                    onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
                )
                kwargs["sess_options"] = session_options
                kwargs["disabled_optimizers"] = ["EliminateDropout"]

            if (
                config.task == "forecast"
                and "observed_history" in config.generation_inputs.values()
            ):
                self.history_session, self.ort_session = _conditioned_onnx_sessions(
                    model.path, execution_providers, **kwargs
                )
            else:
                self.ort_session = onnxruntime.InferenceSession(
                    model.path, providers=execution_providers, **kwargs
                )
            from sequifier.model.execution_schema import DROPOUT_MODE_KEY

            properties = self.ort_session.get_modelmeta().custom_metadata_map
            mode = properties.get(DROPOUT_MODE_KEY)
            requested = "stochastic" if config.infer_with_dropout else "evaluation"
            if mode is None:
                raise ValueError("ONNX graph is missing dropout capability metadata")
            if mode != requested:
                raise ValueError(
                    f"ONNX graph provides {mode} dropout mode, but inference requests {requested}; export a graph for the requested mode"
                )
            assert model.onnx_schema is not None
            self.execution_schema = model.onnx_schema
            self.target_decoder_ids = load_onnx_target_decoder_ids(
                self.ort_session,
                self.target_columns,
                self.target_column_types,
                model.onnx_schema,
                config.task == "forecast",
            )
        else:
            self.inference_model = load_inference_model(
                model, config.device, config.infer_with_dropout
            )
            self.target_decoder_ids = self.inference_model.target_decoder_ids

        # A numeric category may share its output column with a reserved token
        # or a sparse fallback. Choose one dtype before the first batch.
        for target, labels in self.index_map.items():
            ids = self.target_decoder_ids.get(target, ())
            if any(isinstance(labels[i], str) for i in ids):
                for i, label in labels.items():
                    labels[i] = str(label)

    @beartype
    def invert_normalization(
        self, values: np.ndarray, target_column: str
    ) -> np.ndarray:
        """Invert target-column Z-score normalization."""
        if not self.normalize_real_columns:
            return values
        return denormalize_values(
            values, self.selected_columns_statistics[target_column]
        )

    @beartype
    def _exclude_mask_token(
        self,
        values: np.ndarray,
        *,
        target_column: str,
    ) -> np.ndarray:
        """Remove the input-only BERT mask class and renormalize rows."""
        decoder_ids = self.target_decoder_ids.get(
            target_column, range(values.shape[-1])
        )
        mask_id = bert_mask_index(self.training_objective, decoder_ids)
        if mask_id is None:
            return values

        adjusted = np.array(values, copy=True)
        adjusted[..., mask_id] = -np.inf
        row_max = np.max(adjusted, axis=-1, keepdims=True)
        if not np.isfinite(row_max).all():
            raise ValueError("BERT categorical outputs contain no generatable classes.")
        log_normalizers = row_max + np.log(
            np.exp(adjusted - row_max).sum(axis=-1, keepdims=True)
        )
        return adjusted - log_normalizers

    @beartype
    def infer_embedding(
        self,
        x: dict[str, np.ndarray],
        metadata: dict[str, np.ndarray],
        column_data_types: dict[str, torch.dtype],
    ) -> np.ndarray:
        """Return embeddings for a feature-array batch."""
        return self.adjust_and_infer_embedding(
            x, len(next(iter(x.values()))), metadata, column_data_types
        )

    @beartype
    def forecast_outputs(self, x, metadata, column_data_types):
        size = len(next(iter(x.values())))
        if self.sampled_prefix:
            draws = np.full(
                (size, self.prediction_length, len(self.sampled_prefix)),
                -1,
                dtype=np.float32,
            )
            for i, name in enumerate(self.sampled_prefix):
                if name in (self.sample_from_distribution_columns or ()):
                    draws[:, :, i] = np.random.random((size, self.prediction_length))
            metadata = {**metadata, GROUP_DRAWS: draws}
        outputs = self.adjust_and_infer_generative(x, size, metadata, column_data_types)
        for name, values in outputs.items():
            if not np.isfinite(values).all():
                raise ValueError(f"Inference resulted in non-finite values for {name}")
            if self.target_column_types.get(name) == "categorical":
                outputs[name] = self._exclude_mask_token(values, target_column=name)
        return outputs

    def decode_outputs(self, outputs, *, include_probabilities):
        sampled = self.sample_from_distribution_columns or ()
        outputs = dict(outputs)
        choices = outputs.pop(GROUP_CHOICES, None)
        if self.sampled_prefix:
            expected = (len(outputs[self.sampled_prefix[0]]), len(self.sampled_prefix))
            if (
                choices is None
                or choices.dtype != np.int64
                or choices.shape != expected
            ):
                raise ValueError(
                    f"Expected horizontal choices of shape {expected} and dtype int64"
                )
        decoded = dict(outputs)
        distributions = {}
        for name in self.target_columns:
            if self.target_column_types[name] != "categorical":
                continue
            scores = outputs[name]
            if include_probabilities or name in sampled:
                weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
                distributions[name] = weights / weights.sum(axis=-1, keepdims=True)
            if name in self.sampled_prefix:
                selected = choices[:, self.sampled_prefix.index(name)]
                if not np.isin(selected, self.target_decoder_ids[name]).all():
                    raise ValueError(f"Invalid horizontal choice for {name!r}")
                decoded[name] = selected
                continue
            indices = (
                sample_with_cumsum(distributions[name])
                if name in sampled
                else scores.argmax(-1)
            )
            decoded[name] = (
                np.asarray(self.target_decoder_ids[name])[indices]
                if name in self.target_decoder_ids
                else indices
            )
        return decoded, (
            {**outputs, **distributions} if include_probabilities else None
        )

    @beartype
    def adjust_and_infer_embedding(
        self,
        x: dict[str, np.ndarray],
        size: int,
        metadata: dict[str, np.ndarray],
        column_data_types: dict[str, torch.dtype],
    ):
        """Batch embedding inference across the active backend."""
        x_adjusted = self.prepare_inference_batches(x)
        metadata_adjusted = self.prepare_inference_batches(metadata)
        if self.inference_model_type == "onnx":
            inference_batch_embeddings = [
                self.infer_pure(x_sub, metadata_sub)[0]
                for x_sub, metadata_sub in zip(x_adjusted, metadata_adjusted)
            ]
            embeddings = np.concatenate(inference_batch_embeddings, axis=0)[
                : size * self.prediction_length
            ]
        elif self.inference_model_type == "pt":
            embeddings = infer_with_embedding_model(
                self.inference_model,
                x_adjusted,
                self.device,
                metadata=metadata_adjusted,
                column_data_types=column_data_types,
            )
        else:
            assert False, "not possible"
        return embeddings

    @beartype
    def adjust_and_infer_generative(
        self,
        x: dict[str, np.ndarray],
        size: int,
        metadata: dict[str, np.ndarray],
        column_data_types: dict[str, torch.dtype],
    ):
        """Batch generative inference across the active backend."""
        x_adjusted = self.prepare_inference_batches(x)
        metadata_adjusted = self.prepare_inference_batches(metadata)
        if self.inference_model_type == "onnx":
            out_subs = [
                dict(
                    zip(
                        [item["key"] for item in self.execution_schema.outputs]
                        if self.execution_schema
                        else self.target_columns,
                        self.infer_pure(x_sub, metadata_sub),
                    )
                )
                for x_sub, metadata_sub in zip(x_adjusted, metadata_adjusted)
            ]
            outs = {
                target_column: np.concatenate(
                    [out_sub[target_column] for out_sub in out_subs], axis=0
                )[: size * self.prediction_length, :]
                for target_column in out_subs[0]
            }
        elif self.inference_model_type == "pt":
            assert x is not None
            outs = infer_with_generative_model(
                self.inference_model,
                x_adjusted,
                self.device,
                size * self.prediction_length,
                self.target_columns,
                metadata=metadata_adjusted,
                column_data_types=column_data_types,
            )
        else:
            assert False
            outs = {}  # for type checking

        return outs

    def observed_memory(self, features, metadata, column_data_types):
        inputs = self.prepare_inference_batches(features)
        masks = self.prepare_inference_batches(metadata)
        if self.inference_model_type == "pt":
            return infer_observed_memory(
                self.inference_model, inputs, masks, self.device, column_data_types
            )
        return np.concatenate(
            [self._onnx_observed_memory(x, m) for x, m in zip(inputs, masks)]
        )

    def _onnx_observed_memory(self, x, metadata):
        session = self.history_session
        assert session is not None
        if self.sampled_prefix and GROUP_DRAWS not in metadata:
            size = len(next(iter(x.values())))
            draws = np.full(
                (size, self.prediction_length, len(self.sampled_prefix)),
                -1,
                dtype=np.float32,
            )
            metadata = {**metadata, GROUP_DRAWS: draws}
        (memory,) = session.run(
            [HISTORY_MEMORY], self._onnx_inputs(session, x, metadata)
        )
        if not isinstance(memory, np.ndarray):
            raise ValueError("Expected a dense ONNX history memory tensor")
        return memory

    @beartype
    def prepare_inference_batches(
        self, x: dict[str, np.ndarray]
    ) -> list[dict[str, np.ndarray]]:
        """Split feature arrays into backend-sized batches."""
        if not x:
            return []
        size = next(iter(x.values())).shape[0]
        if any(value.shape[0] != size for value in x.values()):
            first = next(iter(x))
            others = (
                f"{name}={value.shape[0]}"
                for name, value in x.items()
                if value.shape[0] != size
            )
            raise InputError(
                f"Inference arrays disagree on batch size: {first}={size}, {brief(others)}"
            )
        return [
            {
                key: value[start : start + self.inference_batch_size]
                for key, value in x.items()
            }
            for start in range(0, size, self.inference_batch_size)
        ]

    def _onnx_inputs(self, session, x, metadata):
        schema = self.execution_schema
        assert schema is not None
        # A graph accepts masked and fully observed datasets. Exempt fields
        # (including recorded actions) have no observation mask in storage.
        metadata = metadata.copy()
        for item in schema.inputs:
            if (
                item.key.startswith("input_observation_mask:")
                and item.key not in metadata
            ):
                metadata[item.key] = np.zeros_like(metadata["attention_valid_mask"])
        schema.validate(
            {key: torch.from_numpy(value) for key, value in x.items()},
            {key: torch.from_numpy(value) for key, value in metadata.items()},
        )
        descriptors = {item.name: item for item in schema.inputs}
        ort_inputs = {}
        sizes = set()
        for session_input in session.get_inputs():
            input_name = session_input.name
            if input_name == HISTORY_MEMORY:
                memory = metadata[HISTORY_MEMORY]
                sizes.add(memory.shape[0])
                ort_inputs[input_name] = memory
                continue
            descriptor = descriptors[input_name]
            value = (metadata if descriptor.role == "metadata" else x)[descriptor.key]
            if descriptor.role == "feature":
                for name, layout in schema.depth_layouts.items():
                    if descriptor.key in layout["columns"]:
                        value = np.where(metadata[f"depth_valid_mask:{name}"], value, 0)
            if len(value.shape) != len(session_input.shape):
                raise ValueError(f"ONNX input {input_name!r} has incorrect rank")
            for axis, expected in enumerate(session_input.shape):
                if axis and isinstance(expected, int) and value.shape[axis] != expected:
                    raise ValueError(
                        f"ONNX input {input_name!r} has incorrect capacity"
                    )
            expected_dtype = ONNX_NUMPY_DTYPES.get(session_input.type)
            if expected_dtype is None:
                raise ValueError(f"Unsupported ONNX input dtype {session_input.type}")
            if expected_dtype == np.bool_ and value.dtype != np.bool_:
                raise ValueError("ONNX validity masks must have boolean dtype")
            value = value.astype(expected_dtype, copy=False)
            if np.issubdtype(value.dtype, np.floating) and not np.isfinite(value).all():
                raise ValueError(f"{input_name}: input conversion overflowed")
            sizes.add(value.shape[0])
            ort_inputs[input_name] = value
        if len(sizes) != 1 or 0 in sizes:
            raise ValueError("ONNX inputs need one common non-empty batch size")
        return ort_inputs

    @beartype
    def infer_pure(
        self,
        x: dict[str, np.ndarray],
        metadata: dict[str, np.ndarray],
    ) -> list[np.ndarray]:
        """Run one ONNX batch and flatten sequence-major outputs."""
        metadata = metadata or {}
        schema = self.execution_schema
        assert schema is not None
        if self.history_session is not None and HISTORY_MEMORY not in metadata:
            metadata = {
                **metadata,
                HISTORY_MEMORY: self._onnx_observed_memory(x, metadata),
            }
        ort_inputs = self._onnx_inputs(self.ort_session, x, metadata)
        output_names = [item["name"] for item in schema.outputs]
        ort_outs = self.ort_session.run(output_names, ort_inputs)

        outputs = []
        for output in ort_outs:
            if not isinstance(output, np.ndarray) or output.ndim not in (3, 4):
                raise ValueError(
                    "Expected a sequence-major ONNX output tensor of rank three or four"
                )
            outputs.append(output.swapaxes(0, 1).reshape(-1, *output.shape[2:]))
        return outputs


@beartype
def sample_with_cumsum(probabilities: np.ndarray) -> np.ndarray:
    """Draw one class per prediction, retaining its sample and depth axes."""
    if not np.isfinite(probabilities).all():
        raise ValueError("Sampling probabilities must be finite.")
    cumulative = probabilities.cumsum(axis=-1, dtype=np.float64)
    cumulative /= cumulative[..., -1:]
    threshold = np.random.random((*probabilities.shape[:-1], 1))
    return (threshold < cumulative).argmax(axis=-1)
