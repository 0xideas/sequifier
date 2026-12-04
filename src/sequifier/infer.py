import json
import os
import warnings
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import onnxruntime
import polars as pl
import torch
from beartype.typing import Iterator
from loguru import logger

from sequifier.config.column_names import next_item_coordinates
from sequifier.config.depth_layout import depth_mask_metadata_key
from sequifier.config.infer_config import ResolvedInferenceConfig, load_inferer_config
from sequifier.config.inference_common import (
    InferenceExecutionConfig,
    ResolvedInferenceModel,
)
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
    needs_part,
    note_output_part,
    probability_table,
    rollout_journal,
)
from sequifier.io.inference_workspace import write_inference_data as write_data
from sequifier.io.output_paths import (
    inference_part_path,
    require_file_destinations,
    unique_paths,
)
from sequifier.io.preprocessing import denormalize_values
from sequifier.model.execution_schema import ExecutionSchema
from sequifier.model.generation import HISTORY_MEMORY, held_seed_values
from sequifier.objectives import get_objective_class
from sequifier.special_tokens import (
    ONNX_CATEGORICAL_TARGET_CODECS_KEY,
    SPECIAL_TOKEN_IDS,
)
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
        raise ValueError(
            "ONNX categorical target codecs must match the configured categorical "
            f"targets: expected {sorted(categorical_targets)}, "
            f"found {sorted(loaded_codecs)}."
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
def infer(args: Any, args_config: dict[str, Any], *, preview: bool = False) -> None:
    """Load inference config and dispatch the worker."""
    if not preview:
        logger.info("--- Starting Inference ---")
    config_path = (
        args.config_path if args.config_path is not None else "configs/infer.yaml"
    )

    skip_metadata = args_config.get("skip_metadata", False)
    with ExitStack() as stack:
        config = load_inferer_config(
            config_path,
            args_config,
            skip_metadata,
            workspace_stack=stack,
            preview=preview,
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

    _seed_inference(config)
    infer_worker(config)


def _seed_inference(config):
    configure_determinism(config.seed, config.enforce_determinism)
    # Seed once for this CLI run, before creating any ORT sessions.
    # ORT takes a signed int32. Preserve all 32 bits of the authored seed.
    ort_seed = config.seed if config.seed < 2**31 else config.seed - 2**32
    onnxruntime.set_seed(ort_seed)


@beartype
def load_pt_dataset(
    data_path: str, start_pct: float, end_pct: float, partition=(0, 1)
) -> Iterator[Any]:
    """Yield a percentage slice of sorted top-level PT files."""
    pt_files = sorted(Path(data_path).glob("*.pt"))

    total = len(pt_files)
    start_idx = int(total * start_pct / 100)
    end_idx = int(total * end_pct / 100)

    for pt_file in pt_files[start_idx + partition[0] : end_idx : partition[1]]:
        from sequifier.config.depth_layout import DepthLayoutRegistryModel
        from sequifier.config.metadata import validate_persisted_metadata_versions
        from sequifier.io.pt_payload import load_pt_payload

        metadata_path = Path(data_path) / "metadata.json"
        folder_metadata = (
            json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        )
        if metadata_path.exists():
            validate_persisted_metadata_versions(folder_metadata)
        yield load_pt_payload(
            pt_file,
            layouts=DepthLayoutRegistryModel.model_validate(
                folder_metadata.get("depth_layouts", {})
            ),
            n_classes=folder_metadata.get("n_classes"),
        )


@beartype
def load_parquet_folder_dataset(
    data_path: str, start_pct: float, end_pct: float, partition=(0, 1)
) -> Iterator[Any]:
    """Yield a percentage slice of sorted top-level Parquet files."""
    parquet_files = sorted(Path(data_path).glob("*.parquet"))

    total = len(parquet_files)
    start_idx = int(total * start_pct / 100)
    end_idx = int(total * end_pct / 100)

    for parquet_file in parquet_files[
        start_idx + partition[0] : end_idx : partition[1]
    ]:
        yield pl.read_parquet(parquet_file)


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


@beartype
def _windowed_inference_batch_from_storage(
    config: ResolvedInferenceConfig,
    sequences: dict[str, torch.Tensor],
    sequence_ids: torch.Tensor,
    subsequence_ids: torch.Tensor,
    start_positions: torch.Tensor,
    left_pad_lengths: torch.Tensor,
    depth_valid_masks: Optional[dict[str, torch.Tensor]] = None,
    split_start_positions: Optional[torch.Tensor] = None,
    split_end_positions: Optional[torch.Tensor] = None,
) -> WindowedInferenceBatch:
    from sequifier.io.window_sampling import target_valid_from_offsets

    effective_split_start_positions: torch.Tensor = (
        start_positions + left_pad_lengths
        if split_start_positions is None
        else split_start_positions
    )
    effective_split_end_positions: torch.Tensor = (
        start_positions + config.storage_layout.window_length
        if split_end_positions is None
        else split_end_positions
    )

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
                left_pad_lengths, start_positions, effective_split_start_positions
            ),
        )
        logical_indices = torch.arange(len(sample_index), dtype=torch.int64)
        stored_rows, input_starts = sample_index.resolve(logical_indices)
    inputs = {
        column: plan.gather(
            sequences[column],
            stored_rows,
            input_starts,
        )
        for column in config.input_columns
    }
    if config.static_columns:
        from sequifier.io.static_features import table_for_config

        static_table = table_for_config(config)
        assert static_table is not None
        inputs.update(static_table.lookup(sequence_ids[stored_rows]))
    metadata = plan.build_masks(
        left_pad_lengths[stored_rows],
        input_starts,
    )
    relative_positions = torch.arange(
        config.window_view.context_length, dtype=torch.int64
    )
    target_positions = (
        start_positions[stored_rows, None]
        + input_starts[:, None]
        + config.window_view.target_offset
        + relative_positions[None, :]
    )
    metadata["target_valid_mask"] &= (
        target_positions >= effective_split_start_positions[stored_rows, None]
    ) & (target_positions < effective_split_end_positions[stored_rows, None])
    if (
        config.dataset_metadata.image_sources
        or config.dataset_metadata.preconditioning_image is not None
    ):
        image_store = config.image_store()
        assert image_store is not None
        input_positions = (
            start_positions[stored_rows, None]
            + input_starts[:, None]
            + relative_positions[None, :]
        )
        images, image_masks = image_store.gather(
            sequence_ids[stored_rows],
            input_positions,
            metadata["attention_valid_mask"],
        )
        inputs.update(images)
        metadata.update(image_masks)
    for name, mask in (depth_valid_masks or {}).items():
        metadata[depth_mask_metadata_key(name)] = plan.gather(
            mask, stored_rows, input_starts
        )
    return WindowedInferenceBatch(
        inputs=inputs,
        metadata=metadata,
        sequence_ids=sequence_ids[stored_rows],
        subsequence_ids=subsequence_ids[stored_rows],
        model_start_positions=start_positions[stored_rows] + input_starts,
        window_start_offsets=input_starts,
        split_start_positions=effective_split_start_positions[stored_rows],
        split_end_positions=effective_split_end_positions[stored_rows],
    )


@beartype
def _windowed_inference_batch_from_dataframe(
    config: ResolvedInferenceConfig,
    data: pl.DataFrame,
    column_data_types: dict[str, torch.dtype],
) -> WindowedInferenceBatch:
    if config.input_columns:
        subset = subset_to_input_columns(data, config.input_columns)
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
    return _windowed_inference_batch_from_storage(
        config,
        payload.sequences,
        payload.sequence_ids,
        payload.subsequence_ids,
        payload.start_item_positions,
        payload.left_pad_lengths,
        split_start_positions=payload.split_start_item_positions,
        split_end_positions=payload.split_end_item_positions,
    )


@beartype
def _windowed_inference_batch_from_pt(
    config: ResolvedInferenceConfig,
    data: Any,
    column_data_types: dict[str, torch.dtype],
) -> WindowedInferenceBatch:
    from sequifier.io.pt_payload import StoredTensorBatch, validate_tensor_inputs

    if not isinstance(data, StoredTensorBatch):
        raise TypeError(f"Unsupported preprocessed PT payload: {type(data).__name__}")
    sequences = data.sequences
    sequence_ids = data.sequence_ids
    subsequence_ids = data.subsequence_ids
    start_positions = data.start_item_positions
    left_pad_lengths = data.left_pad_lengths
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
        config,
        sequences,
        sequence_ids,
        subsequence_ids,
        start_positions,
        left_pad_lengths,
        depth_valid_masks=masks,
        split_start_positions=data.split_start_item_positions,
        split_end_positions=data.split_end_item_positions,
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
    from sequifier.io.pt_payload import StoredTensorBatch

    if isinstance(data, StoredTensorBatch):
        return _windowed_inference_batch_from_pt(
            config,
            data,
            column_data_types,
        )
    raise TypeError(f"Unsupported preprocessed inference chunk: {type(data).__name__}")


def _indexed_inference_batches(config, partition=(0, 1)):
    from sequifier.objectives import get_objective_class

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
        forecast = (
            config.task == "forecast"
            and get_objective_class(config.training_objective).forward_looking
        )
        selection = config.fresh_prediction_positions
        right_edge = selection == "right_edge" or (selection is None and forecast)
        entries = view.prediction_entries(
            config.context_length,
            config.window_view.target_offset,
            config.window_stride or config.context_length,
            right_edge,
            forecast,
        )
    return view.tensor_batches(
        metadata,
        config.input_columns,
        config.storage_layout.window_length,
        entries,
        partition=partition,
    )


@beartype
def infer_worker(
    config: ResolvedInferenceConfig,
    percentage_limits: tuple[float, float] = (0.0, 100.0),
    *,
    partition=(0, 1),
):
    """Load data, instantiate models, and run the configured inference mode."""
    indexed = getattr(config, "_indexed_view", None) is not None
    if getattr(config, "input_layout", "auto") == "raw" and not indexed:
        from sequifier.config.infer_config import bind_indexed_input_resources
        from sequifier.io.prepare_inference import fresh_view_from_raw

        with fresh_view_from_raw(config, required_columns=config.input_columns) as view:
            metadata = view.metadata()
            selected = config.dataset_metadata
            config = config.model_copy(
                update={
                    "dataset_metadata": bind_indexed_input_resources(
                        selected, metadata
                    ),
                    "static_features_path": metadata.static_features_path,
                }
            )
            config._indexed_view = view
            return infer_worker(config, percentage_limits)
    if config.run.execution.parallel is not None:
        from sequifier.io.parallel_inference import run_parallel_inference

        return run_parallel_inference(config, percentage_limits)
    logger.info(f"Reading data from '{config.data_path}'...")
    is_folder_input = not indexed and os.path.isdir(
        normalize_path(config.data_path, config.project_root)
    )
    start_pct, end_pct = percentage_limits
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

    for model in config._models:
        if not needs_part(config, Path(model.path).stem):
            continue
        if indexed:
            dataset = _indexed_inference_batches(config, partition)
        elif is_folder_input:
            if config.read_format == "pt":
                dataset = load_pt_dataset(
                    config.data_path, start_pct, end_pct, partition
                )
            elif config.read_format == "parquet":
                dataset = load_parquet_folder_dataset(
                    config.data_path, start_pct, end_pct, partition
                )

        if dataset is None:
            raise Exception(
                f"Unsupported input type or read format: {config.read_format}"
            )

        inferer = Inferer(config, model)
        column_data_types = _torch_column_types(config)

        model_id = Path(model.path).stem

        logger.info(f"Inferring for {model_id}")
        if config.task == "forecast":
            if config.output_path is not None and config.output_probabilities:
                part_count = 1
                if is_folder_input:
                    total = len(
                        list(Path(config.data_path).glob(f"*.{config.read_format}"))
                    )
                    part_count = len(
                        range(total)[
                            int(total * start_pct / 100) : int(total * end_pct / 100)
                        ]
                    )
                validate_probability_destinations(
                    config, model_id, inferer.target_column_types, part_count
                )
            infer_generative(
                config, inferer, model_id, dataset, column_data_types, partition
            )
        if config.task == "embedding":
            infer_embedding(
                config, inferer, model_id, dataset, column_data_types, partition
            )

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
    """Keep the first physical subsequence for each autoregressive sequence."""
    verify_variable_order(data)
    if not config.input_columns:
        return data.filter(
            pl.col("subsequenceId")
            == pl.col("subsequenceId").first().over("sequenceId")
        ).unique(subset=["sequenceId", "subsequenceId"], maintain_order=True)
    selected = subset_to_input_columns(data, config.input_columns)
    if not isinstance(selected, pl.DataFrame):
        raise TypeError("Expected eager preprocessed autoregressive data")

    seed_data = selected.filter(
        pl.col("subsequenceId") == pl.col("subsequenceId").first().over("sequenceId")
    )
    expected_columns = set(config.input_columns)
    for sequence_id, sequence_data in seed_data.group_by(
        "sequenceId",
        maintain_order=True,
    ):
        found_columns = set(sequence_data.get_column("inputCol").to_list())
        if found_columns != expected_columns:
            raise ValueError(
                "The first autoregressive subsequence must contain every input "
                f"column exactly once for sequenceId={sequence_id!r}; expected "
                f"{sorted(expected_columns)}, found {sorted(found_columns)}."
            )
        if sequence_data.height != len(expected_columns):
            raise ValueError(
                "The first autoregressive subsequence contains duplicate input "
                f"rows for sequenceId={sequence_id!r}."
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
) -> tuple[Path, str]:
    if output_path is not None and artifact_type in {"predictions", "embeddings"}:
        destination = inference_part_path(Path(project_root) / output_path, data_id)
        label = "output_path"
    else:
        output_dir = Path(project_root) / "outputs" / artifact_type / model_id
        if target_column is not None:
            output_dir /= target_column
        destination = output_dir / f"part-{data_id:03d}.{write_format}"
        label = f"{artifact_type} output"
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
    """Prepare an inference output path, checking inputs before creating directories."""
    destination, label = _inference_destination(
        project_root,
        write_format,
        artifact_type,
        model_id,
        data_id,
        target_column,
        output_path,
    )
    if config is not None:
        config.validate_output_destination(destination, label=label)
    note_output_part(destination, model_id, data_id)
    destination.parent.mkdir(parents=True, exist_ok=True)
    return str(destination)


def validate_probability_destinations(config, model_id, target_types, part_count):
    """Reserve all prediction and probability files before writing either."""
    reserved, existing_files = set(), set()
    for part in range(part_count):
        reserve_prediction_part(
            config, model_id, target_types, part, reserved, existing_files
        )


def reserve_prediction_part(
    config, model_id, target_types, part, reserved, existing_files
):
    paths = [
        _inference_destination(
            config.project_root,
            config.write_format,
            "predictions",
            model_id,
            part,
            output_path=config.output_path,
        )[0],
        *(
            _inference_destination(
                config.project_root,
                config.write_format,
                "probabilities",
                model_id,
                part,
                target,
            )[0]
            for target, kind in target_types.items()
            if kind == "categorical"
        ),
    ]
    message = "prediction and probability outputs must be distinct"
    paths = unique_paths(paths, message)
    if reserved.intersection(paths):
        raise ValueError(message)
    reserved.update(paths)
    require_file_destinations(paths)
    for path in paths:
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        identity = (stat.st_dev, stat.st_ino)
        if identity in existing_files:
            raise ValueError("prediction and probability outputs must be distinct")
        existing_files.add(identity)


@beartype
def infer_embedding(
    config: "ResolvedInferenceConfig",
    inferer: "Inferer",
    model_id: str,
    dataset: Union[list[Any], Iterator[Any]],
    column_data_types: dict[str, torch.dtype],
    partition=(0, 1),
) -> None:
    """Write embeddings for each dataset chunk."""
    data_path = config.data_path
    if data_path is None:
        raise ValueError("data_path must be provided or resolved from metadata")
    for local_index, data in enumerate(dataset):
        data_id = partition[0] + local_index * partition[1]
        if not needs_part(config, model_id, data_id):
            continue
        prediction_length = inferer.prediction_length
        windowed = _windowed_inference_batch(config, data, column_data_types)
        if windowed.sequence_ids.numel() == 0:
            continue
        if isinstance(data, pl.DataFrame) and configured_window_stride(config) is None:
            embeddings = get_embeddings(
                config, inferer, data, column_data_types, windowed=windowed
            )
        else:
            embeddings = inferer.infer_embedding(
                {key: value.numpy() for key, value in windowed.inputs.items()},
                metadata={
                    key: value.numpy() for key, value in windowed.metadata.items()
                },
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
            base_positions_repeated = np.repeat(
                model_start_positions, prediction_length
            )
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
        sequence_ids_repeated = np.repeat(
            windowed.sequence_ids.numpy(),
            prediction_length,
        )
        subsequence_ids_repeated = np.repeat(
            windowed.subsequence_ids.numpy(),
            prediction_length,
        )
        window_offsets_repeated = np.repeat(
            windowed.window_start_offsets.numpy(),
            prediction_length,
        )
        embeddings = _apply_valid_prediction_mask(
            embeddings, valid_prediction_mask, "embeddings"
        )
        final_positions = _apply_valid_prediction_mask(
            final_positions, valid_prediction_mask, "itemPosition"
        )
        sequence_ids_repeated = _apply_valid_prediction_mask(
            sequence_ids_repeated, valid_prediction_mask, "sequenceId"
        )
        subsequence_ids_repeated = _apply_valid_prediction_mask(
            subsequence_ids_repeated, valid_prediction_mask, "subsequenceId"
        )
        window_offsets_repeated = _apply_valid_prediction_mask(
            window_offsets_repeated,
            valid_prediction_mask,
            "windowStartOffset",
        )

        embeddings_df = pl.DataFrame(
            {
                "sequenceId": sequence_ids_repeated,
                "subsequenceId": subsequence_ids_repeated,
                "windowStartOffset": window_offsets_repeated,
                "itemPosition": final_positions,
                **dict(
                    zip(
                        [str(v) for v in range(embeddings.shape[1])],
                        [embeddings[:, i] for i in range(embeddings.shape[1])],
                    )
                ),
            }
        )

        embeddings_path = inference_output_path(
            config.project_root,
            config.write_format,
            "embeddings",
            model_id,
            data_id,
            output_path=config.output_path,
            config=config,
        )
        logger.info(f"Writing embeddings to '{embeddings_path}'")
        write_data(
            embeddings_df,
            embeddings_path,
            config.write_format,
        )


@beartype
def infer_generative(
    config: "ResolvedInferenceConfig",
    inferer: "Inferer",
    model_id: str,
    dataset: Union[list[Any], Iterator[Any]],
    column_data_types: dict[str, torch.dtype],
    partition=(0, 1),
):
    """Write generative predictions/probabilities for each dataset chunk."""
    if config.rollout is not None:
        infer_numeric_rollout(config, inferer, model_id, dataset, column_data_types)
        return
    data_path = config.data_path
    if data_path is None:
        raise ValueError("data_path must be provided or resolved from metadata")
    for local_index, data in enumerate(dataset):
        data_id = partition[0] + local_index * partition[1]
        if not needs_part(config, model_id, data_id):
            continue
        if config.autoregressive_generation and isinstance(data, pl.DataFrame):
            data = _autoregressive_seed_dataframe(config, data)
        windowed = _windowed_inference_batch(config, data, column_data_types)
        if windowed.sequence_ids.numel() == 0:
            continue
        if config.autoregressive_generation and inferer.prediction_length != 1:
            raise ValueError(
                "prediction_length must be 1 for autoregressive inference, "
                f"got {inferer.prediction_length}"
            )

        total_steps = (
            config.generation_steps
            if config.autoregressive_generation and config.generation_steps is not None
            else 1
        )
        if (
            isinstance(data, pl.DataFrame)
            and total_steps == 1
            and not config.dataset_metadata.image_sources
            and config.dataset_metadata.preconditioning_image is None
            and configured_window_stride(config) is None
            and (not config.aligned_data_path or config.prediction_alignment_steps == 1)
        ):
            probs, preds = get_probs_preds_from_df(
                config,
                inferer,
                data,
                column_data_types,
            )
        else:
            probs, preds = get_probs_preds_from_dict(
                config,
                inferer,
                windowed.inputs,
                windowed.metadata,
                column_data_types,
                total_steps,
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

        sequence_ids_for_preds = np.repeat(
            windowed.sequence_ids.numpy(),
            output_count_per_window,
        )
        subsequence_ids_for_preds = np.repeat(
            windowed.subsequence_ids.numpy(),
            output_count_per_window,
        )
        window_offsets_for_preds = np.repeat(
            windowed.window_start_offsets.numpy(),
            output_count_per_window,
        )

        if inferer.decode_categories:
            for target_column, predictions in preds.items():
                if target_column in inferer.index_map:
                    preds[target_column] = np.array(
                        [inferer.index_map[target_column][i] for i in predictions.flat]
                    ).reshape(predictions.shape)

        for target_column, predictions in preds.items():
            if inferer.target_column_types.get(target_column) == "real":
                preds[target_column] = inferer.invert_normalization(
                    predictions, target_column
                )

        assert valid_prediction_mask is not None
        # A static head emits once per window. Only the last output row owns it.
        static_targets = set()
        for name, values in preds.items():
            if (
                output_count_per_window > 1
                and len(values) == windowed.sequence_ids.numel()
            ):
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

        sequence_ids_for_preds = _apply_valid_prediction_mask(
            sequence_ids_for_preds, valid_prediction_mask, "sequenceId"
        )
        subsequence_ids_for_preds = _apply_valid_prediction_mask(
            subsequence_ids_for_preds,
            valid_prediction_mask,
            "subsequenceId",
        )
        window_offsets_for_preds = _apply_valid_prediction_mask(
            window_offsets_for_preds,
            valid_prediction_mask,
            "windowStartOffset",
        )
        item_positions_for_preds = _apply_valid_prediction_mask(
            item_positions_for_preds, valid_prediction_mask, "itemPosition"
        )
        preds = _apply_valid_prediction_mask_to_dict(
            preds, valid_prediction_mask, "preds"
        )
        probs = _apply_valid_prediction_mask_to_dict(
            probs, valid_prediction_mask, "probs"
        )

        if config.output_probabilities:
            assert probs is not None

            for target_column in inferer.target_columns:
                if inferer.target_column_types[target_column] == "categorical":
                    probabilities_path = inference_output_path(
                        config.project_root,
                        config.write_format,
                        "probabilities",
                        model_id,
                        data_id,
                        target_column,
                        config=config,
                    )
                    logger.info(f"Writing probabilities to '{probabilities_path}'")
                    decoder_ids = inferer.target_decoder_ids.get(
                        target_column, range(probs[target_column].shape[-1])
                    )
                    labels = [inferer.index_map[target_column][i] for i in decoder_ids]
                    values = probs[target_column]
                    if values.ndim == 3:
                        layout = (
                            config.dataset_metadata.depth_layouts.layout_for_column(
                                target_column
                            )
                        )
                        if layout is None:
                            raise ValueError(
                                f"Depth probabilities require a layout for {target_column}"
                            )
                        labels = [
                            f"{label}[{i + layout.position_base}]"
                            for i in range(layout.max_depth_length)
                            for label in labels
                        ]
                        values = values.reshape(len(values), -1)
                    write_data(
                        probability_table(labels, values),
                        probabilities_path,
                        config.write_format,
                    )

        assert preds is not None
        coordinates = {"itemPosition": item_positions_for_preds}
        if (
            config.window_view.target_offset == 1
            and config.training_objective in {"causal", "final_value", "policy"}
            and inferer.prediction_length == 1
        ):
            coordinates = next_item_coordinates(item_positions_for_preds - 1)
        columns = {}
        static_present = None
        if static_targets:
            last_window_row = np.zeros_like(valid_prediction_mask)
            last_window_row[output_count_per_window - 1 :: output_count_per_window] = (
                True
            )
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
                preds[f"depth_occupancy:{layout_name}"].reshape(
                    -1, layout.max_depth_length
                )
                >= 0
            )
            values = preds[target].reshape(-1, layout.max_depth_length)
            for slot in range(layout.max_depth_length):
                position = slot + layout.position_base
                columns[f"{target}[{position}]"] = _nullable_prediction_column(
                    values[:, slot], occupied[:, slot]
                )
                columns[f"depth_occupancy:{layout_name}[{position}]"] = occupied[
                    :, slot
                ]
        predictions = pl.DataFrame(
            {
                "sequenceId": sequence_ids_for_preds,
                "subsequenceId": subsequence_ids_for_preds,
                "windowStartOffset": window_offsets_for_preds,
                **coordinates,
                **columns,
            }
        )

        predictions_path = inference_output_path(
            config.project_root,
            config.write_format,
            "predictions",
            model_id,
            data_id,
            output_path=config.output_path,
            config=config,
        )
        logger.info(f"Writing predictions to '{predictions_path}'")
        write_data(
            predictions,
            predictions_path,
            config.write_format,
        )


def infer_numeric_rollout(config, inferer, model_id, dataset, column_data_types):
    """Run the opt-in single-seed path through the shared forecast coordinator."""
    from sequifier.model.execution_schema import ExecutionSchema
    from sequifier.rollout.coordinator import collect_rollout
    from sequifier.rollout.factories import load_adapter
    from sequifier.rollout.preprocessing import FixedNumericPreprocessing

    rollout = config.rollout
    metadata = config.dataset_metadata
    columns = list(
        dict.fromkeys(
            config.input_columns + config.static_columns + config.target_columns
        )
    )
    from sequifier.rollout.seeds import (
        forecast_action_columns,
        forecast_coordinate_seed,
        forecast_window_seed,
        seed_origin,
    )

    codec = FixedNumericPreprocessing(
        columns,
        metadata.selected_columns_statistics,
        metadata.normalize_real_columns,
        {
            column: torch.empty((), dtype=column_data_types[column]).numpy().dtype
            for column in columns
        },
        incoming_columns=forecast_action_columns(config).values(),
    )

    if rollout.seed is not None:
        seed = forecast_coordinate_seed(config, dataset)
        origin = seed_origin(config, rollout.seed.sequenceId, rollout.seed.itemPosition)
    else:
        remaining = rollout.seed_window_index
        selected = None
        for data_id, data in enumerate(dataset):
            windowed = _windowed_inference_batch(config, data, column_data_types)
            count = windowed.sequence_ids.numel()
            if remaining >= count:
                remaining -= count
                continue
            selected = (data_id, windowed, remaining)
            break
        if selected is None:
            raise ValueError(
                f"rollout seed_window_index {rollout.seed_window_index} is outside the prepared dataset windows"
            )
        data_id, windowed, row = selected
        start = int(windowed.model_start_positions[row])
        sequence = int(windowed.sequence_ids[row])
        stop = start + config.window_view.context_length
        valid = int(windowed.metadata["attention_valid_mask"][row].sum())
        seed = forecast_window_seed(config, sequence, stop - valid, stop)
        origin = {
            **seed_origin(
                config, sequence, start + config.window_view.context_length - 1
            ),
            "data_id": data_id,
            "seed_window_index": rollout.seed_window_index,
            "sequence_id": sequence,
            "subsequence_id": int(windowed.subsequence_ids[row]),
            "model_start_position": start,
            "window_start_offset": int(windowed.window_start_offsets[row]),
        }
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
        predictions = inferer.infer_generative(
            inputs, masks, column_data_types=column_data_types, return_probs=False
        )
        decoded = {}
        for column in config.target_columns:
            value = np.asarray(predictions[column])
            if value.size != 1:
                raise ValueError(
                    f"rollout predictor must produce one scalar for {column!r}"
                )
            decoded[column] = float(codec.decode(column, value).reshape(-1)[0])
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
        journal=rollout_journal(),
        replay_predictor_rng=config.infer_with_dropout,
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
    from sequifier.trajectory.sequence_output import publish_inference_rollout

    publish_inference_rollout(trajectory, config)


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
def get_probs_preds_from_dict(
    config: Any,
    inferer: "Inferer",
    data: dict[str, torch.Tensor],
    metadata: dict[str, torch.Tensor],
    column_data_types: dict[str, torch.dtype],
    total_steps: int = 1,
) -> tuple[Optional[dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """Infer PT predictions, flattened sample-major across autoregressive steps."""

    if not isinstance(total_steps, int) or total_steps < 1:
        raise ValueError("generation budget must be a positive integer")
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
        if config.output_probabilities:
            probs_for_step = inferer.infer_generative(
                X,
                metadata_for_step,
                column_data_types=column_data_types,
                return_probs=True,
            )
            preds_for_step = inferer.infer_generative(
                None, metadata_for_step, probs_for_step
            )
            probability_steps.append(probs_for_step)
        else:
            probs_for_step = None
            preds_for_step = inferer.infer_generative(
                X,
                metadata_for_step,
                column_data_types=column_data_types,
                return_probs=False,
            )
        prediction_steps.append(preds_for_step)
        if i + 1 == total_steps:
            break

        next_metadata = metadata_for_step.copy()
        next_values = {
            col: preds_for_step[col]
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


@beartype
def get_embeddings(
    config: Any,
    inferer: "Inferer",
    data: pl.DataFrame,
    column_data_types: dict[str, torch.dtype],
    windowed: Optional[WindowedInferenceBatch] = None,
) -> np.ndarray:
    """Infer embeddings from a Polars chunk, reusing prepared windows when supplied."""
    if windowed is None:
        windowed = _windowed_inference_batch_from_dataframe(
            config,
            data,
            column_data_types,
        )
    embeddings = inferer.infer_embedding(
        {key: value.numpy() for key, value in windowed.inputs.items()},
        metadata={key: value.numpy() for key, value in windowed.metadata.items()},
        column_data_types=column_data_types,
    )

    return embeddings


@beartype
def get_probs_preds_from_df(
    config: Any,
    inferer: "Inferer",
    data: pl.DataFrame,
    column_data_types: dict[str, torch.dtype],
) -> tuple[Optional[dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """Infer non-autoregressive predictions from a Polars chunk."""
    windowed = _windowed_inference_batch_from_dataframe(
        config,
        data,
        column_data_types,
    )
    X = {key: value.numpy() for key, value in windowed.inputs.items()}
    metadata_np = {key: value.numpy() for key, value in windowed.metadata.items()}

    if config.output_probabilities:
        probs = inferer.infer_generative(
            X, metadata_np, column_data_types=column_data_types, return_probs=True
        )
        preds = inferer.infer_generative(None, metadata_np, probs)
    else:
        probs = None
        preds = inferer.infer_generative(
            X, metadata_np, column_data_types=column_data_types
        )

    return (probs, preds)


@beartype
def verify_variable_order(data: pl.DataFrame) -> None:
    """Require sequenceId order and in-sequence subsequenceId order."""
    is_globally_sorted = data.select(
        (pl.col("sequenceId").diff().fill_null(0) >= 0).all()
    ).item()
    if not is_globally_sorted:
        raise ValueError(
            "sequenceId must be in ascending order for autoregressive inference"
        )

    is_group_sorted = (
        data.select(
            (pl.col("subsequenceId").diff().fill_null(0) >= 0)
            .all()
            .over("sequenceId")
            .alias("is_sorted")
        )
        .get_column("is_sorted")
        .all()
    )

    if not is_group_sorted:
        raise ValueError("subsequenceId must be sorted within sequenceId groups")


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


class Inferer:
    """Inference runtime for PT/ONNX sequifier models."""

    execution_schema: "ExecutionSchema | None" = None
    history_session: onnxruntime.InferenceSession | None = None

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
        )
        self.device = config.device
        self.sample_from_distribution_columns = config.sample_from_distribution_columns
        self.prediction_length = config.prediction_length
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
        is_log_probabilities: bool,
        target_column: Optional[str] = None,
    ) -> np.ndarray:
        """Remove the input-only BERT mask class and renormalize rows."""
        if self.training_objective != "bert":
            return values

        decoder_ids = self.target_decoder_ids.get(
            target_column or "", list(range(values.shape[-1]))
        )
        if SPECIAL_TOKEN_IDS.mask not in decoder_ids:
            return values
        mask_id = decoder_ids.index(SPECIAL_TOKEN_IDS.mask)

        adjusted = np.array(values, copy=True)
        if is_log_probabilities:
            adjusted[..., mask_id] = -np.inf
            row_max = np.max(adjusted, axis=-1, keepdims=True)
            if not np.isfinite(row_max).all():
                raise ValueError(
                    "BERT categorical outputs contain no generatable classes."
                )
            log_normalizers = row_max + np.log(
                np.exp(adjusted - row_max).sum(axis=-1, keepdims=True)
            )
            return adjusted - log_normalizers

        adjusted[..., mask_id] = 0.0
        row_sums = adjusted.sum(axis=-1, keepdims=True)
        if not np.isfinite(row_sums).all() or np.any(row_sums <= 0):
            raise ValueError(
                "BERT categorical probabilities contain no generatable classes."
            )
        return adjusted / row_sums

    @beartype
    def infer_embedding(
        self,
        x: dict[str, np.ndarray],
        metadata: dict[str, np.ndarray],
        column_data_types: dict[str, torch.dtype],
    ) -> np.ndarray:
        """Return embeddings for a feature-array batch."""
        assert x is not None
        size = x[list(x.keys())[0]].shape[0]
        embedding = self.adjust_and_infer_embedding(
            x, size, metadata, column_data_types
        )

        return embedding

    @beartype
    def infer_generative(
        self,
        x: Optional[dict[str, np.ndarray]],
        metadata: dict[str, np.ndarray],
        probs: Optional[dict[str, np.ndarray]] = None,
        return_probs: bool = False,
        column_data_types: Optional[dict[str, torch.dtype]] = None,
    ) -> dict[str, np.ndarray]:
        """Return target probabilities or decoded predictions."""
        if probs is None or (
            x is not None and len(set(x.keys()).difference(set(probs.keys()))) > 0
        ):  # type: ignore
            assert x is not None
            size = x[list(x.keys())[0]].shape[0]
            if (
                probs is not None
                and len(set(x.keys()).difference(set(probs.keys()))) > 0
            ):  # type: ignore
                assert x is not None
                warnings.warn(
                    f"Not all keys in x are in probs - {x.keys() = } != {probs.keys() = }. Full inference is executed."
                )

            outs = self.adjust_and_infer_generative(
                x, size, metadata, column_data_types or {}
            )

            for target_column, target_outs in outs.items():
                if np.any(target_outs == np.inf):
                    raise ValueError(
                        f"Inference resulted in infinite values: {target_outs}"
                    )

            if return_probs:
                preds = {
                    target_column: outputs
                    for target_column, outputs in outs.items()
                    if self.target_column_types.get(target_column) != "categorical"
                }
                logits = {
                    target_column: self._exclude_mask_token(
                        outputs,
                        is_log_probabilities=True,
                        target_column=target_column,
                    )
                    for target_column, outputs in outs.items()
                    if self.target_column_types.get(target_column) == "categorical"
                }
                return {**preds, **normalize(logits)}
        else:
            outs = dict(probs)

        for target_column in self.target_columns:
            if self.target_column_types[target_column] == "categorical":
                outs[target_column] = self._exclude_mask_token(
                    outs[target_column],
                    is_log_probabilities=probs is None,
                    target_column=target_column,
                )
                if (
                    self.sample_from_distribution_columns is None
                    or target_column not in self.sample_from_distribution_columns
                ):
                    outs[target_column] = outs[target_column].argmax(-1)
                else:
                    outs[target_column] = sample_with_cumsum(
                        outs[target_column].reshape(-1, outs[target_column].shape[-1]),
                        is_log_probs=(probs is None),
                    ).reshape(outs[target_column].shape[:-1])
                if target_column in self.target_decoder_ids:
                    outs[target_column] = np.asarray(
                        self.target_decoder_ids[target_column]
                    )[outs[target_column]]

        return outs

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
                size,
                self.target_columns,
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
        return session.run([HISTORY_MEMORY], self._onnx_inputs(session, x, metadata))[0]

    @beartype
    def prepare_inference_batches(
        self, x: dict[str, np.ndarray]
    ) -> list[dict[str, np.ndarray]]:
        """Split feature arrays into backend-sized batches."""
        if not x:
            return []
        size = next(iter(x.values())).shape[0]
        if any(value.shape[0] != size for value in x.values()):
            raise ValueError("Inference arrays disagree on batch size")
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
def normalize(outs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Softmax logits by target column."""
    shifted_values = {
        target_column: target_values - np.max(target_values, axis=-1, keepdims=True)
        for target_column, target_values in outs.items()
    }
    exp_values = {
        target_column: np.exp(target_values)
        for target_column, target_values in shifted_values.items()
    }
    probs = {
        target_column: target_values / np.sum(target_values, axis=-1, keepdims=True)
        for target_column, target_values in exp_values.items()
    }
    return probs


@beartype
def sample_with_cumsum(probs: np.ndarray, is_log_probs: bool = True) -> np.ndarray:
    """Sample class indices from log-probabilities or probabilities."""
    if is_log_probs:
        sampling_probs = np.exp(probs)
    else:
        sampling_probs = probs

    if not np.isfinite(sampling_probs).all():
        raise ValueError("Sampling probabilities must be finite.")
    if np.any(sampling_probs < 0):
        raise ValueError("Sampling probabilities must be non-negative.")

    row_sums = sampling_probs.sum(axis=1)
    if not np.allclose(row_sums, 1.0):
        raise ValueError("Sampling probabilities must sum to 1.0 for each row.")

    cumulative_probs = np.cumsum(sampling_probs, axis=1)
    cumulative_probs[:, -1] = 1.0
    random_threshold = np.random.rand(cumulative_probs.shape[0], 1)
    random_threshold = np.repeat(random_threshold, probs.shape[1], axis=1)
    return (random_threshold < cumulative_probs).argmax(axis=1)
