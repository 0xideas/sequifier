import json
import math
import multiprocessing
import os
import re
import shutil
import subprocess
from bisect import bisect_left
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Optional, Union, cast

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch
from loguru import logger

from sequifier.artifacts.dependencies import DependencyManifest
from sequifier.config.column_names import (
    ARRIVAL_AUXILIARY_COLUMNS,
    INCOMING_ACTION_PRESENT,
    OBSERVATION_MASK,
    validate_parameter_columns,
)
from sequifier.config.discretization import DiscretizationRule
from sequifier.config.metadata import (
    dataset_tensor_kind,
    dataset_tensor_version,
    load_dataset_metadata,
)
from sequifier.config.preprocess_config import (
    PreprocessorModel,
    preprocessing_request,
    resolve_preprocessing_request,
)
from sequifier.diagnostics import InputError, brief, field_diff
from sequifier.helpers import (
    FLOAT_TYPE_ORDER,
    PANDAS_TO_TORCH_TYPES,
    StoredWindowLayout,
)
from sequifier.helpers import _highest_ranked_type as _highest_ranked_type
from sequifier.helpers import _resolve_integer_sequence_type
from sequifier.helpers import (
    _smallest_float_covering_integer_range as _smallest_float_covering_integer_range,
)
from sequifier.helpers import (
    canonicalize_polars_dtype_name,
    is_float_dtype_name,
    is_integer_dtype_name,
    read_data,
    resolve_unified_polars_numeric_dtype,
)
from sequifier.io.feature_fitting import (
    FeatureStatistics,
    FittedColumns,
    FittingRules,
    cast_input_columns,
    configured_column_types,
    csv_label_schema,
    encoded_real_actions,
    load_precomputed_id_maps,
    mask_expression,
    normalize_cardinality_config,
    precomputed_map_paths,
    preserve_executed_actions,
    validate_cardinality_columns,
    validate_cardinality_values,
    validate_declared_column_roles,
)
from sequifier.io.images import media_files
from sequifier.io.media_preparation import MediaBinding, prepare_media
from sequifier.io.preprocess_pool import (
    create_preprocess_pool as _create_preprocess_pool,
)
from sequifier.io.preprocess_pool import ordered_worker_results
from sequifier.io.preprocessing_workspace import WORKSPACE_DIR
from sequifier.io.pt_payload import StoredTensorBatch, load_pt_payload, save_pt_payload
from sequifier.io.sample_order import (
    CURRICULUM_COLUMN_PREFIX,
    curriculum_columns,
    curriculum_storage_column,
    curriculum_storage_columns,
    source_curriculum_column,
)
from sequifier.io.window_placement import (
    SPLIT_VALUE_COLUMN,
    CutoffSplit,
    SplitWindowPlan,
    cutoff_intervals,
)
from sequifier.special_tokens import SPECIAL_TOKEN_IDS
from sequifier.typechecking import beartype

INPUT_METADATA_COLUMNS = ("sequenceId", "itemPosition")
MAX_WINDOW_BUFFER_BYTES = 256 * 1024 * 1024

INTEGER_TYPE_ORDER = (
    "Int8",
    "UInt8",
    "Int16",
    "UInt16",
    "Int32",
    "UInt32",
    "Int64",
    "UInt64",
)

INT64_INFO = np.iinfo(np.int64)


@dataclass(frozen=True)
class SequenceWindows:
    """Dense windows and metadata extracted from one sequence split."""

    sequence_id: int
    subsequence_ids: np.ndarray
    start_item_positions: np.ndarray
    left_pad_lengths: np.ndarray
    split_start_item_positions: np.ndarray
    split_end_item_positions: np.ndarray
    values: dict[str, np.ndarray]
    curriculum_columns: tuple[str, ...] = ()
    sample_positions: Optional[np.ndarray] = None

    @property
    def n_samples(self) -> int:
        """Number of extracted windows."""
        return len(self.subsequence_ids)


@dataclass(frozen=True)
class BatchArrays:
    """Columnar NumPy views for one ordered worker batch."""

    sequence_ids: np.ndarray
    item_positions: np.ndarray
    values: dict[str, np.ndarray]
    curriculum_values: dict[str, np.ndarray]
    split_values: Optional[np.ndarray]
    run_starts: np.ndarray
    run_stops: np.ndarray

    def ranges(self, start, stop, plan, assignments):
        sequence = int(self.sequence_ids[start])
        assigned = assignments[sequence] if assignments is not None else None
        bounds = None
        if plan.cutoff:
            if self.split_values is None:
                raise ValueError("value_cutoff splitting requires split values")
            bounds = cutoff_intervals(
                self.split_values[start:stop], plan.cutoff.thresholds
            )
        first = int(self.item_positions[start])
        return plan.ranges(first, stop - start, assigned=assigned, bounds=bounds)

    def curriculum(self, start, stop):
        return {
            name: values[start:stop] for name, values in self.curriculum_values.items()
        }


def _sequence_windows_nbytes(windows: SequenceWindows) -> int:
    arrays = [
        windows.subsequence_ids,
        windows.start_item_positions,
        windows.left_pad_lengths,
        *windows.values.values(),
    ]
    arrays.extend(
        (windows.split_start_item_positions, windows.split_end_item_positions)
    )
    if windows.sample_positions is not None:
        arrays.append(windows.sample_positions)
    return sum(array.nbytes for array in arrays)


def _is_temporal_dtype_name(dtype_name: str) -> bool:
    return dtype_name.startswith(("Date", "Datetime", "Time", "Duration"))


def _frozen_output_types(config, stored, *, indexed):
    """Apply width overrides consistently to temporal and static window features."""
    types = stored.copy()
    for name, dtype in (config.column_data_types or {}).items():
        original = stored.get(name)
        if dtype == original:
            continue
        if indexed:
            raise InputError("Indexed output types must match the original metadata")
        if original is None:
            # Auxiliary fields, such as a cutoff column, have no fitted feature.
            continue
        if config.depth_layouts:
            raise InputError(
                "Configured output types differ from reused metadata. "
                f"{name}: configured {dtype}, stored {original}"
            )
        if (
            _is_temporal_dtype_name(original)
            or _is_temporal_dtype_name(dtype)
            or is_integer_dtype_name(dtype) != is_integer_dtype_name(original)
        ):
            raise InputError(
                f"{name}: changing {original} to {dtype} would change the "
                "feature role in frozen metadata"
            )
        types[name] = dtype
    return types


def _torch_dtype_for_column(dtype_name: str) -> torch.dtype:
    if _is_temporal_dtype_name(dtype_name):
        return torch.int64
    return PANDAS_TO_TORCH_TYPES[dtype_name]


@beartype
def _resolve_unified_parquet_type(column_data_types: dict[str, str]) -> Any:
    normalized = {
        column: "Int64"
        if _is_temporal_dtype_name(dtype)
        else canonicalize_polars_dtype_name(dtype)
        for column, dtype in column_data_types.items()
    }
    resolved = resolve_unified_polars_numeric_dtype(normalized)
    types = set(normalized.values())
    floats = [dtype for dtype in types if is_float_dtype_name(dtype)]
    if not floats:
        if len(types) > 1:
            logger.warning(
                "Multiple integer column_data_types were specified for Parquet output; "
                "using a unified integer schema."
            )
    else:
        requested = max(floats, key=FLOAT_TYPE_ORDER.index)
        if len(types) > 1:
            logger.warning(
                "Multiple column_data_types were specified for Parquet output; "
                f"using unified sequence dtype {requested}."
            )
        if str(resolved) != requested:
            logger.warning(
                "An integer column_type has a range exceeding "
                f"{requested}; upgrading unified Parquet sequence dtype to {resolved}."
            )
    return resolved


@beartype
def _resolve_pt_extraction_type(column_data_types: dict[str, str]) -> Any:
    normalized_types = [
        (
            "Int64"
            if _is_temporal_dtype_name(type_)
            else canonicalize_polars_dtype_name(type_)
        )
        for type_ in column_data_types.values()
    ]
    if any(is_float_dtype_name(type_) for type_ in normalized_types):
        return pl.Float64
    return _resolve_integer_sequence_type(normalized_types)


@beartype
def preprocess(
    args: Any, args_config: dict[str, Any], *, preview: bool = False, lineage=None
) -> None:
    """Load preprocessing config and run preprocessing."""
    from sequifier.planning.preprocessing import reconcile

    config_path = args.config_path or "configs/preprocess.yaml"
    from sequifier.config.command_ownership import bind_request_seed

    config_files = []
    request = preprocessing_request(config_path, args_config, input_paths=config_files)
    config = resolve_preprocessing_request(bind_request_seed(request, 0), config_path)
    reconcile(
        config,
        _execute_preprocessing,
        preview=preview,
        authored=request,
        config_path=config_path,
        config_files=config_files,
        lineage=lineage,
    )


def _execute_preprocessing(config):
    from sequifier.config.preprocess_config import (
        ExportMetadataConfig,
        PrepareInferenceConfig,
    )
    from sequifier.config.sequence_import_config import (
        PreparePolicyConfig,
        SequenceImportConfig,
    )

    if isinstance(config, ExportMetadataConfig):
        from sequifier.io.prepare_inference import write_policy_metadata

        write_policy_metadata(config)
    elif isinstance(config, PrepareInferenceConfig):
        from sequifier.io.prepare_inference import build_inference_dataset

        build_inference_dataset(config)
    elif isinstance(config, PreparePolicyConfig):
        from sequifier.io.prepare_policy import build_policy_dataset

        build_policy_dataset(config)
    elif isinstance(config, SequenceImportConfig):
        from sequifier.trajectory.export import build_import

        build_import(config)
    else:
        Preprocessor(config)._build()
    logger.info("--- Preprocessing Complete ---")


def _folder_input_files(data_path, read_format, excluded=()):
    """Select the reader's format recursively in deterministic traversal order."""
    directory = Path(data_path)
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing input directory: {directory}")
    excluded = {Path(p).resolve() for p in excluded if p is not None}
    file_paths = []
    for root, directories, files in os.walk(directory):
        parent = Path(root)
        directories[:] = sorted(
            name
            for name in directories
            if name
            not in {
                WORKSPACE_DIR,
                ".sequifier",
            }
            and not name.startswith(f"{WORKSPACE_DIR}-")
            and (parent / name).resolve() not in excluded
        )
        for name in sorted(files):
            path = parent / name
            if (
                name.endswith("." + read_format)
                and path.is_file()
                and path.resolve() not in excluded
            ):
                file_paths.append(str(path))
    if not file_paths:
        raise ValueError(f"No {read_format!r} files found under {data_path!r}.")
    return file_paths


def _input_column_names(path: str, read_format: str) -> list[str]:
    if read_format == "parquet":
        return pq.read_schema(path).names
    return pl.scan_csv(path).collect_schema().names()


@beartype
def _input_has_sample_positions(
    file_paths: list[str],
    read_format: str,
    curriculum_column: Optional[Union[str, list[str]]],
) -> bool:
    """Require a configured curriculum column in every input file."""
    configured_columns = curriculum_columns(curriculum_column)
    if not configured_columns:
        return False
    presence = []
    for path in file_paths:
        columns = _input_column_names(path, read_format)
        presence.append(all(column in columns for column in configured_columns))
    if any(presence) and not all(presence):
        raise ValueError(
            f"{curriculum_column} must be present in every input file or none"
        )
    return bool(presence and presence[0])


@beartype
def _audit_folder_file(
    job: tuple[str, str, Optional[int], CutoffSplit | None],
) -> tuple[int, dict[int, list[int]], Optional[list[int]]]:
    path, read_format, remaining_rows, cutoff = job
    cutoff_counts = None
    columns: list[str] = list(INPUT_METADATA_COLUMNS)
    if cutoff is not None:
        columns.append(cutoff.column)
    coordinates = read_data(path, read_format, columns=_deduplicate_columns(columns))
    if remaining_rows is not None:
        coordinates = coordinates.slice(0, remaining_rows)
    if cutoff is not None:
        cutoff_counts = cutoff.counts(cutoff.normalize(coordinates, path))
    coordinates = _validate_sequence_coordinates(
        coordinates.select(list(INPUT_METADATA_COLUMNS)), path
    )
    summaries: dict[int, list[int]] = {}
    starts, stops = _sequence_run_bounds(coordinates)
    sequence_ids = coordinates.get_column("sequenceId").to_numpy()
    item_positions = coordinates.get_column("itemPosition").to_numpy()
    for run_start, run_stop in zip(starts, stops):
        start, stop = int(run_start), int(run_stop)
        summaries[int(sequence_ids[start])] = [
            int(item_positions[start]),
            int(item_positions[stop - 1]),
            stop - start,
            1,
        ]
    return coordinates.height, summaries, cutoff_counts


def _merge_folder_summaries(
    summaries: dict[int, list[int]], file_summaries: dict[int, list[int]]
) -> None:
    for sequence_id, (minimum, maximum, count, fragments) in file_summaries.items():
        previous = summaries.get(sequence_id)
        if previous is None:
            summaries[sequence_id] = [minimum, maximum, count, fragments]
        else:
            previous[0] = min(previous[0], minimum)
            previous[1] = max(previous[1], maximum)
            previous[2] += count
            previous[3] += fragments


def _validate_folder_summaries(summaries: dict[int, list[int]]) -> None:
    for sequence_id, (minimum, maximum, count, _) in summaries.items():
        if maximum - minimum + 1 != count:
            raise ValueError(
                "itemPosition must increase by one within each sequence across "
                f"folder files; sequenceId={sequence_id}, range=[{minimum}, "
                f"{maximum}], rows={count}."
            )


def _audit_folder_sequence_summaries(
    file_paths: list[str],
    read_format: str,
    max_rows: Optional[int],
    cutoff: CutoffSplit | None = None,
    num_workers: int = 1,
) -> tuple[list[str], dict[int, list[int]], Optional[list[int]]]:
    """Return selected folder files and global sequence coordinate summaries."""
    summaries: dict[int, list[int]] = {}
    selected_file_paths = []
    rows_read = 0
    cutoff_counts = [0] * (len(cutoff.thresholds) + 1) if cutoff is not None else None
    if max_rows is None and num_workers > 1 and len(file_paths) > 1:
        jobs = [(path, read_format, None, cutoff) for path in file_paths]
        with _create_preprocess_pool(min(num_workers, len(jobs))) as pool:
            results = pool.map(_audit_folder_file, jobs)
        files_and_results = zip(file_paths, results)
    else:
        results = []
        for path in file_paths:
            remaining_rows = None if max_rows is None else max_rows - rows_read
            if remaining_rows is not None and remaining_rows <= 0:
                break
            result = _audit_folder_file((path, read_format, remaining_rows, cutoff))
            results.append(result)
            rows_read += result[0]
        files_and_results = zip(file_paths, results)
    for path, (_, file_summaries, file_cutoff_counts) in files_and_results:
        selected_file_paths.append(path)
        _merge_folder_summaries(summaries, file_summaries)
        if cutoff_counts is not None and file_cutoff_counts is not None:
            cutoff_counts = [
                count + additional
                for count, additional in zip(cutoff_counts, file_cutoff_counts)
            ]
    _validate_folder_summaries(summaries)
    return selected_file_paths, summaries, cutoff_counts


@dataclass(frozen=True)
class _FolderMetadataJob:
    path: str
    read_format: str
    selected_columns: Optional[list[str]]
    row_limit: Optional[int]
    mask_column: Optional[str]
    curriculum_column: Optional[Union[str, list[str]]]
    plan: SplitWindowPlan
    column_data_types: Optional[dict[str, str]]
    rules: FittingRules
    normalize_on_all_data: bool
    sequence_split_assignments: Optional[dict[int, int]]
    sequence_summaries: Optional[dict[int, list[int]]]


@dataclass
class _FolderMetadataResult:
    rows: int
    data_columns: list[str]
    source_col_types: dict[str, str]
    has_sample_positions: bool
    sequence_summaries: dict[int, list[int]]
    cutoff_counts: Optional[list[int]]
    features: FeatureStatistics


@dataclass(frozen=True)
class WindowWritePlan:
    config: PreprocessorModel
    name: str
    split_paths: list[str]
    target_dir: str
    schema: dict
    windows: SplitWindowPlan
    columns: list[str]
    col_types: dict[str, str]
    assignments: dict[int, int] | None

    @property
    def intermediate_paths(self):
        return [insert_top_folder(path, self.target_dir) for path in self.split_paths]

    def named(self, name):
        paths = [
            str(Path(path).with_name(Path(path).name.replace(self.name, name, 1)))
            for path in self.split_paths
        ]
        return replace(self, name=name, split_paths=paths)


@dataclass(frozen=True)
class _FolderFit:
    files: list[str]
    features: FittedColumns
    sequence_summaries: dict[int, list[int]]
    cutoff_counts: list[int] | None


@dataclass(frozen=True)
class _FolderReader:
    """Apply the same projection and fitted transforms in every folder worker."""

    config: PreprocessorModel
    features: FittedColumns
    selected_columns: list[str] | None
    auxiliary_columns: list[str]
    recorded_inputs: set[str]
    csv_schema: dict
    cutoff: CutoffSplit | None
    normalize: bool
    cardinality: dict

    def read(self, paths, *, sort_rows):
        config = self.config
        expected = [*self.features.data_columns, *self.auxiliary_columns]
        remaining = config.max_rows
        for path in paths:
            if remaining is not None and remaining <= 0:
                break
            data = _load_and_preprocess_data(
                path,
                config.read_format,
                self.selected_columns,
                remaining,
                config.mask_column,
                config.curriculum_column,
                sort_rows=sort_rows,
                cutoff=self.cutoff,
                passthrough=self.auxiliary_columns,
                nullable_actions=self.recorded_inputs,
                csv_schema=self.csv_schema,
            )
            if remaining is not None:
                remaining -= data.height
            columns = _get_data_columns(data, config.mask_column)
            if set(columns) != set(expected):
                raise InputError(
                    f"Schema mismatch in file {path!r}. {field_diff(expected, columns)}"
                )
            data = self.features.transform(
                data,
                self.normalize,
                self.cardinality,
                config.mask_column,
                input_types=config.column_data_types,
                incoming_actions=self.recorded_inputs,
                retain_mask=True,
            )
            yield path, data


def _spans_files(summaries: dict[int, list[int]]) -> bool:
    return any(summary[3] > 1 for summary in summaries.values())


def _fit_folder_metadata_file(job: _FolderMetadataJob) -> _FolderMetadataResult:
    data = _load_and_preprocess_data(
        job.path,
        job.read_format,
        job.selected_columns,
        job.row_limit,
        job.mask_column,
        job.curriculum_column,
        False,
        job.plan.cutoff,
    )
    file_summaries: dict[int, list[int]] = {}
    for sequence_id, minimum, maximum, count in (
        data.group_by("sequenceId")
        .agg(
            pl.col("itemPosition").min().alias("__minimum"),
            pl.col("itemPosition").max().alias("__maximum"),
            pl.len().alias("__count"),
        )
        .iter_rows()
    ):
        file_summaries[int(sequence_id)] = [int(minimum), int(maximum), int(count), 1]
    cutoff_counts = job.plan.cutoff.counts(data) if job.plan.cutoff else None
    data_columns = _get_data_columns(data, job.mask_column)
    validate_declared_column_roles(data_columns, job.rules.categorical, job.rules.real)
    configured_col_types = configured_column_types(job.column_data_types, data_columns)
    data = cast_input_columns(
        data, data_columns, configured_col_types, job.rules.discretization
    )
    source_col_types = {col: str(data.schema[col]) for col in data_columns}
    validate_cardinality_columns(
        job.rules.cardinality, data_columns, job.rules.precomputed
    )
    validate_cardinality_values(data, job.rules.cardinality)
    fitting_data = (
        data
        if job.normalize_on_all_data
        else _fit_data_for_split_zero(
            data,
            job.plan,
            job.sequence_split_assignments,
            job.sequence_summaries or file_summaries,
        )
    )
    features = FeatureStatistics()
    features.observe(fitting_data, data_columns, job.rules, mask_column=job.mask_column)
    return _FolderMetadataResult(
        data.height,
        data_columns,
        source_col_types,
        bool(curriculum_storage_columns(data.columns)),
        file_summaries,
        cutoff_counts,
        features,
    )


@beartype
def _fit_data_for_split_zero(
    data: pl.DataFrame,
    plan: SplitWindowPlan,
    assignments: dict[int, int] | None,
    sequence_summaries: dict[int, list[int]] | None = None,
) -> pl.DataFrame:
    """Select training rows, using whole-sequence lengths across file boundaries."""
    if plan.cutoff:
        return data.filter(pl.col(SPLIT_VALUE_COLUMN) < plan.cutoff.thresholds[0])
    if assignments is not None:
        training_ids = [
            sid for sid in data["sequenceId"].unique() if assignments[sid] == 0
        ]
        return data.filter(pl.col("sequenceId").is_in(training_ids))

    if sequence_summaries is not None:
        training_limits = pl.DataFrame(
            {
                "sequenceId": list(sequence_summaries),
                "__fit_stop": [
                    summary[0] + plan.training_length(summary[2])
                    for summary in sequence_summaries.values()
                ],
            }
        )
        return (
            data.join(training_limits, on="sequenceId", how="left")
            .filter(pl.col("itemPosition") < pl.col("__fit_stop"))
            .drop("__fit_stop")
        )

    starts, stops = _sequence_run_bounds(data)
    training_slices = []
    for start, stop in zip(starts, stops):
        end = plan.training_length(int(stop - start))
        if end:
            training_slices.append(data.slice(int(start), end))
    return pl.concat(training_slices) if training_slices else data.head(0)


class Preprocessor:
    """Stateful preprocessing pipeline for single-file or folder inputs."""

    def __init__(self, config: PreprocessorModel, *, input_files=None):
        self._input_files = input_files
        self.config = config
        self.data_name_root = Path(config.preprocessing_data_path).stem
        self.target_dir = f"{self.data_name_root}-temp"
        self.sequence_identities = {}
        self.sequence_dependencies = DependencyManifest(config.project_root)
        self.sequence_manifest_path = None
        self.arrivals: pl.LazyFrame | None = None
        self.arrival_manifest: dict | None = None
        self.sequence_table_provenance: dict[str, Any] = {}
        self.external_static_source = None
        self.static_cardinality = {}
        self.static_discretization = {}

    def run(self) -> None:
        from sequifier.planning.preprocessing import reconcile

        reconcile(self.config, _execute_preprocessing, preview=False)

    def _read_frozen_metadata(self):
        if self.config.metadata_config_path is None:
            return None
        path = Path(self.config.project_root) / self.config.metadata_config_path
        return load_dataset_metadata(str(path))

    def prepare_prediction(self, writer, provenance, metadata):
        from sequifier.io.preprocessing_output import IndexedOutput

        frozen = metadata.model_dump()
        assert self.config.selected_columns is not None
        temporal = set(self.config.selected_columns) - {
            self.config.time_alignment_column
        }
        columns = temporal.union(frozen.get("static_columns", ()))
        for key in ("column_data_types", "cardinality_config", "discretization_config"):
            frozen[key] = {
                name: value
                for name, value in frozen.get(key, {}).items()
                if name in columns
            }
        frozen["depth_layouts"] = metadata.depth_layouts.relevant_layouts(
            temporal
        ).model_dump()
        self.sequence_table_provenance = provenance
        self._process(IndexedOutput(self, writer, prediction=True), frozen)

    def _build(self) -> None:
        if (
            self.config.storage == "windows"
            and self.config.write_format == "csv"
            and shutil.which("csvstack") is None
        ):
            raise InputError(
                "CSV window output requires csvstack on PATH. "
                "Install the sequifier[csv] extra in the active environment."
            )
        frozen = self._read_frozen_metadata()
        if frozen is not None:
            mask = frozen.resolve_mask_column(self.config.mask_column)
            if mask != self.config.mask_column:
                self.config = PreprocessorModel.model_validate(
                    self.config.model_copy(update={"mask_column": mask})
                )
        if (
            self.config.read_format == "sequence"
            or Path(self.config.preprocessing_data_path).suffix.lower() == ".json"
        ) and Path(self.config.preprocessing_data_path).is_file():
            from sequifier.trajectory.sequence_output import supervised_manifest_input

            with supervised_manifest_input(
                self.config.preprocessing_data_path,
                dependencies=self.sequence_dependencies,
                mask_column=self.config.mask_column,
                split_column=self.config.split_column,
                curriculum_columns=curriculum_columns(self.config.curriculum_column),
            ) as (
                table,
                manifest,
                static_path,
            ):
                from sequifier.io.preprocessing_workspace import window_data_name

                arrivals = cast(pl.LazyFrame, table)
                columns = self.config.selected_columns
                if columns is None:
                    feedback_columns = [
                        *manifest["action_columns"].values(),
                        INCOMING_ACTION_PRESENT,
                    ]
                    columns = [
                        *manifest["observation_columns"],
                        *(
                            name
                            for name in feedback_columns
                            if name not in self.config.indexed_passthrough
                            and (frozen is None or name in frozen.column_data_types)
                        ),
                    ]
                passthrough = self.config.indexed_passthrough
                if self.config.storage == "indexed":
                    schema = arrivals.collect_schema()
                    executed = {
                        name: column
                        for name, column in manifest["action_columns"].items()
                        if column in columns and schema[column].is_float()
                    }
                    arrivals = preserve_executed_actions(arrivals, executed)
                    available = arrivals.collect_schema()
                    passthrough = list(
                        dict.fromkeys(
                            [
                                *passthrough,
                                *(
                                    name
                                    for name in (
                                        *manifest["action_columns"].values(),
                                        INCOMING_ACTION_PRESENT,
                                        *ARRIVAL_AUXILIARY_COLUMNS,
                                    )
                                    if name in available
                                    and name not in columns
                                    and name != "__collection"
                                    and name not in manifest["empty_outcomes"]
                                ),
                            ]
                        )
                    )
                config = self.config.model_copy(
                    update={
                        "read_format": "parquet",
                        "mask_column": self.config.mask_column
                        or manifest.get("mask_column"),
                        "selected_columns": columns,
                        "indexed_passthrough": passthrough,
                    }
                )
                if static_path and not config.static_data_path:
                    config.static_data_path = str(static_path)
                run = Preprocessor(config)
                run.arrivals = arrivals
                run.arrival_manifest = manifest
                run.data_name_root = window_data_name(
                    self.config.preprocessing_data_path
                )
                run.target_dir = f"{run.data_name_root}-temp"
                run.sequence_table_provenance = {
                    **manifest.get("provenance", {}),
                    "action_columns": manifest["action_columns"],
                }
                run.external_static_source = self.config.static_data_path
                run.sequence_dependencies = self.sequence_dependencies
                if run.external_static_source:
                    run.sequence_dependencies.add(run.external_static_source)
                run.sequence_manifest_path = Path(
                    self.config.preprocessing_data_path
                ).absolute()
                run._run_table(self.config, frozen)
            return
        self._run_table(self.config, frozen)

    def raw_table_files(self):
        if self._input_files is not None:
            return self._input_files
        config = self.config
        source = Path(config.preprocessing_data_path)
        if source.is_file():
            return [str(source)]
        from sequifier.planning.preprocessing import destination

        excluded = [
            config.static_data_path,
            destination(config),
            config._published_directory,
        ]
        return _folder_input_files(source, config.read_format, excluded)

    def table_input_paths(self):
        config = self.config
        files = list(map(Path, self.raw_table_files()))
        if config.static_data_path:
            files.append(Path(config.static_data_path))
        return files

    def _run_table(self, authored, frozen):
        from sequifier.io.indexed_sequences import IndexedSequenceWriter
        from sequifier.io.preprocessing_output import IndexedOutput, WindowOutput

        metadata = frozen.model_dump(mode="json") if frozen is not None else None
        if authored.storage == "windows":
            self._process(WindowOutput(self), metadata)
            return
        root = Path(authored.project_root).resolve()
        assert authored.output_path is not None
        destination = root / authored.output_path
        with IndexedSequenceWriter(destination) as writer:
            dependencies = DependencyManifest(root)
            if self.sequence_manifest_path:
                dependencies.merge(self.sequence_dependencies)
            else:
                for path in self.table_input_paths():
                    dependencies.add(path)
            if authored.metadata_config_path:
                dependencies.add(root / authored.metadata_config_path)
            for path in precomputed_map_paths(
                root, authored.use_precomputed_maps
            ).values():
                dependencies.add(path)
            locations = [source.path for source in authored.image_sources.values()]
            if prefix := authored.preconditioning_image:
                locations.extend((prefix.paths or {}).values())
            for location in filter(None, locations):
                dependencies.add_media_directory(
                    root / location, media_files(location, authored.project_root)
                )
            self.sequence_dependencies = dependencies
            self._process(IndexedOutput(self, writer), metadata)

    def source_provenance(self):
        if self.sequence_manifest_path:
            source = {
                "manifest_path": str(self.sequence_manifest_path),
            }
        else:
            config = self.config
            source = {
                "preprocessing_data_path": str(
                    Path(config.preprocessing_data_path).absolute()
                ),
                "static_data_path": str(Path(config.static_data_path).absolute())
                if config.static_data_path
                else None,
                "indexed_passthrough": config.indexed_passthrough,
            }
            if not self.sequence_dependencies.identity:
                for path in self.table_input_paths():
                    self.sequence_dependencies.add(path)
        from sequifier.planning.settings import portable_settings

        recorded_source = self.sequence_table_provenance.get("source", {})
        if recorded_source.get("units") is not None:
            source["units"] = recorded_source["units"]
        project = self.sequence_dependencies.project
        self.sequence_dependencies.revalidate()
        return {
            **getattr(self, "sequence_table_provenance", {}),
            "source": portable_settings(source, project),
            "files": sorted(
                project.name(p) for p in self.sequence_dependencies.identity
            ),
        }

    def _read_table_metadata(self):
        """Read episode identities and locate optional action-presence flags."""
        from sequifier.io.sequence import episode_identity
        from sequifier.io.values import domain_scalar

        config = self.config
        files = self.raw_table_files()
        reader = pl.scan_parquet if config.read_format == "parquet" else pl.scan_csv
        sources = []
        presence_flags = []
        for file in files:
            scan = self.arrivals if self.arrivals is not None else reader(file)
            schema = scan.collect_schema()
            presence_flags.append(INCOMING_ACTION_PRESENT in schema)
            fields = [name for name in ("sequenceName", "groupId") if name in schema]
            if fields and config.read_format == "csv":
                scan = pl.scan_csv(file, infer_schema_length=None)
            sources.append((scan, fields))
        if not any(fields for _, fields in sources):
            return presence_flags
        for scan, fields in sources:
            for row in (
                scan.select("sequenceId", *fields)
                .unique()
                .collect()
                .iter_rows(named=True)
            ):
                key = row["sequenceId"]
                label = row.get("sequenceName")
                group = row.get("groupId")
                identity = episode_identity(key, label)
                value = (
                    identity if label is not None else None,
                    str(domain_scalar(group, "collection group"))
                    if group is not None
                    else None,
                )
                if self.sequence_identities.setdefault(key, value) != value:
                    raise ValueError(
                        f"Episode identity or group changes within sequence {key}"
                    )

        for key, (label, group) in self.sequence_identities.items():
            if label is None:
                self.sequence_identities[key] = (episode_identity(key), group)
        return presence_flags

    def _auxiliary_columns(self, presence_flags):
        """Read the reset flag alongside fitted actions even if it is not a feature."""
        columns = list(self.config.indexed_passthrough)
        if self._frozen_metadata is None or not any(presence_flags):
            return columns
        features = self.config.selected_columns
        if features is None:
            features = self._frozen_metadata["column_data_types"]
        retained = {*features, *columns}
        if INCOMING_ACTION_PRESENT not in retained and self.feedback_columns & retained:
            if not all(presence_flags):
                raise InputError(
                    f"{INCOMING_ACTION_PRESENT} must occur in every input file or none"
                )
            columns.append(INCOMING_ACTION_PRESENT)
        return columns

    def _sequence_assignments(self, lengths):
        groups = {
            sid: group
            for sid, (_, group) in self.sequence_identities.items()
            if sid in lengths
        }
        return self.window_plan.assign_sequences(lengths, groups, self.config.seed)

    def _process(self, output, frozen) -> None:
        config = self.config
        self.output = output
        self.normalize_real_columns = config.normalize_real_columns
        if frozen is not None:
            types = _frozen_output_types(
                config, frozen["column_data_types"], indexed=output.indexed
            )
            frozen = {**frozen, "column_data_types": types}
            self.normalize_real_columns = config.resolve_normalization(
                frozen["normalize_real_columns"]
            )
        self._frozen_metadata = frozen
        # A plain table inherits action and feedback roles from the fitted data.
        recorded = self.sequence_table_provenance.get("action_columns", {})
        fitted = frozen or {}
        self.arrival_actions = {
            *recorded.values(),
            *fitted.get("arrival_action_columns", ()),
        }
        self.feedback_columns = self.arrival_actions.union(
            fitted.get("feedback_initial_values", {})
        )
        self.recorded_inputs = self.feedback_columns.union(
            fitted.get("mask_exempt_columns", ())
        ) - {INCOMING_ACTION_PRESENT}
        self.csv_schema = csv_label_schema(
            fitted.get("categorical_label_types", {}),
            fitted.get("discretization_config", {}),
        )
        self.n_splits = len(config.window_lengths)
        self.storage_layout = StoredWindowLayout(
            config.window_lengths[0],
            config.max_target_offset,
        )
        self.window_plan = SplitWindowPlan.from_settings(
            config, arrivals=bool(recorded)
        )
        if config.split_method == "within_sequence" and config.split_ratios is not None:
            self.window_plan.validate_training_share(config.split_ratios)
        self.metadata_fitted_on_all_data = config.normalize_on_all_data
        np.random.seed(config.seed)
        self.num_workers = config.num_workers or multiprocessing.cpu_count()
        self.has_sample_positions = False
        self.output_features: FittedColumns
        self.media = self._prepare_media()
        self.image_manifest = {"time_alignment_column": config.time_alignment_column}
        if self.media and self.output.indexed:
            self.output.writer.bind_media(self.media, config)
        elif self.media:
            self.image_manifest.update(self.media.metadata())
            self.output.bind_media_paths(self.image_manifest)
        self._setup_directories()

        presence_flags = self._read_table_metadata()
        self.auxiliary_columns = self._auxiliary_columns(presence_flags)
        selected_columns = config.selected_columns
        if (
            self.sequence_identities
            or config.time_alignment_column is not None
            or self.auxiliary_columns
        ):
            if selected_columns is None:
                source_file = self.raw_table_files()[0]
                source_columns = (
                    self.arrivals.collect_schema().names()
                    if self.arrivals is not None
                    else _input_column_names(source_file, config.read_format)
                )
                selected_columns = [
                    column
                    for column in source_columns
                    if column
                    not in {
                        *INPUT_METADATA_COLUMNS,
                        "sequenceName",
                        "groupId",
                        config.time_alignment_column,
                        config.mask_column,
                        *self.auxiliary_columns,
                    }
                ]
            else:
                selected_columns = [
                    column
                    for column in selected_columns
                    if column != config.time_alignment_column
                ]

        if selected_columns is not None:
            selected_columns = ["sequenceId", "itemPosition"] + selected_columns
            if (
                config.mask_column is not None
                and config.mask_column in selected_columns
            ):
                raise ValueError(
                    f"'{config.mask_column}' is not allowed to be in 'selected_columns'"
                )

        self._setup_split_paths(config.write_format, self.n_splits)
        self._static_source = self._load_static_source()
        cardinality = normalize_cardinality_config(config.cardinality_config)
        static_names = (
            set(self._static_source.columns) - {"sequenceId"}
            if self._static_source is not None
            else set()
        )
        rules = config.discretization_config
        if self._frozen_metadata is not None:
            saved = {
                name: DiscretizationRule.model_validate(rule)
                for name, rule in self._frozen_metadata.get(
                    "discretization_config", {}
                ).items()
            }
            if rules and rules != saved:
                raise ValueError(
                    "discretization_config must match the fitted preprocessing metadata"
                )
            rules = saved
        config.validate_discretization(rules)
        if rules and self.sequence_table_provenance.get("action_columns"):
            actions = self.sequence_table_provenance["action_columns"].values()
            if invalid := rules.keys() & {*actions, *ARRIVAL_AUXILIARY_COLUMNS}:
                raise InputError(
                    f"discretization_config cannot encode recorded actions or outcomes: {brief(sorted(invalid))}"
                )
        self.static_discretization = {
            name: rule for name, rule in rules.items() if name in static_names
        }
        self.discretization = {
            name: rule for name, rule in rules.items() if name not in static_names
        }
        maps = load_precomputed_id_maps(
            config.project_root, None, config.use_precomputed_maps
        )
        self.static_maps = {
            name: mapping for name, mapping in maps.items() if name in static_names
        }
        self.temporal_maps = {
            name: mapping for name, mapping in maps.items() if name not in static_names
        }
        if self._frozen_metadata is not None:
            if any(
                self._frozen_metadata["id_maps"].get(name) != mapping
                for name, mapping in maps.items()
            ):
                raise ValueError(
                    "use_precomputed_maps differs from the original preprocessing metadata"
                )
            persisted = normalize_cardinality_config(
                self._frozen_metadata.get("cardinality_config")
            )
            if cardinality and cardinality != persisted:
                raise ValueError(
                    "cardinality_config must match the fitted preprocessing metadata"
                )
            cardinality = persisted
        self.static_cardinality = {
            name: rule for name, rule in cardinality.items() if name in static_names
        }
        frozen_static = set((frozen or {}).get("static_columns", ()))
        if frozen is not None and (unexpected := static_names - frozen_static):
            raise InputError(
                f"Unexpected static columns: {brief(sorted(unexpected))}. "
                "Select only static features present in the frozen metadata or "
                "omit metadata_config_path to fit a new dataset."
            )
        self.cardinality_config = {
            name: rule
            for name, rule in cardinality.items()
            if name not in static_names and name not in frozen_static
        }
        if config.depth_layouts:
            from sequifier.io.depth_preprocess import preprocess_depth

            preprocess_depth(self, selected_columns)
            self.output.finish()
            return

        if os.path.isfile(config.preprocessing_data_path):
            self._process_file(selected_columns)
        else:
            self._process_folder(selected_columns)
        self.output.finish()

    def _process_file(self, selected_columns):
        config = self.config
        actions = self.recorded_inputs
        data = _load_and_preprocess_data(
            config.preprocessing_data_path,
            config.read_format,
            selected_columns,
            config.max_rows,
            config.mask_column,
            config.curriculum_column,
            cutoff=self.window_plan.cutoff,
            nullable_actions=actions,
            projection=self.arrivals,
            passthrough=self.auxiliary_columns,
            csv_schema=self.csv_schema,
        )
        extra = data.select(self.auxiliary_columns)
        data = data.drop(self.auxiliary_columns)
        if self._static_source is not None:
            self._select_static_sequences(data["sequenceId"].unique().to_list())
        self.has_sample_positions = bool(curriculum_storage_columns(data.columns))
        data_columns = _get_data_columns(data, config.mask_column)
        validate_declared_column_roles(
            data_columns, config.categorical_columns, config.real_columns
        )
        configured_col_types = configured_column_types(
            self.config.column_data_types, data_columns
        )
        sequence_split_assignments = None
        if config.split_method == "between_sequence":
            lengths = dict(data.group_by("sequenceId").agg(pl.len()).iter_rows())
            sequence_split_assignments = self._sequence_assignments(lengths)
        if cutoff := self.window_plan.cutoff:
            self.window_plan.validate_training_share(cutoff.counts(data))
        if self._frozen_metadata is not None:
            fitted = self._frozen_temporal_features(data_columns=data_columns)
        else:
            data = cast_input_columns(
                data, data_columns, configured_col_types, self.discretization
            )
            precomputed_id_maps = self.temporal_maps
            validate_cardinality_columns(
                self.cardinality_config, data_columns, precomputed_id_maps
            )
            validate_cardinality_values(data, self.cardinality_config)

            fitting_data = (
                data
                if config.normalize_on_all_data
                else _fit_data_for_split_zero(
                    data,
                    self.window_plan,
                    sequence_split_assignments,
                )
            )
            rules = FittingRules(
                precomputed_id_maps,
                self.cardinality_config,
                config.categorical_columns,
                config.real_columns,
                self.discretization,
            )
            features = FeatureStatistics()
            features.observe(
                fitting_data,
                [name for name in data_columns if name not in actions],
                rules,
                mask_column=config.mask_column,
            )
            # A continuation can carry real feedback at position zero. Only
            # resets lack an incoming action, independently of target eligibility.
            action_columns = [name for name in data_columns if name in actions]
            if action_columns:
                features.observe(
                    fitting_data.drop_nulls(action_columns), action_columns, rules
                )
            id_maps, selected_columns_statistics = features.finish(rules)
            fitted = FittedColumns.resolve(
                data_columns,
                id_maps,
                selected_columns_statistics,
                data.schema,
                types=configured_col_types,
                discretization=rules.discretization,
            )
        self._export_metadata(fitted)
        data = fitted.transform(
            data.hstack(extra) if extra.width else data,
            self.normalize_real_columns,
            self.cardinality_config,
            config.mask_column,
            input_types=(
                configured_col_types if self._frozen_metadata is not None else None
            ),
            incoming_actions=actions,
            retain_mask=True,
        )

        self.output.write_sequences(data, sequence_split_assignments)

    def _process_folder(self, selected_columns):
        config = self.config
        files_to_process = self.raw_table_files()
        self.has_sample_positions = _input_has_sample_positions(
            files_to_process, config.read_format, config.curriculum_column
        )
        folder_sequence_summaries = None
        folder_cutoff_counts = None
        combine_audit_and_fit = (
            self._frozen_metadata is None
            and not config.normalize_on_all_data
            and config.split_method == "within_sequence"
        )
        if not combine_audit_and_fit and (
            self._frozen_metadata is not None
            or not config.normalize_on_all_data
            or self.sequence_identities
        ):
            (
                files_to_process,
                folder_sequence_summaries,
                folder_cutoff_counts,
            ) = _audit_folder_sequence_summaries(
                files_to_process,
                config.read_format,
                config.max_rows,
                self.window_plan.cutoff if self._frozen_metadata is not None else None,
                self.num_workers,
            )
        sequence_split_assignments = (
            self._sequence_assignments(
                {sid: summary[2] for sid, summary in folder_sequence_summaries.items()}
            )
            if folder_sequence_summaries is not None
            and config.split_method == "between_sequence"
            else None
        )

        if self._frozen_metadata is not None:
            assert folder_sequence_summaries is not None
            if not files_to_process:
                raise ValueError("No input files selected for preprocessing")
            columns = selected_columns
            if columns is None:
                columns = _input_column_names(files_to_process[0], config.read_format)
            data_columns = _data_column_names(
                columns, config.mask_column, config.curriculum_column
            )
            validate_declared_column_roles(
                data_columns, config.categorical_columns, config.real_columns
            )
            fit = _FolderFit(
                files=files_to_process,
                features=self._frozen_temporal_features(data_columns),
                sequence_summaries=folder_sequence_summaries,
                cutoff_counts=folder_cutoff_counts,
            )
        else:
            fit = self._get_column_metadata_across_files(
                selected_columns,
                files_to_process,
                sequence_split_assignments,
                folder_sequence_summaries,
            )

        if (
            config.split_method == "between_sequence"
            and sequence_split_assignments is None
        ):
            lengths = {
                sid: summary[2] for sid, summary in fit.sequence_summaries.items()
            }
            sequence_split_assignments = self._sequence_assignments(lengths)
        if config.split_method == "value_cutoff":
            assert fit.cutoff_counts is not None
            self.window_plan.validate_training_share(fit.cutoff_counts)

        if self._static_source is not None:
            self._select_static_sequences(fit.sequence_summaries)
        self._export_metadata(fit.features)
        reader = _FolderReader(
            config=config,
            features=fit.features,
            selected_columns=selected_columns,
            auxiliary_columns=self.auxiliary_columns,
            recorded_inputs=self.recorded_inputs,
            csv_schema=self.csv_schema,
            cutoff=self.window_plan.cutoff,
            normalize=self.normalize_real_columns,
            cardinality=self.cardinality_config,
        )
        if _spans_files(fit.sequence_summaries):
            logger.warning(
                "Sequences span multiple input files; processing the folder as "
                "one logical dataset to preserve sequence boundaries."
            )
            self._process_fragmented_folder(
                fit.files, reader, sequence_split_assignments
            )
        elif self.output.indexed:
            for path, data in reader.read(fit.files, sort_rows=False):
                self.output.write_sequences(
                    _validate_sequence_coordinates(data, path),
                    sequence_split_assignments,
                )
        else:
            self._process_batches_multiple_files(
                fit.files,
                reader,
                self.output.worker_plan(sequence_split_assignments),
            )

    def _prepare_media(self) -> MediaBinding | None:
        if not self.config.image_sources and self.config.preconditioning_image is None:
            return None
        fitted_sources = (self._frozen_metadata or {}).get("image_sources", {})
        return prepare_media(
            self.config.image_sources,
            self.config.preconditioning_image,
            [self.arrivals] if self.arrivals is not None else self.raw_table_files(),
            self.config.project_root,
            time_column=self.config.time_alignment_column,
            time_index_path=self.output.time_index_name,
            video_index_dir=self.output.video_index_dir,
            max_rows=self.config.max_rows,
            repeated=bool(self.config.depth_layouts),
            read_format=self.config.read_format,
            fitted_timing={
                name: source["timing_mode"] for name, source in fitted_sources.items()
            },
        )

    def _load_static_source(self) -> Optional[pl.DataFrame]:
        """Validate the one-to-one source table before writing any windows."""
        from sequifier.io.preprocessing_output import IndexedOutput

        if self.config.static_data_path is None:
            return None
        from sequifier.trajectory.tables import scan_static

        path = self.config.static_data_path
        scan = scan_static(
            (Path(path),),
            None if self.external_static_source else self.arrival_manifest,
            csv_schema=self.csv_schema,
        )
        if isinstance(self.output, IndexedOutput) and self.output.prediction:
            assert self._frozen_metadata is not None
            columns = self._frozen_metadata["static_columns"]
            if not columns:
                return None
            scan = scan.select("sequenceId", *columns)
        elif self.arrival_manifest and not self.external_static_source:
            scan = scan.select("sequenceId", *self.arrival_manifest["static_columns"])
        available = scan.collect_schema().names()
        if "sequenceId" not in available:
            raise ValueError("Static data must contain sequenceId")
        declared = (
            self.config.static_categorical_columns + self.config.static_real_columns
        )
        columns = [
            name
            for name in available
            if name != "sequenceId" and (not declared or name in declared)
        ]
        missing_columns = set(declared) - set(columns)
        if missing_columns:
            raise InputError(
                f"Static column roles reference missing columns: {brief(sorted(missing_columns))}"
            )
        if not columns:
            raise ValueError("Static data must contain at least one feature column")
        if not declared:
            validate_parameter_columns(columns, "inferred static columns")
        static = scan.select("sequenceId", *columns).collect()
        source_files = self.raw_table_files()
        for source in source_files:
            scan = (
                self.arrivals
                if self.arrivals is not None
                else pl.scan_parquet(source)
                if self.config.read_format == "parquet"
                else pl.scan_csv(source)
            )
            source_schema = scan.collect_schema()
            if not is_integer_dtype_name(str(source_schema["sequenceId"])):
                raise ValueError(
                    f"Sequence data {source!r} must use integer sequenceId values"
                )
            overlap = set(columns) & set(source_schema.names())
            if self.sequence_manifest_path and not self.external_static_source:
                # The manifest projection repeats these static fields for window
                # placement. They still have a single feature in the static table.
                placement_columns = {
                    self.config.split_column,
                    *curriculum_columns(self.config.curriculum_column),
                }
                overlap -= placement_columns.difference(
                    self.config.selected_columns or ()
                )
            if overlap:
                raise InputError(
                    f"Static columns also occur in sequence data: {brief(sorted(overlap))}"
                )
        return static

    def _select_static_sequences(self, sequence_ids):
        from sequifier.io.sequence import select_static_rows

        static = select_static_rows(self._static_source, sequence_ids).sort(
            "sequenceId"
        )
        columns = [name for name in static.columns if name != "sequenceId"]
        for column in columns:
            values = static.get_column(column)
            if values.null_count() or (
                isinstance(values.dtype, (pl.Float16, pl.Float32, pl.Float64))
                and not values.is_finite().all()
            ):
                raise ValueError(
                    f"Static column {column!r} must contain finite, non-null values"
                )
        self._static_source = static

    def _finalize_static_source(self) -> None:
        """Fit static transforms once per sequence and persist one feature table."""
        assert self._static_source is not None
        static = self._static_source
        columns = [column for column in static.columns if column != "sequenceId"]
        configured = configured_column_types(self.config.column_data_types, columns)
        existing = self._frozen_metadata
        static = cast_input_columns(
            static,
            columns,
            configured,
            self.static_discretization,
            label_types=(existing or {}).get("categorical_label_types"),
        )
        if existing is not None:
            fitted = FittedColumns.from_metadata(
                columns,
                existing,
                categorical=self.config.static_categorical_columns,
                real=self.config.static_real_columns,
            )
        else:
            fitting = (
                static
                if self.config.normalize_on_all_data
                else static.filter(
                    pl.col("sequenceId").is_in(self.output.training_sequence_ids())
                )
            )
            rules = FittingRules(
                precomputed=self.static_maps,
                cardinality=self.static_cardinality,
                categorical=self.config.static_categorical_columns,
                real=self.config.static_real_columns,
                discretization=self.static_discretization,
            )
            features = FeatureStatistics()
            features.observe(fitting, columns, rules)
            maps, stats = features.finish(rules)
            fitted = FittedColumns.resolve(
                columns,
                maps,
                stats,
                static.schema,
                types=configured,
                discretization=rules.discretization,
            )
        static = fitted.transform(
            static, self.normalize_real_columns, self.static_cardinality
        )
        self.output.write_static(static, fitted.metadata())

    def _frozen_temporal_features(self, data_columns):
        metadata = self._frozen_metadata
        assert metadata is not None
        static = set(metadata.get("static_columns", ()))
        if overlap := static.intersection(data_columns):
            raise InputError(
                f"Temporal inputs include frozen static columns: {brief(sorted(overlap))}"
            )
        retained = data_columns + self.config.indexed_passthrough
        actions = self.arrival_actions.intersection(retained)
        executed = {}
        # A supervised manifest projection already captured the commands before
        # fitting. Frozen tables and raw predictions enter here in input units.
        if self.output.indexed and self.sequence_manifest_path is None:
            recorded = self.sequence_table_provenance.get("action_columns")
            executed = encoded_real_actions(
                recorded or {name: name for name in sorted(actions)},
                data_columns,
                metadata["column_data_types"],
            )
        fitted = FittedColumns.from_metadata(
            data_columns,
            metadata,
            categorical=self.config.categorical_columns,
            real=self.config.real_columns,
            action_columns=actions,
            executed_actions=executed,
        )
        self.metadata_fitted_on_all_data = metadata["normalize_on_all_data"]
        self.cardinality_config = {
            name: self.cardinality_config[name]
            for name in data_columns
            if name in self.cardinality_config
        }
        return fitted

    @beartype
    def _create_schema(
        self, col_types: dict[str, str], window_length: int
    ) -> dict[str, Any]:
        """Build the long-format extracted-window schema."""
        schema: dict[str, Any] = {
            "sequenceId": pl.Int64,
            "subsequenceId": pl.Int64,
            "startItemPosition": pl.Int64,
            "leftPadLength": pl.Int64,
            "splitStartItemPosition": pl.Int64,
            "splitEndItemPosition": pl.Int64,
        }
        if self.has_sample_positions:
            schema.update(
                {
                    curriculum_storage_column(column): pl.Int64
                    for column in curriculum_columns(self.config.curriculum_column)
                }
            )
        schema["inputCol"] = pl.String

        if self.config.write_format == "parquet":
            sequence_position_type = _resolve_unified_parquet_type(col_types)
        else:
            sequence_position_type = _resolve_pt_extraction_type(col_types)

        schema.update(
            {str(i): sequence_position_type for i in range(window_length - 1, -1, -1)}
        )

        return schema

    @beartype
    def _get_column_metadata_across_files(
        self,
        selected_columns: Optional[list[str]],
        files_to_process: list[str],
        sequence_split_assignments: Optional[dict[int, int]],
        sequence_summaries: Optional[dict[int, list[int]]],
    ) -> _FolderFit:
        """Fit folder metadata with ordered reduction of per-file summaries."""
        max_rows = self.config.max_rows
        column_data_types = self.config.column_data_types

        precomputed_id_maps = self.temporal_maps
        rules = FittingRules(
            precomputed_id_maps,
            self.cardinality_config,
            self.config.categorical_columns,
            self.config.real_columns,
            self.discretization,
        )
        features = FeatureStatistics()
        source_types = {}
        col_types: Optional[dict[str, str]] = None
        data_columns: Optional[list[str]] = None
        sample_position_presence: Optional[bool] = None
        selected_file_paths: list[str] = []
        coordinate_summaries: dict[int, list[int]] = {}
        cutoff = self.window_plan.cutoff
        cutoff_counts = [0] * (len(cutoff.thresholds) + 1) if cutoff else None
        rows_read = 0

        def job_for(path: str, row_limit: Optional[int]) -> _FolderMetadataJob:
            return _FolderMetadataJob(
                path=path,
                read_format=self.config.read_format,
                selected_columns=selected_columns,
                row_limit=row_limit,
                mask_column=self.config.mask_column,
                curriculum_column=self.config.curriculum_column,
                plan=self.window_plan,
                column_data_types=column_data_types,
                rules=rules,
                normalize_on_all_data=self.config.normalize_on_all_data,
                sequence_split_assignments=sequence_split_assignments,
                sequence_summaries=sequence_summaries,
            )

        def consume(path: str, result: _FolderMetadataResult) -> None:
            nonlocal col_types, data_columns, sample_position_presence
            nonlocal cutoff_counts, rows_read
            selected_file_paths.append(path)
            rows_read += result.rows
            _merge_folder_summaries(coordinate_summaries, result.sequence_summaries)
            if cutoff_counts is not None and result.cutoff_counts is not None:
                cutoff_counts = [
                    count + additional
                    for count, additional in zip(cutoff_counts, result.cutoff_counts)
                ]
            if sample_position_presence is None:
                sample_position_presence = result.has_sample_positions
            elif sample_position_presence != result.has_sample_positions:
                raise ValueError(
                    "The curriculum column must be present in every input file or none"
                )
            if col_types is None:
                data_columns = result.data_columns
                source_types.update(result.source_col_types)
                col_types = result.source_col_types
            else:
                if set(result.data_columns) != set(col_types):
                    raise InputError(
                        f"Schema mismatch in file {path!r}. {field_diff(col_types, result.data_columns)}"
                    )
                for col in result.data_columns:
                    if (
                        col not in (column_data_types or {})
                        and col not in rules.discretization
                        and result.source_col_types[col] != col_types[col]
                    ):
                        raise ValueError(
                            f"Type mismatch for column '{col}' in file '{path}'. "
                            f"Expected {col_types[col]}, got "
                            f"{result.source_col_types[col]}"
                        )
            features.merge(result.features)

        logger.info(f"Data path: {self.config.preprocessing_data_path}")
        if max_rows is None and self.num_workers > 1 and len(files_to_process) > 1:
            jobs = (job_for(path, None) for path in files_to_process)
            results = ordered_worker_results(
                min(self.num_workers, len(files_to_process)),
                _fit_folder_metadata_file,
                jobs,
            )
            for path, result in zip(files_to_process, results, strict=True):
                consume(path, result)
        else:
            for path in files_to_process:
                row_limit = None if max_rows is None else max_rows - rows_read
                if row_limit is not None and row_limit <= 0:
                    break
                consume(path, _fit_folder_metadata_file(job_for(path, row_limit)))

        _validate_folder_summaries(coordinate_summaries)
        # Per-file training prefixes can all be empty even when the global one is not.
        if (
            sequence_summaries is None
            and not self.config.normalize_on_all_data
            and _spans_files(coordinate_summaries)
        ):
            return self._get_column_metadata_across_files(
                selected_columns, selected_file_paths, None, coordinate_summaries
            )
        id_maps, selected_columns_statistics = features.finish(rules)
        if data_columns is None:
            raise RuntimeError("data_columns was not initialized correctly.")
        if col_types is None:
            raise RuntimeError("col_types was not initialized correctly.")
        self.has_sample_positions = bool(sample_position_presence)
        return _FolderFit(
            files=selected_file_paths,
            features=FittedColumns.resolve(
                data_columns,
                id_maps,
                selected_columns_statistics,
                source_types,
                types=column_data_types,
                discretization=rules.discretization,
            ),
            sequence_summaries=coordinate_summaries,
            cutoff_counts=cutoff_counts,
        )

    @beartype
    def _setup_directories(self) -> None:
        """Prepare or validate preprocessing temp directories."""

        temp_path = os.path.join(self.config.project_root, "data", self.target_dir)

        os.makedirs(temp_path, exist_ok=True)

    @beartype
    def _setup_split_paths(self, write_format: str, n_splits: int) -> None:
        """Set final split output paths."""
        directory = (
            self.output.directory
            if not self.output.indexed
            else Path(self.config.project_root) / "data"
        )
        self.split_paths = [
            str(directory / f"{self.data_name_root}-split{i}.{write_format}")
            for i in range(n_splits)
        ]

    @beartype
    def _process_fragmented_folder(
        self,
        files: list[str],
        reader: _FolderReader,
        sequence_split_assignments: Optional[dict[int, int]],
    ) -> None:
        """Process cross-file fragments through bounded disk-backed hash buckets."""
        total_input_bytes = sum(os.path.getsize(path) for path in files)
        target_bucket_bytes = 256 * 1024 * 1024
        bucket_count = min(
            4096,
            max(
                1 if self.output.indexed else self.num_workers,
                math.ceil(total_input_bytes / target_bucket_bytes),
            ),
        )
        bucket_dir = os.path.join(
            self.config.project_root, "data", self.target_dir, "fragment-buckets"
        )
        bucket_files: dict[int, list] = {}
        remaining = MAX_WINDOW_BUFFER_BYTES
        for file_index, (_, data) in enumerate(reader.read(files, sort_rows=False)):
            data = data.with_columns(
                (
                    pl.col("sequenceId").hash(seed=self.config.seed % (2**64))
                    % pl.lit(bucket_count)
                ).alias("__fragment_bucket")
            )
            for partition in data.partition_by(
                "__fragment_bucket", maintain_order=False
            ):
                bucket = int(partition.get_column("__fragment_bucket")[0])
                bucket_path = os.path.join(
                    bucket_dir, f"bucket-{bucket}-{file_index}.parquet"
                )
                partition = partition.drop("__fragment_bucket")
                members = bucket_files.setdefault(bucket, [])
                if partition.estimated_size() <= remaining:
                    remaining -= partition.estimated_size()
                    members.append(partition)
                else:
                    os.makedirs(bucket_dir, exist_ok=True)
                    partition.write_parquet(bucket_path, compression="lz4")
                    members.append(bucket_path)

        worker_pool = (
            _create_preprocess_pool(self.num_workers)
            if self.num_workers > 1 and not self.output.indexed
            else None
        )
        try:
            for bucket, paths in sorted(bucket_files.items()):
                data = _validate_sequence_coordinates(
                    pl.concat(
                        [
                            pl.read_parquet(path) if isinstance(path, str) else path
                            for path in paths
                        ]
                    ),
                    f"fragment bucket {bucket}",
                )
                self.output.write_sequences(
                    data, sequence_split_assignments, bucket=bucket, pool=worker_pool
                )
        finally:
            if worker_pool is not None:
                worker_pool.close()
                worker_pool.join()
            if os.path.isdir(bucket_dir):
                shutil.rmtree(bucket_dir)

    @beartype
    def _process_batches_multiple_files(
        self,
        file_paths: list[str],
        reader: _FolderReader,
        plan: WindowWritePlan,
    ) -> None:
        """Dispatch folder preprocessing by file or by process shard."""
        config = self.config
        process_by_file = config.process_by_file
        if not process_by_file and config.max_rows is not None:
            logger.warning(
                "process_by_file=False cannot preserve a folder-global max_rows "
                "limit across file shards; processing files serially instead."
            )
            process_by_file = True

        process_files = partial(
            _process_batches_multiple_files_inner,
            plan,
            reader,
            self.num_workers if process_by_file else 1,
        )
        if process_by_file:
            results = [process_files(0, file_paths)]
        else:
            worker_count = min(self.num_workers, len(file_paths))
            file_sizes = [os.path.getsize(path) for path in file_paths]
            file_sets = []
            next_file = 0
            remaining_bytes = sum(file_sizes)
            for worker_index in range(worker_count):
                remaining_workers = worker_count - worker_index
                target_bytes = math.ceil(remaining_bytes / remaining_workers)
                file_set = []
                file_set_bytes = 0
                while next_file < len(file_paths):
                    files_remaining = len(file_paths) - next_file
                    if (
                        file_set
                        and remaining_workers > 1
                        and (
                            file_set_bytes >= target_bytes
                            or files_remaining == remaining_workers - 1
                        )
                    ):
                        break
                    file_set.append(file_paths[next_file])
                    file_set_bytes += file_sizes[next_file]
                    next_file += 1
                file_sets.append(file_set)
                remaining_bytes -= file_set_bytes

            with _create_preprocess_pool(worker_count) as pool:
                results = pool.starmap(process_files, enumerate(file_sets))

        if not config.merge_output:
            self.output.record_summaries(
                [batch for worker in results for batch in worker]
            )
        else:
            merge_window_outputs(
                [paths for worker in results for paths in worker],
                plan.split_paths,
                config.write_format,
            )

    @beartype
    def _cleanup(self, write_format: str) -> None:
        """Move split outputs and write folder metadata."""

        logger.info("Start cleanup")
        temp_output_path = os.path.join(
            self.config.project_root, "data", self.target_dir
        )
        directory = Path(temp_output_path)

        if not self.config.merge_output:
            for i, split_path in enumerate(self.split_paths):
                folder_path = str(Path(split_path).with_suffix(""))

                logger.info(f"Make path '{folder_path}'")
                os.makedirs(folder_path, exist_ok=True)

                pattern = re.compile(rf".+split{i}-\d+-\d+\.{re.escape(write_format)}")

                for file_path in directory.iterdir():
                    if file_path.is_file() and pattern.fullmatch(file_path.name):
                        destination = Path(folder_path) / file_path.name
                        logger.info(f"Moving '{file_path}' to '{destination}'")
                        shutil.move(str(file_path), str(destination))

                self._create_metadata_for_folder(folder_path, write_format, i)

        if self._static_source is None:
            shutil.rmtree(directory)

    @beartype
    def _shared_metadata(self) -> dict[str, Any]:
        """Keep each standalone split's feature contract identical to the dataset's."""
        tensor_kind = dataset_tensor_kind(self.config.depth_layouts)
        columns = self.output_features.data_columns
        retained = {INCOMING_ACTION_PRESENT, *self.recorded_inputs}
        metadata = {
            **self.output_features.metadata(),
            "mask_exempt_columns": (
                sorted(retained.intersection(columns))
                if self.config.mask_column
                else []
            ),
            "cardinality_config": self.cardinality_config | self.static_cardinality,
            "raw_mask_column": self.config.mask_column,
            "normalize_real_columns": self.normalize_real_columns,
            "normalize_on_all_data": self.metadata_fitted_on_all_data,
            **self.image_manifest,
            "depth_layouts": self.config.depth_layouts.model_dump(mode="json"),
            "tensor_payload_kind": tensor_kind,
            "tensor_payload_version": dataset_tensor_version(tensor_kind),
            **self.config.window_metadata(),
        }
        if (
            actions := self.output_features.action_columns
            or self.arrival_actions.intersection(columns)
        ):
            metadata["arrival_action_columns"] = sorted(actions)
        return metadata

    @beartype
    def _export_metadata(self, fitted: FittedColumns) -> None:
        """Write metadata config JSON for training/inference."""
        self.output_features = fitted
        data_driven_config = {
            **self._shared_metadata(),
            "special_token_ids": SPECIAL_TOKEN_IDS.ids_by_label,
            **self.config.split_metadata(),
            "split_paths": [
                self.output.member_name(
                    split_path
                    if self.config.merge_output
                    else os.path.splitext(split_path)[0]
                )
                if not self.output.indexed
                else split_path
                for split_path in self.split_paths
            ],
            "raw_curriculum_column": self.config.curriculum_column,
        }
        self.output.write_metadata(data_driven_config, fitted.data_columns)

    @beartype
    def _create_metadata_for_folder(
        self, folder_path: str, write_format: str, split_index: int
    ) -> None:
        """Write metadata.json for an unmerged split folder."""
        from sequifier.io.preprocessing_output import WindowOutput

        assert isinstance(self.output, WindowOutput)
        logger.info(f"Creating metadata for folder '{folder_path}'")
        batch_files_metadata = []
        total_samples = 0
        directory = Path(folder_path)

        # Find files matching the current write_format
        files = sorted(
            [
                f
                for f in directory.iterdir()
                if f.is_file() and f.suffix == f".{write_format}"
            ]
        )

        for file_path in files:
            try:
                if summary := self.output.summaries.get(file_path.name):
                    batch_files_metadata.append(summary)
                    total_samples += summary["samples"]
                    continue
                if write_format == "pt":
                    payload = load_pt_payload(
                        file_path,
                        layouts=self.config.depth_layouts,
                        n_classes=self.output_features.n_classes,
                    )
                    sequences_dict = payload.sequences
                    left_pad_lengths = payload.left_pad_lengths
                    target_valid_from = torch.maximum(
                        left_pad_lengths,
                        payload.split_start_item_positions
                        - payload.start_item_positions,
                    )
                    if sequences_dict:
                        n_samples = sequences_dict[
                            list(sequences_dict.keys())[0]
                        ].shape[0]
                        batch_files_metadata.append(
                            {
                                "path": file_path.name,
                                "samples": n_samples,
                                "target_valid_from_histogram": {
                                    str(value): count
                                    for value, count in Counter(
                                        target_valid_from.tolist()
                                    ).items()
                                },
                            }
                        )
                        total_samples += n_samples
                elif write_format == "parquet":
                    # Use Polars lazy scanning to efficiently count rows and features
                    lazy_df = pl.scan_parquet(file_path)
                    n_rows = lazy_df.select(pl.len()).collect().item()
                    n_cols = (
                        lazy_df.select(pl.col("inputCol").n_unique()).collect().item()
                    )

                    if n_cols > 0:
                        n_samples = n_rows // n_cols
                        position_rows = (
                            lazy_df.group_by(["sequenceId", "subsequenceId"])
                            .agg(
                                pl.col("leftPadLength").first(),
                                pl.col("startItemPosition").first(),
                                pl.col("splitStartItemPosition").first(),
                            )
                            .collect()
                        )
                        target_valid_from = (
                            position_rows.select(
                                pl.max_horizontal(
                                    "leftPadLength",
                                    pl.col("splitStartItemPosition")
                                    - pl.col("startItemPosition"),
                                ).alias("targetValidFrom")
                            )
                            .get_column("targetValidFrom")
                            .to_list()
                        )
                        batch_files_metadata.append(
                            {
                                "path": file_path.name,
                                "samples": n_samples,
                                "target_valid_from_histogram": {
                                    str(value): count
                                    for value, count in Counter(
                                        target_valid_from
                                    ).items()
                                },
                            }
                        )
                        total_samples += n_samples
            except Exception as e:
                raise ValueError(
                    f"Could not validate {file_path} for metadata: {e}"
                ) from e

        metadata = {
            **self._shared_metadata(),
            "split_index": split_index,
            "window_length": self.config.window_lengths[split_index],
            "total_samples": total_samples,
            "batch_files": batch_files_metadata,
        }
        if self.has_sample_positions:
            metadata["curriculum_column"] = self.config.curriculum_column

        metadata_path = directory / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, separators=(",", ":"))


def _data_column_names(
    columns: list[str],
    mask_column: str | None,
    curriculum_column: str | list[str] | None = None,
) -> list[str]:
    excluded = {
        *INPUT_METADATA_COLUMNS,
        mask_column,
        SPLIT_VALUE_COLUMN,
        *curriculum_columns(curriculum_column),
    }
    features = [
        name
        for name in columns
        if name not in excluded and not name.startswith(CURRICULUM_COLUMN_PREFIX)
    ]
    validate_parameter_columns(features, "data columns")
    return features


@beartype
def _get_data_columns(
    data: pl.DataFrame, mask_column: Optional[str] = None
) -> list[str]:
    return _data_column_names(data.columns, mask_column)


@beartype
def _deduplicate_columns(columns: list[str]) -> list[str]:
    return list(dict.fromkeys(columns))


@beartype
def _selected_columns_with_optional_mask(
    data_path: str,
    read_format: str,
    selected_columns: Optional[list[str]],
    mask_column: Optional[str] = None,
    curriculum_column: Optional[Union[str, list[str]]] = None,
    split_column: Optional[str] = None,
) -> Optional[list[str]]:
    if selected_columns is None:
        return selected_columns
    schema_columns = None
    if os.path.exists(data_path):
        schema_columns = _input_column_names(data_path, read_format)
    optional_columns = [mask_column] if mask_column is not None else []
    optional_columns.extend(curriculum_columns(curriculum_column))
    if split_column is not None:
        optional_columns.append(split_column)
    if schema_columns is not None:
        if mask_column is not None and mask_column not in schema_columns:
            raise ValueError(f"mask_column '{mask_column}' not found in {data_path}")
    return _deduplicate_columns(selected_columns + optional_columns)


@beartype
def _validate_sequence_coordinates(
    data: pl.DataFrame, source: str, sort_output: bool = True
) -> pl.DataFrame:
    """Sort once and reject ambiguous or unrepresentable coordinates."""
    for column in INPUT_METADATA_COLUMNS:
        assert column in data.schema, f"{source} is missing {column}."
        dtype = data.schema[column]
        assert (
            dtype.is_integer()
        ), f"{column} must have an integer dtype in {source}; found {dtype}."
        values = data.get_column(column)
        assert values.null_count() == 0, f"{column} contains null values in {source}."
        if not values.is_empty():
            minimum, maximum = cast(int, values.min()), cast(int, values.max())
            assert INT64_INFO.min <= minimum and maximum <= INT64_INFO.max, (
                f"{column} must fit in signed Int64 in {source}; found range "
                f"[{minimum}, {maximum}]."
            )

    coordinates = data.select(list(INPUT_METADATA_COLUMNS))
    raw_sequence_ids = coordinates.get_column("sequenceId").to_numpy()
    raw_positions = (
        coordinates.get_column("itemPosition").to_numpy().astype(np.int64, copy=False)
    )
    already_sorted = len(raw_sequence_ids) < 2 or not np.any(
        (raw_sequence_ids[1:] < raw_sequence_ids[:-1])
        | (
            (raw_sequence_ids[1:] == raw_sequence_ids[:-1])
            & (raw_positions[1:] < raw_positions[:-1])
        )
    )
    if already_sorted:
        ordered = data if sort_output else coordinates
    else:
        ordered = (
            data.sort(list(INPUT_METADATA_COLUMNS))
            if sort_output
            else coordinates.sort(list(INPUT_METADATA_COLUMNS))
        )
    sequence_ids = ordered.get_column("sequenceId").to_numpy()
    positions = (
        ordered.get_column("itemPosition").to_numpy().astype(np.int64, copy=False)
    )
    if len(sequence_ids) > 1:
        same_sequence = sequence_ids[1:] == sequence_ids[:-1]
        position_differences = positions[1:] - positions[:-1]
        invalid_indices = np.flatnonzero(same_sequence & (position_differences != 1))
    else:
        invalid_indices = np.array([], dtype=np.int64)

    if len(invalid_indices) > 0:
        row_index = int(invalid_indices[0]) + 1
        sample = ordered.select(list(INPUT_METADATA_COLUMNS)).row(row_index)
        if positions[row_index] == positions[row_index - 1]:
            raise ValueError(
                "duplicate (sequenceId, itemPosition) coordinate found in "
                f"{source}: {sample}"
            )
        raise ValueError(
            "itemPosition must increase by one within each sequence because the "
            f"stored window format cannot represent gaps; found {sample} in {source}."
        )

    return ordered if sort_output else data


@beartype
def _load_and_preprocess_data(
    data_path: str,
    read_format: str,
    selected_columns: Optional[list[str]],
    max_rows: Optional[int],
    mask_column: Optional[str] = None,
    curriculum_column: Optional[Union[str, list[str]]] = None,
    sort_rows: bool = True,
    cutoff: CutoffSplit | None = None,
    nullable_actions: Optional[set[str]] = None,
    projection: pl.LazyFrame | None = None,
    passthrough: list[str] | None = None,
    csv_schema: dict | None = None,
) -> pl.DataFrame:
    """Read, validate, column-filter, and row-limit one input file."""
    logger.info(f"Reading data from '{data_path}'...")
    split_column = cutoff.column if cutoff else None
    columns_to_read = _selected_columns_with_optional_mask(
        data_path if projection is None else "",
        read_format,
        selected_columns,
        mask_column,
        curriculum_column,
        split_column,
    )
    extra = passthrough or []
    if columns_to_read is not None:
        columns_to_read = _deduplicate_columns(columns_to_read + extra)
    if read_format == "csv" and csv_schema and projection is None:
        projection = pl.scan_csv(data_path, schema_overrides=csv_schema)
    if projection is not None:
        data = (
            projection.select(columns_to_read) if columns_to_read else projection
        ).collect()
    else:
        data = read_data(data_path, read_format, columns=columns_to_read)
    if SPLIT_VALUE_COLUMN in data.columns:
        raise ValueError(
            f"Input column name {SPLIT_VALUE_COLUMN!r} is reserved for "
            "value-cutoff preprocessing"
        )

    configured_curriculum_columns = curriculum_columns(curriculum_column)
    for column in configured_curriculum_columns:
        if column not in data.columns:
            raise ValueError(f"curriculum_column '{column}' not found in {data_path}")
    data = data.rename(
        {
            column: curriculum_storage_column(column)
            for column in configured_curriculum_columns
        }
    )

    if mask_column is not None and mask_column not in data.columns:
        raise ValueError(f"mask_column '{mask_column}' not found in {data_path}")

    actions = nullable_actions or set()
    observations = (
        set(_get_data_columns(data, mask_column))
        - actions
        - set(extra)
        - {INCOMING_ACTION_PRESENT}
    )
    hidden = (
        mask_expression(data[mask_column], data.schema[mask_column], mask_column)
        if mask_column
        else pl.lit(False)
    )
    invalid = []
    for name in data.columns:
        if name in extra:
            continue
        missing = pl.col(name).is_null()
        if name in actions:
            missing &= pl.col("itemPosition") != 0
        elif name in observations and name != split_column:
            missing &= ~hidden
        invalid.append(missing.alias(name))
    if data.select(pl.any_horizontal(invalid).any()).item():
        counts = data.select(expr.sum() for expr in invalid).row(0, named=True)
        raise InputError(
            _invalid_value_counts("Invalid null values", data_path, counts)
        )

    if selected_columns:
        selected_columns_filtered = [
            (
                curriculum_storage_column(col)
                if col in configured_curriculum_columns
                else col
            )
            for col in selected_columns
            if col not in INPUT_METADATA_COLUMNS
        ]
        columns_to_select = list(INPUT_METADATA_COLUMNS) + selected_columns_filtered
        if mask_column is not None and mask_column in data.columns:
            columns_to_select.append(mask_column)
        columns_to_select.extend(extra)
        columns_to_select.extend(curriculum_storage_columns(data.columns))
        if split_column is not None:
            columns_to_select.append(split_column)
        data = data.select(_deduplicate_columns(columns_to_select))

    if max_rows:
        data = data.slice(0, int(max_rows))

    output_split_column = selected_columns is None or split_column in selected_columns
    if cutoff:
        data = cutoff.normalize(data, data_path)
    unsupported_temporal_columns = [
        column
        for column, dtype in data.schema.items()
        if isinstance(dtype, (pl.Date, pl.Datetime, pl.Time, pl.Duration))
        and column != split_column
        and column not in extra
    ]
    if unsupported_temporal_columns:
        raise InputError(
            "Timestamp columns are only supported as the value_cutoff "
            f"split_column; found {brief(unsupported_temporal_columns)} in {data_path}"
        )
    if split_column is not None and not output_split_column:
        data = data.drop(split_column)

    # Discard masked measurements before dtype, finiteness and label checks.
    # Split coordinates above still use their original values.
    if mask_column:
        data = data.with_columns(
            pl.when(~hidden).then(pl.col(name)).alias(name)
            for name in data.columns
            if name in observations
        )

    float_columns = [
        column
        for column, dtype in data.schema.items()
        if column not in extra
        and isinstance(dtype, (pl.Float16, pl.Float32, pl.Float64))
    ]
    non_finite_counts = (
        data.select(
            [
                pl.col(column).is_finite().not_().sum().alias(column)
                for column in float_columns
            ]
        ).row(0, named=True)
        if float_columns
        else {}
    )
    non_finite_counts = {
        column: count for column, count in non_finite_counts.items() if count > 0
    }
    if non_finite_counts:
        raise InputError(
            _invalid_value_counts(
                "Non-finite real values", data_path, non_finite_counts
            )
        )
    for column in curriculum_storage_columns(data.columns):
        position_dtype = data.schema[column]
        if not position_dtype.is_integer():
            raise ValueError(
                f"{column} must have an integer dtype in {data_path}; "
                f"found {position_dtype}."
            )
        data = data.with_columns(pl.col(column).cast(pl.Int64))

    try:
        data = _validate_sequence_coordinates(data, data_path, sort_rows)
    except ValueError as error:
        if "duplicate" in str(error):
            source_schema = (
                projection
                if projection is not None
                else pl.scan_csv(data_path)
                if read_format == "csv"
                else pl.scan_parquet(data_path)
            ).collect_schema()
            if "subItemPosition" in source_schema:
                raise ValueError(
                    f"{error}. For repeated child rows, explicitly configure depth_layouts with position_column: subItemPosition"
                ) from error
        raise

    return data


def _invalid_value_counts(label, path, counts):
    affected = {name: count for name, count in counts.items() if count}
    examples = brief(affected, render=lambda name: f"{name}={affected[name]}")
    return f"{label} in {path} (total: {sum(affected.values())}). Counts by column: {examples}"


def _process_batches_multiple_files_inner(
    plan, reader, num_workers, process_id, file_paths
):
    """Apply the fitted transform and write each file in this worker's shard."""
    config = plan.config
    outputs = []
    if not file_paths:
        raise ValueError("No files found to process.")
    pad_width = len(str(len(file_paths) - 1))
    with (
        _create_preprocess_pool(num_workers) if num_workers > 1 else nullcontext()
    ) as pool:
        for index, (_, data) in enumerate(reader.read(file_paths, sort_rows=True)):
            file_index = str(index).zfill(pad_width)
            name = f"{plan.name}-{process_id}-{file_index}"
            file_plan = plan.named(name)
            shards = _process_batches_single_file(file_plan, data, num_workers, pool)
            if config.merge_output:
                paths = file_plan.intermediate_paths
                merge_window_outputs(
                    cast(list[list[str]], shards), paths, config.write_format
                )
                outputs.append(paths)
            else:
                outputs.extend(shards)
    return outputs


@beartype
def _process_batches_single_file(
    plan: WindowWritePlan,
    data: pl.DataFrame,
    num_workers: Optional[int],
    worker_pool: Optional[Any] = None,
) -> list[list[str] | list[dict]]:
    """Split one file into worker batches and preprocess them."""
    config = plan.config
    if config.split_method == "value_cutoff" and data.height > 1:
        sequence_ids = data.get_column("sequenceId").to_numpy()
        values = data.get_column(SPLIT_VALUE_COLUMN).to_numpy()
        if np.any((sequence_ids[1:] == sequence_ids[:-1]) & (values[1:] < values[:-1])):
            raise ValueError(
                "split_column values must be non-decreasing within each sequence"
            )
    num_workers = num_workers or multiprocessing.cpu_count()
    sequence_count = len(_sequence_run_bounds(data)[0])
    maximum_batches = data.height if config.allow_sequence_splitting else sequence_count
    num_workers = min(num_workers, maximum_batches)
    if config.allow_sequence_splitting and num_workers > sequence_count:
        raise ValueError(
            "Splitting sequences across worker batches can produce invalid windows "
            f"(effective num_workers={num_workers}, sequences={sequence_count}). "
            "Set allow_sequence_splitting=False or reduce num_workers "
            f"to at most {sequence_count}."
        )
    batch_limits = get_batch_limits(data, num_workers, config.allow_sequence_splitting)
    valid_batch_limits = [(s, e) for s, e in batch_limits if (e - s) > 0]
    batches = [
        (plan, process_id, data.slice(start, end - start))
        for process_id, (start, end) in enumerate(valid_batch_limits)
    ]

    if len(batches) == 1:
        return [preprocess_batch(*batches[0])]
    if worker_pool is not None:
        return worker_pool.starmap(preprocess_batch, batches)
    with _create_preprocess_pool(len(batches)) as pool:
        return pool.starmap(preprocess_batch, batches)


@beartype
def get_batch_limits(
    data: pl.DataFrame, n_batches: int, allow_sequence_splitting: bool
) -> list[tuple[int, int]]:
    """Split rows into batches without crossing sequenceId boundaries unless allowed."""
    if n_batches <= 0:
        raise ValueError("n_batches must be positive.")
    if data.is_empty():
        raise ValueError("Cannot split an empty dataset into batches.")

    sequence_ids = data.get_column("sequenceId").to_numpy()
    sequence_start_indices = np.concatenate(
        [[0], np.where(sequence_ids[1:] != sequence_ids[:-1])[0] + 1]
    )
    sequence_boundaries = np.concatenate([sequence_start_indices, [data.shape[0]]])
    sequence_count = len(sequence_start_indices)

    if n_batches > sequence_count:
        if not allow_sequence_splitting:
            raise ValueError(
                "Cannot create more non-empty batches than there are sequences without "
                "splitting a sequence."
            )

        original_lengths = np.diff(sequence_boundaries)
        pieces = np.ones(len(original_lengths), dtype=int)

        for _ in range(n_batches - sequence_count):
            largest_piece_idx = int(np.argmax(original_lengths / pieces))
            pieces[largest_piece_idx] += 1

        if np.any(pieces > original_lengths):
            raise ValueError(
                "Cannot split further: sequences are too short to reach the "
                "requested number of non-empty batches."
            )

        new_boundaries = []
        for start, length, num_pieces in zip(
            sequence_boundaries[:-1], original_lengths, pieces
        ):
            # Calculate evenly spaced boundaries within this sequence
            splits = start + np.round(np.linspace(0, length, num_pieces + 1)).astype(
                int
            )

            if not new_boundaries:
                new_boundaries.extend(splits)
            else:
                new_boundaries.extend(
                    splits[1:]
                )  # Avoid duplicating the shared boundary

        sequence_boundaries = np.array(new_boundaries)

    limits = [0]
    available = sequence_boundaries[1:]
    ideal_limits = np.linspace(0, data.height, n_batches + 1)[1:-1]
    for batch, target in enumerate(ideal_limits, start=1):
        # Reserve one end boundary for each remaining batch.
        remaining = n_batches - batch
        candidates = available[:-remaining]
        index = bisect_left(candidates, target)
        if index and (
            index == len(candidates)
            or target - candidates[index - 1] <= candidates[index] - target
        ):
            index -= 1
        limits.append(int(candidates[index]))
        available = available[index + 1 :]
    limits.append(data.height)
    return list(zip(limits[:-1], limits[1:]))


@beartype
def _sequence_run_bounds(batch: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return contiguous sequence run starts and stops for an ordered batch."""
    if batch.is_empty():
        empty = np.array([], dtype=np.int64)
        return empty, empty

    sequence_ids = batch.get_column("sequenceId").to_numpy()
    starts = np.concatenate(
        (
            np.array([0], dtype=np.int64),
            np.flatnonzero(sequence_ids[1:] != sequence_ids[:-1]).astype(np.int64) + 1,
        )
    )
    stops = np.concatenate((starts[1:], np.array([len(sequence_ids)], dtype=np.int64)))
    return starts, stops


def _batch_to_arrays(batch: pl.DataFrame, data_columns: list[str]) -> BatchArrays:
    """Convert a worker batch to NumPy once for all sequence extractions."""
    starts, stops = _sequence_run_bounds(batch)
    curriculum_value_columns = curriculum_storage_columns(batch.columns)
    return BatchArrays(
        sequence_ids=batch.get_column("sequenceId").to_numpy(),
        item_positions=batch.get_column("itemPosition").to_numpy(),
        values={column: batch.get_column(column).to_numpy() for column in data_columns},
        curriculum_values={
            column: batch.get_column(column).to_numpy()
            for column in curriculum_value_columns
        },
        split_values=(
            batch.get_column(SPLIT_VALUE_COLUMN).to_numpy()
            if SPLIT_VALUE_COLUMN in batch.columns
            else None
        ),
        run_starts=starts,
        run_stops=stops,
    )


@beartype
def process_and_write_sequence_windows_pt(
    windows: list[SequenceWindows],
    path: str,
    column_data_types: dict[str, str],
) -> None:
    """Write dense sequence windows directly as a packed PT payload."""
    windows = [sequence for sequence in windows if sequence.n_samples > 0]
    if not windows:
        return

    feature_names = list(windows[0].values)
    curriculum_value_columns = windows[0].curriculum_columns
    for sequence in windows:
        if list(sequence.values) != feature_names:
            raise ValueError("All accumulated sequences must have the same features")
        if sequence.curriculum_columns != curriculum_value_columns:
            raise ValueError(
                "All accumulated sequences must have the same curriculum columns"
            )
        if bool(sequence.sample_positions is not None) != bool(
            curriculum_value_columns
        ):
            raise ValueError(
                "Sample positions must be present exactly when curriculum columns "
                "are configured"
            )

    sequence_ids = np.concatenate(
        [
            np.full(sequence.n_samples, sequence.sequence_id, dtype=np.int64)
            for sequence in windows
        ]
    )
    subsequence_ids = np.concatenate([sequence.subsequence_ids for sequence in windows])
    start_item_positions = np.concatenate(
        [sequence.start_item_positions for sequence in windows]
    )
    left_pad_lengths = np.concatenate(
        [sequence.left_pad_lengths for sequence in windows]
    )
    split_start_item_positions = np.concatenate(
        [sequence.split_start_item_positions for sequence in windows]
    )
    split_end_item_positions = np.concatenate(
        [sequence.split_end_item_positions for sequence in windows]
    )
    sample_positions = (
        np.concatenate(
            [
                sequence.sample_positions
                for sequence in windows
                if sequence.sample_positions is not None
            ]
        )
        if curriculum_value_columns
        else None
    )

    sort_order = None
    if sample_positions is not None:
        sort_keys = [
            sample_positions[:, index] for index in range(sample_positions.shape[1])
        ]
        sort_keys.extend((sequence_ids, subsequence_ids))
        candidate_order = np.lexsort(tuple(reversed(sort_keys)))
        if not np.array_equal(candidate_order, np.arange(len(candidate_order))):
            sort_order = candidate_order

    def ordered(values: np.ndarray) -> np.ndarray:
        return (
            values if sort_order is None else np.ascontiguousarray(values[sort_order])
        )

    sequence_ids_tensor = torch.from_numpy(ordered(sequence_ids))
    subsequence_ids_tensor = torch.from_numpy(ordered(subsequence_ids))
    start_item_positions_tensor = torch.from_numpy(ordered(start_item_positions))
    left_pad_lengths_tensor = torch.from_numpy(ordered(left_pad_lengths))
    split_start_item_positions_tensor = torch.from_numpy(
        ordered(split_start_item_positions)
    )
    split_end_item_positions_tensor = torch.from_numpy(
        ordered(split_end_item_positions)
    )
    sample_positions_tensor = (
        torch.from_numpy(ordered(sample_positions))
        if sample_positions is not None
        else None
    )
    if sample_positions_tensor is not None and len(curriculum_value_columns) == 1:
        sample_positions_tensor = sample_positions_tensor[:, 0]

    sequences_dict = {}
    observation_mask = None
    for column in feature_names:
        values = np.concatenate([sequence.values[column] for sequence in windows])
        tensor = torch.from_numpy(ordered(values))
        if column == OBSERVATION_MASK:
            observation_mask = tensor
            continue
        target_dtype = _torch_dtype_for_column(column_data_types[column])
        sequences_dict[column] = (
            tensor if tensor.dtype == target_dtype else tensor.to(dtype=target_dtype)
        )

    logger.info(f"Writing preprocessed data to '{path}'...")
    save_pt_payload(
        StoredTensorBatch(
            sequences_dict,
            sequence_ids_tensor,
            subsequence_ids_tensor,
            start_item_positions_tensor,
            left_pad_lengths_tensor,
            split_start_item_positions=split_start_item_positions_tensor,
            split_end_item_positions=split_end_item_positions_tensor,
            sample_positions=sample_positions_tensor,
            observation_mask=observation_mask,
            curriculum_columns=tuple(
                source_curriculum_column(column) for column in curriculum_value_columns
            ),
        ),
        path,
    )


@beartype
def _write_accumulated_windows_pt(
    windows_to_write: list[SequenceWindows],
    split_path: str,
    process_id: int,
    file_index_str: str,
    target_dir: str,
    col_types: dict[str, str],
) -> str:
    """Write one accumulated PT shard without constructing long-format rows."""
    split_path_batch_seq = split_path.replace(
        ".pt", f"-{process_id}-{file_index_str}.pt"
    )
    out_path = insert_top_folder(split_path_batch_seq, target_dir)
    process_and_write_sequence_windows_pt(windows_to_write, out_path, col_types)
    return out_path


def _window_shard_summary(windows: list[SequenceWindows]) -> dict[str, Any]:
    """Return metadata that can be recorded without rereading a shard."""
    target_valid_from_histogram: Counter[int] = Counter()
    sample_count = 0
    for sequence in windows:
        sample_count += sequence.n_samples
        target_valid_from_histogram.update(
            max(int(left_pad), int(split_start - start))
            for left_pad, start, split_start in zip(
                sequence.left_pad_lengths,
                sequence.start_item_positions,
                sequence.split_start_item_positions,
            )
        )
    return {
        "samples": sample_count,
        "target_valid_from_histogram": {
            str(value): count for value, count in target_valid_from_histogram.items()
        },
    }


@beartype
def _write_accumulated_windows_parquet(
    windows_to_write: list[SequenceWindows],
    split_path: str,
    process_id: int,
    file_index_str: str,
    target_dir: str,
    schema: Any,
) -> str:
    """Write dense windows through the compatibility long-format Parquet adapter."""
    combined_df = _sequence_windows_to_long_dataframe(windows_to_write, schema)
    curriculum_value_columns = curriculum_storage_columns(combined_df.columns)
    if curriculum_value_columns:
        combined_df = combined_df.sort(
            [
                *curriculum_value_columns,
                "sequenceId",
                "subsequenceId",
                "inputCol",
            ]
        )
    split_path_batch_seq = split_path.replace(
        ".parquet", f"-{process_id}-{file_index_str}.parquet"
    )
    out_path = insert_top_folder(split_path_batch_seq, target_dir)
    combined_df.write_parquet(out_path)
    return out_path


class _MergedLongOutputWriters:
    """Bounded append-only worker outputs for merged CSV/Parquet preprocessing."""

    def __init__(
        self,
        split_paths: list[str],
        process_id: int,
        target_dir: str,
        write_format: str,
        schema: Any,
    ) -> None:
        self.write_format = write_format
        self.schemas = (
            schema if isinstance(schema, list) else [schema] * len(split_paths)
        )
        self.paths = [
            insert_top_folder(
                str(path.with_stem(f"{path.stem}-{process_id}")), target_dir
            )
            for path in map(Path, split_paths)
        ]
        self._writers: dict[int, Any] = {}
        for group, path in enumerate(self.paths):
            if write_format == "parquet":
                self._writers[group] = pq.ParquetWriter(
                    path,
                    schema=pl.DataFrame(schema=self.schemas[group]).to_arrow().schema,
                    compression="snappy",
                )
            elif write_format == "csv":
                file = open(path, "wb")
                pl.DataFrame(schema=self.schemas[group]).write_csv(
                    file, include_header=True
                )
                self._writers[group] = file
            else:
                raise ValueError(
                    f"Merged output does not support write format {write_format!r}"
                )

    def append(self, group: int, windows: list[SequenceWindows]) -> None:
        if not windows:
            return
        data = _sequence_windows_to_long_dataframe(windows, self.schemas[group])
        if self.write_format == "parquet":
            self._writers[group].write_table(data.to_arrow())
        else:
            data.write_csv(self._writers[group], include_header=False)

    def close(self) -> None:
        for writer in self._writers.values():
            writer.close()


def _schema_for_split(schema: Any, width: int) -> Any:
    if not isinstance(schema, dict):
        return schema
    position_type = next(
        (dtype for key, dtype in schema.items() if key.isdigit()), None
    )
    return {
        **{key: dtype for key, dtype in schema.items() if not key.isdigit()},
        **{str(i): position_type for i in range(width - 1, -1, -1)},
    }


@beartype
def preprocess_batch(
    plan: WindowWritePlan, process_id: int, batch: pl.DataFrame
) -> list[str] | list[dict]:
    """Extract and write all split windows for one batch."""
    config = plan.config
    # Window the mask with the same placement, padding and sort as every feature.
    # Long tables keep a reserved row per window. PT stores it as boolean metadata.
    columns = plan.columns
    if config.mask_column:
        batch = batch.rename({config.mask_column: OBSERVATION_MASK})
        columns = [*columns, OBSERVATION_MASK]
    batch_arrays = _batch_to_arrays(batch, columns)
    split_schemas = [
        _schema_for_split(plan.schema, width) for width in plan.windows.widths
    ]
    sequence_count = len(batch_arrays.run_starts)

    def extract_for_run(
        run_start: int, run_stop: int
    ) -> dict[int, Optional[SequenceWindows]]:
        sequence = int(batch_arrays.sequence_ids[run_start])
        curriculum = batch_arrays.curriculum(run_start, run_stop)
        windows = {}
        for split, interval in batch_arrays.ranges(
            run_start, run_stop, plan.windows, plan.assignments
        ):
            placement = interval.placement()
            samples = (
                placement.curriculum(curriculum, interval.first, sequence)
                if curriculum
                else None
            )
            windows[split] = _dense_windows(
                batch_arrays, run_start, run_stop, placement, samples, columns
            )
        return windows

    writers = (
        _MergedLongOutputWriters(
            plan.split_paths,
            process_id,
            plan.target_dir,
            config.write_format,
            split_schemas,
        )
        if config.merge_output
        else None
    )
    file_indices = [0] * len(plan.split_paths)
    shard_paths = []
    pad_width = len(str(max(1, sequence_count)))
    windows_by_split: list[list[SequenceWindows]] = [[] for _ in plan.split_paths]
    buffered_bytes = [0] * len(plan.split_paths)

    def flush(group: int) -> None:
        pending = windows_by_split[group]
        if not pending:
            return
        if writers is not None:
            writers.append(group, pending)
        else:
            file_index = str(file_indices[group]).zfill(pad_width)
            if config.write_format == "pt":
                path = _write_accumulated_windows_pt(
                    pending,
                    plan.split_paths[group],
                    process_id,
                    file_index,
                    plan.target_dir,
                    plan.col_types,
                )
            else:
                path = _write_accumulated_windows_parquet(
                    pending,
                    plan.split_paths[group],
                    process_id,
                    file_index,
                    plan.target_dir,
                    split_schemas[group],
                )
            file_indices[group] += 1
            shard_paths.append(
                {"path": Path(path).name, **_window_shard_summary(pending)}
            )
        pending.clear()
        buffered_bytes[group] = 0

    try:
        for run_start, run_stop in zip(batch_arrays.run_starts, batch_arrays.run_stops):
            windows = extract_for_run(int(run_start), int(run_stop))
            for group, split_windows in windows.items():
                if split_windows is None or not split_windows.n_samples:
                    continue
                windows_by_split[group].append(split_windows)
                buffered_bytes[group] += _sequence_windows_nbytes(split_windows)
                if (
                    len(windows_by_split[group]) >= config.batches_per_file
                    or buffered_bytes[group] >= MAX_WINDOW_BUFFER_BYTES
                ):
                    flush(group)
        for group in range(len(plan.split_paths)):
            flush(group)
    finally:
        if writers is not None:
            writers.close()
    return writers.paths if writers is not None else shard_paths


def _dense_windows(batch, start, stop, placement, samples, columns):
    first = int(batch.item_positions[start])
    count = len(placement.starts)
    return SequenceWindows(
        sequence_id=int(batch.sequence_ids[start]),
        subsequence_ids=np.arange(count, dtype=np.int64),
        start_item_positions=placement.starts,
        left_pad_lengths=placement.padding,
        split_start_item_positions=np.full(count, placement.low, dtype=np.int64),
        split_end_item_positions=np.full(count, placement.high, dtype=np.int64),
        values={
            column: placement.gather(batch.values[column][start:stop], first)
            for column in columns
        },
        curriculum_columns=tuple(batch.curriculum_values),
        sample_positions=samples,
    )


def _sequence_windows_to_long_dataframe(
    windows: list[SequenceWindows], schema: Any
) -> pl.DataFrame:
    """Convert a bounded collection of dense windows in one Polars construction."""
    if not windows:
        return pl.DataFrame(schema=schema)

    feature_names = list(windows[0].values)
    feature_count = len(feature_names)
    window_length = next(iter(windows[0].values.values())).shape[1]
    required_schema_columns = {
        "startItemPosition",
        "splitStartItemPosition",
        "splitEndItemPosition",
    }
    schema_columns = set(schema) if isinstance(schema, dict) else set(schema.names)
    missing_schema_columns = required_schema_columns - schema_columns
    if missing_schema_columns:
        raise InputError(
            "Preprocessed window schema is missing required position columns: "
            f"{brief(sorted(missing_schema_columns))}"
        )
    output_parts: dict[str, list[np.ndarray]] = {
        "sequenceId": [],
        "subsequenceId": [],
        "startItemPosition": [],
        "leftPadLength": [],
        "splitStartItemPosition": [],
        "splitEndItemPosition": [],
        "inputCol": [],
    }
    for column in windows[0].curriculum_columns:
        output_parts[column] = []
    value_parts = []

    for sequence in windows:
        row_count = sequence.n_samples * feature_count
        output_parts["sequenceId"].append(
            np.full(row_count, sequence.sequence_id, dtype=np.int64)
        )
        output_parts["subsequenceId"].append(
            np.repeat(sequence.subsequence_ids, feature_count)
        )
        output_parts["startItemPosition"].append(
            np.repeat(sequence.start_item_positions, feature_count)
        )
        output_parts["leftPadLength"].append(
            np.repeat(sequence.left_pad_lengths, feature_count)
        )
        output_parts["splitStartItemPosition"].append(
            np.repeat(sequence.split_start_item_positions, feature_count)
        )
        output_parts["splitEndItemPosition"].append(
            np.repeat(sequence.split_end_item_positions, feature_count)
        )
        output_parts["inputCol"].append(
            np.tile(np.asarray(feature_names), sequence.n_samples)
        )
        if sequence.sample_positions is not None:
            for column_index, column in enumerate(sequence.curriculum_columns):
                output_parts[column].append(
                    np.repeat(sequence.sample_positions[:, column_index], feature_count)
                )
        value_parts.append(
            np.stack(
                [sequence.values[column] for column in feature_names], axis=1
            ).reshape(row_count, window_length)
        )

    output: dict[str, Any] = {
        column: np.concatenate(parts) for column, parts in output_parts.items()
    }
    flattened_values = np.concatenate(value_parts)
    for offset, column in enumerate([str(i) for i in range(window_length - 1, -1, -1)]):
        output[column] = flattened_values[:, offset]
    output = {
        column: values for column, values in output.items() if column in schema_columns
    }
    return pl.DataFrame(output, schema=schema)


@beartype
def insert_top_folder(path: str, folder_name: str) -> str:
    """Insert folder_name before the basename."""
    components = os.path.split(path)
    new_components = list(components[:-1]) + [folder_name] + [components[-1]]
    return os.path.join(*new_components)


def merge_window_outputs(
    shards: list[list[str]], destinations: list[str], write_format: str
) -> None:
    """Merge each split in worker order, then release the intermediate files."""
    for destination, paths in zip(destinations, zip(*shards, strict=True), strict=True):
        logger.info(f"writing to: {destination}")
        if write_format == "csv":
            with open(destination, "wb") as stream:
                subprocess.run(["csvstack", *paths], stdout=stream, check=True)
        else:
            combine_parquet_files(list(paths), destination)
    for paths in shards:
        for path in paths:
            os.remove(path)


@beartype
def combine_parquet_files(files: list[str], out_path: str) -> None:
    """Stream-concatenate Parquet files with the first file schema."""
    schema = pq.ParquetFile(files[0]).schema_arrow
    with pq.ParquetWriter(out_path, schema=schema, compression="snappy") as writer:
        for file in files:
            parquet_file = pq.ParquetFile(file)
            for batch in parquet_file.iter_batches(batch_size=262_144):
                writer.write_batch(batch)
