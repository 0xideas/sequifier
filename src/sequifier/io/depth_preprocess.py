"""Ordered, bounded preprocessing for one repeated-row depth layout."""

import heapq
import math
import pickle
import tempfile
from collections import Counter, deque
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Generator

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from loguru import logger

from sequifier.config.column_names import INCOMING_ACTION_PRESENT, OBSERVATION_MASK
from sequifier.config.depth_layout import (
    DepthLayoutModel,
    DepthLayoutRegistryModel,
    depth_mask_metadata_key,
)
from sequifier.diagnostics import InputError, brief
from sequifier.helpers import PANDAS_TO_TORCH_TYPES
from sequifier.io.feature_fitting import (
    FeatureStatistics,
    FittedColumns,
    FittingRules,
    cast_input_columns,
    mask_expression,
    validate_cardinality_columns,
    validate_cardinality_values,
    validate_declared_column_roles,
)
from sequifier.io.pt_payload import (
    StoredTensorBatch,
    concatenate_pt_batches,
    save_pt_payload,
)
from sequifier.io.sample_order import curriculum_columns
from sequifier.planning.artifacts import ProjectFiles, require_same_inputs
from sequifier.trajectory.row_layout import ACTION_METADATA


@dataclass
class RawItem:
    sequence_id: int
    position: int
    rows: list[dict]
    source: str


_MERGE_FAN_IN = 32


def _parquet_batches(path, *, columns, row_groups, batch_size):
    """Keep the reader local to this stream so a later build can replace the source."""
    with pq.ParquetFile(path) as source:
        yield from source.iter_batches(
            batch_size=batch_size,
            row_groups=row_groups,
            columns=columns,
            use_threads=False,
        )


def _file_items(
    filename: str,
    read_format: str,
    columns: list[str],
    capacity: int,
    stop_key: tuple[int, int] | None = None,
    row_groups: list[int] | None = None,
    sequence_id: int | None = None,
    projection: pl.LazyFrame | None = None,
    csv_schema: dict | None = None,
) -> Generator[RawItem, None, None]:
    """Yield complete items, checking order even across read batch boundaries."""

    def source_rows():
        if projection is not None:
            for batch in projection.select(columns).collect_batches(chunk_size=1024):
                yield from batch.iter_rows(named=True)
        elif read_format == "csv":
            frame = pl.scan_csv(filename, schema_overrides=csv_schema).select(columns)
            try:
                collect_batches = frame.collect_batches
            except AttributeError:
                reader = pl.read_csv_batched(
                    filename,
                    columns=columns,
                    batch_size=1024,
                    schema_overrides=csv_schema,
                )
                while batches := reader.next_batches(1):
                    for batch in batches:
                        yield from batch.iter_rows(named=True)
            else:
                for batch in collect_batches(chunk_size=1024):
                    yield from batch.iter_rows(named=True)
        else:
            for batch in _parquet_batches(
                filename, columns=columns, row_groups=row_groups, batch_size=1024
            ):
                yield from batch.to_pylist()

    current_key = None
    rows = []
    with closing(source_rows()) as input_rows:
        for row in input_rows:
            key = (
                _coordinate(row["sequenceId"], "sequenceId"),
                _coordinate(row["itemPosition"], "itemPosition"),
            )
            if sequence_id is not None and key[0] != sequence_id:
                continue
            if stop_key is not None and key > stop_key:
                break
            if current_key is not None and key != current_key:
                if key < current_key:
                    raise ValueError(
                        f"{filename}: depth item coordinates must increase; "
                        f"{key} follows {current_key}"
                    )
                yield RawItem(*current_key, rows, filename)
                rows = []
            current_key = key
            rows.append(row)
            if len(rows) > capacity:
                raise ValueError(f"Item {key} exceeds depth capacity")
        if current_key is not None:
            yield RawItem(*current_key, rows, filename)


def _merge_streams(
    streams: list[Generator[RawItem, None, None]],
) -> Generator[RawItem, None, None]:
    """Merge at most one bounded batch per input stream."""
    heap = []
    try:
        for index, stream in enumerate(streams):
            item = next(stream, None)
            if item is not None:
                heapq.heappush(heap, (item.sequence_id, item.position, index, item))
        previous = None
        while heap:
            sid, pos, index, item = heapq.heappop(heap)
            if previous is not None and (sid, pos) == (
                previous.sequence_id,
                previous.position,
            ):
                raise ValueError(
                    f"Depth item {(sid, pos)} appears in both "
                    f"{previous.source} and {item.source}"
                )
            previous = item
            yield item
            following = next(streams[index], None)
            if following is not None:
                heapq.heappush(
                    heap,
                    (following.sequence_id, following.position, index, following),
                )
    finally:
        for stream in streams:
            stream.close()


def _run_items(path: Path) -> Generator[RawItem, None, None]:
    with path.open("rb") as file:
        while True:
            try:
                yield pickle.load(file)
            except EOFError:
                return


def _merged_items(
    files: list[str],
    read_format: str,
    columns: list[str],
    capacity: int,
    stop_key: tuple[int, int] | None = None,
    projection: pl.LazyFrame | None = None,
    csv_schema: dict | None = None,
) -> Generator[RawItem, None, None]:
    if projection is not None:
        yield from _file_items(
            files[0], read_format, columns, capacity, stop_key, projection=projection
        )
        return
    streams = [
        _file_items(
            path, read_format, columns, capacity, stop_key, csv_schema=csv_schema
        )
        for path in files
    ]
    yield from _bounded_merge(streams)


def _bounded_merge(streams):
    """Merge lazy generators, spilling only beyond the open-file limit."""
    if len(streams) <= _MERGE_FAN_IN:
        yield from _merge_streams(streams)
        return
    with tempfile.TemporaryDirectory(prefix="depth-merge-") as directory:
        paths = []
        for start in range(0, len(streams), _MERGE_FAN_IN):
            path = Path(directory) / f"first-{start}.run"
            with path.open("wb") as file:
                for item in _merge_streams(streams[start : start + _MERGE_FAN_IN]):
                    pickle.dump(item, file, protocol=pickle.HIGHEST_PROTOCOL)
            paths.append(path)
        generation = 0
        while len(paths) > _MERGE_FAN_IN:
            next_paths = []
            for start in range(0, len(paths), _MERGE_FAN_IN):
                path = Path(directory) / f"stage-{generation}-{start}.run"
                with path.open("wb") as file:
                    for item in _merge_streams(
                        [
                            _run_items(source)
                            for source in paths[start : start + _MERGE_FAN_IN]
                        ]
                    ):
                        pickle.dump(item, file, protocol=pickle.HIGHEST_PROTOCOL)
                next_paths.append(path)
            for path in paths:
                path.unlink()
            paths = next_paths
            generation += 1
        yield from _merge_streams([_run_items(path) for path in paths])


def _coordinate(value, name):
    assert isinstance(value, int) and not isinstance(
        value, bool
    ), f"{name} must be a non-null integer; found {type(value).__name__}."
    assert -(2**63) <= value < 2**63, f"{name} must fit signed Int64; found {value}."
    return value


@dataclass
class _RowGroupAudit:
    index: int
    first: tuple[int, int]
    last: tuple[int, int]
    first_item_rows: int
    last_item_rows: int
    counts: dict[int, int]
    first_positions: dict[int, int]


def _audit_parquet_row_group(job):
    path, index, capacity = job
    counts = Counter()
    first_positions = {}
    first = last = None
    current_rows = 0
    first_item_rows = 0
    for batch in _parquet_batches(
        path,
        row_groups=[index],
        columns=["sequenceId", "itemPosition"],
        batch_size=8192,
    ):
        ids, positions = (column.to_pylist() for column in batch.columns)
        for raw_sid, raw_pos in zip(ids, positions):
            key = (
                _coordinate(raw_sid, "sequenceId"),
                _coordinate(raw_pos, "itemPosition"),
            )
            if first is None:
                first = key
            if key != last:
                if last is not None:
                    if key < last:
                        raise ValueError(
                            f"{path}: depth item coordinates must increase; "
                            f"{key} follows {last}"
                        )
                    if key[0] == last[0] and key[1] != last[1] + 1:
                        raise ValueError(
                            f"itemPosition must be continuous within sequence {key[0]}"
                        )
                    if first_item_rows == 0:
                        first_item_rows = current_rows
                counts[key[0]] += 1
                first_positions.setdefault(key[0], key[1])
                current_rows = 0
            current_rows += 1
            if current_rows > capacity:
                raise ValueError(f"Item {key} exceeds depth capacity")
            last = key
    if first is None or last is None:
        raise ValueError(f"Empty Parquet row group {index} in {path}")
    return _RowGroupAudit(
        index,
        first,
        last,
        first_item_rows or current_rows,
        current_rows,
        dict(counts),
        first_positions,
    )


def _audit_parquet_groups(path, capacity, num_workers, group_count):
    """Count complete items in parallel, joining row groups at item boundaries."""
    from sequifier.preprocess import _create_preprocess_pool

    logger.info(
        "Depth audit: {} Parquet row groups across {} workers",
        group_count,
        min(num_workers, group_count),
    )
    jobs = ((path, index, capacity) for index in range(group_count))
    with _create_preprocess_pool(min(num_workers, group_count)) as pool:
        audits = list(pool.imap(_audit_parquet_row_group, jobs))
    counts = Counter()
    first_positions = {}
    groups = []
    previous = None
    trailing_rows = 0
    for audit in audits:
        if previous is not None:
            if audit.first < previous.last:
                raise ValueError(
                    f"{path}: depth item coordinates must increase; "
                    f"{audit.first} follows {previous.last}"
                )
            if audit.first[0] == previous.last[0] and audit.first != previous.last:
                if audit.first[1] != previous.last[1] + 1:
                    raise ValueError(
                        "itemPosition must be continuous within sequence "
                        f"{audit.first[0]}"
                    )
            if audit.first == previous.last:
                if trailing_rows + audit.first_item_rows > capacity:
                    raise ValueError(f"Item {audit.first} exceeds depth capacity")
                counts[audit.first[0]] -= 1
                groups[-1].append(audit.index)
            else:
                groups.append([audit.index])
        else:
            groups.append([audit.index])
        counts.update(audit.counts)
        for sid, position in audit.first_positions.items():
            first_positions.setdefault(sid, position)
        trailing_rows = (
            trailing_rows + audit.first_item_rows
            if previous is not None
            and audit.first == previous.last
            and audit.first == audit.last
            else audit.last_item_rows
        )
        previous = audit
    return dict(counts), first_positions, groups, audits


@dataclass(frozen=True)
class _ObservationPolicy:
    """Apply one observation mask to every child while retaining arrival feedback."""

    mask_column: str | None = None
    actions: frozenset[str] = frozenset()

    def hidden(self, item: RawItem) -> bool:
        if self.mask_column is None:
            return False
        flag = item.rows[0][self.mask_column]
        if flag not in (0, 1):
            raise ValueError(f"{self.mask_column}: expected a boolean or 0/1 mask")
        if any(row[self.mask_column] != flag for row in item.rows[1:]):
            raise ValueError(
                f"{self.mask_column}: mask values disagree for outer item "
                f"{(item.sequence_id, item.position)}"
            )
        return bool(flag)

    def observed(self, name: str, hidden: bool) -> bool:
        return not hidden or name in self.actions or name == INCOMING_ACTION_PRESENT


def _validated_item_rows(
    item, columns, shallow, layout, curriculum_columns, policy=_ObservationPolicy()
):
    hidden = policy.hidden(item)
    values = []
    seen = set()
    sample_positions = set()
    for raw_row in item.rows:
        if curriculum_columns:
            sample_positions.add(
                tuple(
                    _coordinate(raw_row[column], column)
                    for column in curriculum_columns
                )
            )
        child = _coordinate(
            raw_row[layout.position_column],
            layout.position_column,
        )
        if not (
            layout.position_base
            <= child
            < layout.position_base + layout.max_depth_length
        ):
            raise ValueError(f"Depth position {child} is outside layout capacity")
        slot = child - layout.position_base
        if slot in seen:
            raise ValueError(
                f"Duplicate outer/depth coordinate "
                f"{(item.sequence_id, item.position, child)}"
            )
        seen.add(slot)
        raw = {}
        for column in columns:
            if not policy.observed(column, hidden):
                raw[column] = None
                continue
            value = raw_row[column]
            if value is None and column in policy.actions and item.position == 0:
                raw[column] = None
                continue
            if value is None or (isinstance(value, float) and not math.isfinite(value)):
                raise ValueError(
                    f"{column}: selected observations must be non-null and finite"
                )
            raw[column] = value
        if values and any(raw[c] != values[0][1][c] for c in shallow):
            raise ValueError(
                f"Shallow values disagree for outer item "
                f"{(item.sequence_id, item.position)}"
            )
        values.append((slot, raw))
    if not layout.allow_gaps and sorted(seen) != list(range(len(seen))):
        raise ValueError(
            f"Item {(item.sequence_id, item.position)} has forbidden depth gaps"
        )
    if len(sample_positions) > 1:
        raise ValueError(
            "Curriculum columns must be identical across repeated child rows "
            f"for outer item {(item.sequence_id, item.position)}"
        )
    return (
        sorted(values),
        next(iter(sample_positions)) if sample_positions else None,
        hidden,
    )


@dataclass(frozen=True)
class DepthProjection:
    name: str
    layout: DepthLayoutModel
    columns: list[str]
    mask_columns: tuple[str, ...] = ()

    def schema(self, source):
        layout = self.layout
        mask_key = depth_mask_metadata_key(self.name)
        if mask_key in source.names:
            raise ValueError(f"Raw child rows cannot also supply {mask_key}")
        fields = [
            pa.field(field.name, pa.list_(field.type))
            if field.name in layout.columns
            else field
            for field in source
            if field.name != layout.position_column
        ]
        return pa.schema([*fields, pa.field(mask_key, pa.list_(pa.bool_()))])

    def collapse(self, frame):
        """Group one episode's child rows before fitting or encoding its observations."""
        from itertools import groupby
        from operator import itemgetter

        layout = self.layout
        schema = self.schema(frame.to_arrow().schema)
        coordinates = {"sequenceId", "itemPosition", layout.position_column}
        shallow = [
            name
            for name in frame.columns
            if name not in coordinates and name not in layout.columns
        ]
        mask_key = depth_mask_metadata_key(self.name)
        policy = _ObservationPolicy()
        if self.mask_columns:
            flags = [
                mask_expression(frame[name], frame.schema[name], name)
                for name in self.mask_columns
            ]
            frame = frame.with_columns(pl.any_horizontal(flags).alias(OBSERVATION_MASK))
            policy = _ObservationPolicy(OBSERVATION_MASK)
        result = []
        for (sequence, position), raw in groupby(
            frame.iter_rows(named=True), key=itemgetter("sequenceId", "itemPosition")
        ):
            item = RawItem(sequence, position, list(raw), "policy depth")
            children, _, hidden = _validated_item_rows(
                item, layout.columns, (), layout, (), policy
            )
            row = {name: item.rows[0][name] for name in shallow}
            if any(
                any(child[name] != value for name, value in row.items())
                for child in item.rows[1:]
            ):
                raise ValueError(
                    f"Shallow values disagree for outer item {(sequence, position)}"
                )
            row.update(sequenceId=sequence, itemPosition=position)
            for column in layout.columns:
                values = [children[0][1][column]] * layout.max_depth_length
                for slot, child in children:
                    values[slot] = child[column]
                row[column] = values
            slots = set() if hidden else {slot for slot, _ in children}
            row[mask_key] = [slot in slots for slot in range(layout.max_depth_length)]
            result.append(row)
        return pl.from_arrow(pa.Table.from_pylist(result, schema=schema))


@dataclass(frozen=True)
class DepthFitPlan:
    layout: DepthLayoutModel
    columns: list[str]
    shallow: list[str]
    curriculum: tuple[str, ...]
    schema: dict
    configured_types: dict | None
    rules: FittingRules
    fit_end: dict[int, int]
    policy: _ObservationPolicy

    def observe_items(self, items):
        features = FeatureStatistics()
        for item in items:
            rows, _, hidden = _validated_item_rows(
                item,
                self.columns,
                self.shallow,
                self.layout,
                self.curriculum,
                self.policy,
            )
            end = self.fit_end.get(item.sequence_id)
            fitting = end is not None and item.position < end
            for name in self.columns if fitting else self.rules.cardinality:
                if not self.policy.observed(name, hidden):
                    continue
                values = (
                    [raw[name] for _, raw in rows]
                    if name in self.layout.columns
                    else [rows[0][1][name]]
                )
                if name in self.policy.actions and (
                    values[0] is None or item.rows[0].get(INCOMING_ACTION_PRESENT) == 0
                ):
                    continue
                frame = pl.DataFrame({name: values}, schema={name: self.schema[name]})
                if name in self.rules.cardinality:
                    validate_cardinality_values(
                        frame, {name: self.rules.cardinality[name]}
                    )
                if fitting:
                    frame = cast_input_columns(
                        frame, [name], self.configured_types, self.rules.discretization
                    )
                    features.observe(frame, [name], self.rules)
        return features

    def fit_file(self, read_format, required, stop, path):
        return self.observe_items(
            _file_items(path, read_format, required, self.layout.max_depth_length, stop)
        )

    def fit_parquet_group(self, path, required, group):
        return self.observe_items(
            _file_items(
                path,
                "parquet",
                required,
                self.layout.max_depth_length,
                row_groups=group,
            )
        )


@dataclass
class DepthItemEncoder:
    layout_name: str
    layouts: DepthLayoutRegistryModel
    features: FittedColumns
    shallow: list[str]
    curriculum: tuple[str, ...]
    schema: dict
    configured_types: dict
    normalize: bool
    cardinality: dict
    policy: _ObservationPolicy

    @property
    def layout(self):
        return self.layouts[self.layout_name]

    def encode(self, item):
        rows, curriculum, hidden = _validated_item_rows(
            item,
            self.features.data_columns,
            self.shallow,
            self.layout,
            self.curriculum,
            self.policy,
        )
        slots = [slot for slot, _ in rows]
        data = pl.DataFrame([raw for _, raw in rows], schema=self.schema)
        if self.policy.mask_column is not None:
            data = data.with_columns(pl.lit(hidden).alias(self.policy.mask_column))
        if self.features.feedback_columns:
            row = item.rows[0]
            flag = INCOMING_ACTION_PRESENT
            if flag in row and any(child[flag] != row[flag] for child in item.rows[1:]):
                raise ValueError(
                    f"{flag}: values disagree for outer item {(item.sequence_id, item.position)}"
                )
            data = data.with_columns(
                pl.lit(row[name]).alias(name)
                for name in (*self.features.feedback_columns, flag, "itemPosition")
                if name in row and name not in data.columns
            )
        data = self.features.transform(
            data,
            self.normalize,
            self.cardinality,
            self.policy.mask_column,
            incoming_actions=self.policy.actions,
            input_types=self.configured_types,
        )
        capacity = self.layout.max_depth_length
        mask = np.zeros(capacity, dtype=bool)
        mask[slots] = not hidden
        values = {}
        if INCOMING_ACTION_PRESENT in data.columns:
            values[INCOMING_ACTION_PRESENT] = data[INCOMING_ACTION_PRESENT][0]
        if self.features.executed_actions:
            values[ACTION_METADATA] = data[ACTION_METADATA][0]
        for column in self.features.data_columns:
            if column in self.shallow:
                values[column] = data[column][0]
            elif column in self.features.raw_columns:
                # Empty slots must also support original string and boolean labels.
                dense = [None] * capacity
                if not hidden:
                    for slot, value in zip(slots, data[column], strict=True):
                        dense[slot] = value
                values[column] = dense
            else:
                observed = data[column].to_numpy()
                dense = np.zeros(capacity, dtype=observed.dtype)
                if not hidden:
                    dense[slots] = observed
                values[column] = dense
        return values, mask, curriculum, hidden

    def window(self, encoded, sid, subsequence, placement, start, pad):
        width = placement.width
        capacity = self.layout.max_depth_length
        tensors = {
            c: torch.zeros(
                (1, width) if c in self.shallow else (1, width, capacity),
                dtype=PANDAS_TO_TORCH_TYPES[self.features.col_types[c]],
            )
            for c in self.features.data_columns
        }
        mask = torch.zeros((1, width, capacity), dtype=torch.bool)
        observation_mask = (
            torch.zeros((1, width), dtype=torch.bool)
            if self.policy.mask_column is not None
            else None
        )
        sample_position = None
        for time in range(pad, width):
            position = start + time
            if position not in encoded:
                raise ValueError(
                    f"Missing depth item {(sid, position)} in ordered stream"
                )
            values, valid, curriculum, hidden = encoded[position]
            if observation_mask is not None:
                observation_mask[0, time] = hidden
            if sample_position is not None and sample_position != curriculum:
                raise ValueError(
                    f"Curriculum columns must agree within window {(sid, subsequence)}"
                )
            sample_position = curriculum
            mask[0, time] = torch.from_numpy(valid)
            for column, tensor in tensors.items():
                tensor[0, time] = torch.as_tensor(values[column], dtype=tensor.dtype)
        batch = StoredTensorBatch(
            tensors,
            torch.tensor([sid]),
            torch.tensor([subsequence]),
            torch.tensor([start]),
            torch.tensor([pad]),
            split_start_item_positions=torch.tensor([placement.low], dtype=torch.int64),
            split_end_item_positions=torch.tensor([placement.high], dtype=torch.int64),
            depth_valid_masks={self.layout_name: mask},
            observation_mask=observation_mask,
            sample_positions=torch.tensor([sample_position], dtype=torch.int64)
            if sample_position is not None
            else None,
            curriculum_columns=self.curriculum,
        )
        batch.validate(self.layouts, n_classes=self.features.n_classes)
        return batch


def _render_depth_windows(
    items,
    sequences,
    plan,
    batches_per_file,
    encoder,
    scratch_root,
    shard_path,
):
    """Stream ordered items once, retaining at most one window and one shard per split."""
    output = [[] for _ in plan.widths]
    counts = Counter()
    max_width = max(plan.widths)

    def flush(split, filename):
        destination = scratch_root / filename
        batch = concatenate_pt_batches(output[split])
        save_pt_payload(
            batch,
            destination,
            layouts=encoder.layouts,
            n_classes=encoder.features.n_classes,
        )
        output[split].clear()

    with closing(items):
        item = next(items, None)
        for sid, first, count, assigned in sequences:
            encoded = {}
            order = deque()
            for split, interval in plan.ranges(first, count, assigned=assigned):
                placement = interval.placement()
                for subsequence, (start, pad) in enumerate(placement):
                    filename = shard_path(split, counts[split] // batches_per_file)
                    counts[split] += 1
                    stop = start + placement.width
                    # A wider aligned window in the next split may need earlier items.
                    while item is not None and (item.sequence_id, item.position) < (
                        sid,
                        stop - max_width,
                    ):
                        item = next(items, None)
                    while (
                        item is not None
                        and item.sequence_id == sid
                        and item.position < stop
                    ):
                        encoded[item.position] = encoder.encode(item)
                        order.append(item.position)
                        if len(order) > max_width:
                            del encoded[order.popleft()]
                        item = next(items, None)
                    output[split].append(
                        encoder.window(encoded, sid, subsequence, placement, start, pad)
                    )
                    if len(output[split]) == batches_per_file:
                        flush(split, filename)
        for split, pending in enumerate(output):
            if pending:
                flush(split, shard_path(split, counts[split] // batches_per_file))


def _index_source(job):
    """Store each selected item once, retaining a byte range per sequence."""
    path, destination, read_format, required, capacity, stop, csv_schema = job
    ranges = {}
    with destination.open("wb") as out:
        for item in _file_items(
            path, read_format, required, capacity, stop, csv_schema=csv_schema
        ):
            start = out.tell()
            pickle.dump(item, out, protocol=pickle.HIGHEST_PROTOCOL)
            if item.sequence_id not in ranges:
                ranges[item.sequence_id] = [destination, start, 0]
            ranges[item.sequence_id][2] = out.tell()
    return ranges


def _read_sequence_run(path, start, stop):
    with path.open("rb") as source:
        source.seek(start)
        while source.tell() < stop:
            yield pickle.load(source)


def _encoded_sequence(encoder, passthrough, items):
    from sequifier.config.depth_layout import depth_mask_metadata_key
    from sequifier.io.sample_order import curriculum_storage_column

    records = []
    for item in items:
        values, mask, curriculum, hidden = encoder.encode(item)
        record = {
            "sequenceId": item.sequence_id,
            "itemPosition": item.position,
            depth_mask_metadata_key(encoder.layout_name): mask.tolist(),
            **{
                column: value.tolist() if isinstance(value, np.ndarray) else value
                for column, value in values.items()
            },
        }
        if encoder.policy.mask_column is not None:
            record[encoder.policy.mask_column] = hidden
        for column in passthrough:
            value = item.rows[0][column]
            if any(row[column] != value for row in item.rows[1:]):
                raise ValueError(
                    f"{column}: passthrough values disagree for outer item {(item.sequence_id, item.position)}"
                )
            if column == ACTION_METADATA and column in record:
                value = {**(value or {}), **record[column]}
            record[column] = value
        if curriculum is not None:
            record.update(
                (curriculum_storage_column(column), value)
                for column, value in zip(encoder.curriculum, curriculum)
            )
        records.append(record)
    return pl.DataFrame(records)


def _encode_sequence_run(job):
    encoder, passthrough, entries, destination, buffer_bytes = job
    items = _bounded_merge([_read_sequence_run(*entry) for entry in entries])
    with closing(items):
        frame = _encoded_sequence(encoder, passthrough, items)
        if frame.estimated_size() <= buffer_bytes:
            return frame
        frame.write_parquet(destination)
    return destination


def _render_depth_sequence(job):
    encoder = job["encoder"]
    sequence = job["sequence"]
    if "runs" in job:
        items = _bounded_merge([_read_sequence_run(*entry) for entry in job["runs"]])
    else:
        items = _file_items(
            job["path"],
            "parquet",
            job["required"],
            encoder.layout.max_depth_length,
            row_groups=job["row_groups"],
            sequence_id=sequence[0],
        )

    def shard_path(split, index):
        return (
            Path(job["split_paths"][split]).stem
            + f"-0-{job['sequence_index']:012d}{index:012d}.pt"
        )

    return _render_depth_windows(
        items,
        [sequence],
        job["plan"],
        job["batches_per_file"],
        encoder,
        job["scratch_root"],
        shard_path,
    )


def preprocess_depth(owner, selected_columns):
    config = owner.config
    if config.max_rows is not None and config.max_rows <= 0:
        raise ValueError("Depth max_rows must be a positive logical item count")
    layouts = config.depth_layouts
    name, layout = next(iter(layouts.items()))
    files = owner.raw_table_files()
    policy = _ObservationPolicy(
        config.mask_column,
        frozenset(owner.recorded_inputs),
    )
    if {INCOMING_ACTION_PRESENT, *policy.actions}.intersection(layout.columns):
        raise ValueError("Incoming action fields must be shallow columns")
    configured_curriculum_columns = curriculum_columns(config.curriculum_column)
    reserved_columns = {
        "sequenceId",
        "itemPosition",
        layout.position_column,
        config.mask_column,
        *configured_curriculum_columns,
        *owner.auxiliary_columns,
    }
    columns = [c for c in selected_columns or [] if c not in reserved_columns]
    scratch_root = Path(config.project_root) / "data" / owner.target_dir
    schema_types = None
    required: list[str] = []
    for filename in files:
        scan = (
            owner.arrivals
            if owner.arrivals is not None
            else pl.scan_csv(filename, schema_overrides=owner.csv_schema)
            if config.read_format == "csv"
            else pl.scan_parquet(filename)
        )
        schema = scan.collect_schema()
        if layout.position_column not in schema:
            raise ValueError(
                f"{filename} is missing depth position column "
                f"{layout.position_column!r}"
            )
        if not columns:
            columns = [c for c in schema if c not in reserved_columns]
        if missing := set(configured_curriculum_columns) - set(schema):
            raise InputError(
                f"{filename} is missing curriculum columns {brief(sorted(missing))}"
            )
        for curriculum_column in configured_curriculum_columns:
            if not schema[curriculum_column].is_integer():
                raise ValueError(
                    f"{curriculum_column} must have an integer dtype in "
                    f"{filename}; found {schema[curriculum_column]}."
                )
        if not set(layout.columns) <= set(columns):
            raise ValueError("Selected features must include every depth layout column")
        required = list(
            dict.fromkeys(
                [
                    "sequenceId",
                    "itemPosition",
                    layout.position_column,
                    *([config.mask_column] if config.mask_column is not None else []),
                    *configured_curriculum_columns,
                    *columns,
                    *owner.auxiliary_columns,
                ]
            )
        )
        missing = set(required) - set(schema)
        if missing:
            raise InputError(f"{filename}: missing columns {brief(sorted(missing))}")
        for coordinate in ("sequenceId", "itemPosition"):
            dtype = schema[coordinate]
            assert (
                dtype.is_integer()
            ), f"{coordinate} must have an integer dtype in {filename}; found {dtype}."
        types = {c: schema[c] for c in columns}
        if schema_types is not None and types != schema_types:
            raise ValueError(
                "Depth source files must use consistent selected feature dtypes"
            )
        schema_types = types
    owner.has_sample_positions = bool(configured_curriculum_columns)
    if not schema_types:
        raise ValueError("Depth preprocessing source is empty")
    validate_declared_column_roles(
        columns, config.categorical_columns, config.real_columns
    )

    # The first pass audits every source item, including the part after max_rows.
    # Distinct keys in each file must increase; the merge rejects cross-file duplicates.
    project = ProjectFiles(config.project_root)
    source_snapshot = project.require(Path(path).absolute() for path in files)

    def check_sources():
        current = project.inventory(
            Path(path).absolute() for path in owner.raw_table_files()
        )
        require_same_inputs(
            source_snapshot,
            current,
            "Depth source files changed during preprocessing",
            strict=True,
        )

    sequence_counts = Counter()
    first_positions = {}
    selected_count = 0
    previous = None
    multi_file = len(files) > 1 and owner.num_workers > 1
    parallel_groups = None
    parallel_audits = None
    if (
        config.read_format == "parquet"
        and len(files) == 1
        and config.max_rows is None
        and owner.num_workers > 1
        and owner.arrivals is None
        and (group_count := pq.read_metadata(files[0]).num_row_groups) > 1
    ):
        (
            sequence_counts,
            first_positions,
            parallel_groups,
            parallel_audits,
        ) = _audit_parquet_groups(
            files[0], layout.max_depth_length, owner.num_workers, group_count
        )
        selected_count = sum(sequence_counts.values())
        previous = parallel_audits[-1].last
    else:
        for item in _merged_items(
            files,
            config.read_format,
            ["sequenceId", "itemPosition"],
            layout.max_depth_length,
            projection=owner.arrivals,
        ):
            if config.max_rows is not None and selected_count >= config.max_rows:
                continue
            sid, pos = item.sequence_id, item.position
            if previous is not None and sid == previous[0] and pos != previous[1] + 1:
                raise ValueError(
                    f"itemPosition must be continuous within sequence {sid}"
                )
            sequence_counts[sid] += 1
            first_positions.setdefault(sid, pos)
            selected_count += 1
            previous = (sid, pos)
    if selected_count == 0:
        raise ValueError("No logical items selected for depth preprocessing")
    selected_stop = previous
    check_sources()

    def selected_items():
        check_sources()
        stream = _merged_items(
            files,
            config.read_format,
            required,
            layout.max_depth_length,
            selected_stop,
            projection=owner.arrivals,
            csv_schema=owner.csv_schema,
        )
        try:
            for _ in range(selected_count):
                item = next(stream, None)
                if item is None:
                    raise ValueError("Depth source ended during preprocessing")
                yield item
        finally:
            stream.close()
            check_sources()

    shallow = [c for c in columns if c not in layout.columns]

    precomputed = owner.temporal_maps
    sequence_counts = dict(sequence_counts)
    if owner._static_source is not None:
        owner._select_static_sequences(sequence_counts)
    assignments = (
        owner._sequence_assignments(sequence_counts)
        if config.split_method == "between_sequence"
        else None
    )
    first_positions = dict(first_positions)
    existing = owner._frozen_metadata
    fitted = None
    if existing is not None:
        frozen_layouts = DepthLayoutRegistryModel.model_validate(
            existing["depth_layouts"]
        )
        if frozen_layouts != layouts:
            raise ValueError(
                "metadata_config_path requires identical complete depth layouts"
            )
        fitted = owner._frozen_temporal_features(data_columns=columns)
    validate_cardinality_columns(owner.cardinality_config, columns, precomputed)
    rules = FittingRules(
        precomputed,
        owner.cardinality_config,
        config.categorical_columns,
        config.real_columns,
        owner.discretization,
    )
    fit_end = {}
    if existing is None:
        for sid, count in sequence_counts.items():
            if not config.normalize_on_all_data:
                count = owner.window_plan.training_length(
                    count, assignments[sid] if assignments is not None else None
                )
                if not count:
                    continue
            fit_end[sid] = first_positions[sid] + count
    fit_plan = DepthFitPlan(
        layout,
        columns,
        shallow,
        configured_curriculum_columns,
        schema_types,
        owner.config.column_data_types,
        rules,
        fit_end,
        policy,
    )
    if (multi_file or parallel_groups is not None) and existing is None:
        from sequifier.preprocess import _create_preprocess_pool

        partitions = files if multi_file else parallel_groups
        assert partitions is not None
        workers = min(owner.num_workers, len(partitions))
        logger.info(
            "Depth metadata fit: {} source partitions across {} workers",
            len(partitions),
            workers,
        )
        features = FeatureStatistics()
        with _create_preprocess_pool(workers) as pool:
            worker = (
                partial(fit_plan.fit_file, config.read_format, required, selected_stop)
                if multi_file
                else partial(fit_plan.fit_parquet_group, files[0], required)
            )
            for summary in pool.imap(worker, partitions):
                features.merge(summary)
        check_sources()
    else:
        features = fit_plan.observe_items(selected_items())
    if fitted is None:
        id_maps, stats = features.finish(rules)
        # Record the same label types used by DepthFitPlan.observe_items.
        fitted_schema = cast_input_columns(
            pl.DataFrame(schema=schema_types),
            columns,
            owner.config.column_data_types,
            rules.discretization,
        ).schema
        fitted = FittedColumns.resolve(
            columns,
            id_maps,
            stats,
            fitted_schema,
            types=owner.config.column_data_types,
            discretization=rules.discretization,
        )
        if set(columns) - set(fitted.col_types):
            raise ValueError("Column dtypes must cover selected features")
    encoder = DepthItemEncoder(
        layout_name=name,
        layouts=layouts,
        features=fitted,
        shallow=shallow,
        curriculum=configured_curriculum_columns,
        schema=schema_types,
        configured_types=owner.config.column_data_types,
        normalize=owner.normalize_real_columns,
        cardinality=owner.cardinality_config,
        policy=policy,
    )

    def index_sources(pool, directory):
        sequence_runs = {}
        jobs = (
            (
                path,
                Path(directory) / f"{index}.run",
                config.read_format,
                required,
                layout.max_depth_length,
                selected_stop,
                owner.csv_schema,
            )
            for index, path in enumerate(files)
        )
        for ranges in pool.imap(_index_source, jobs):
            for sid, entry in ranges.items():
                sequence_runs.setdefault(sid, []).append(entry)
        return sequence_runs

    if owner.output.indexed:
        from itertools import groupby

        from sequifier.io.indexed_sequences import ROW_GROUP_BYTES

        owner._export_metadata(fitted)
        # Stream small inputs through the merge directly, without worker run files.
        if (
            multi_file
            and sum(Path(path).stat().st_size for path in files) > ROW_GROUP_BYTES
        ):
            from itertools import islice

            from sequifier.preprocess import _create_preprocess_pool

            workers = min(owner.num_workers, max(len(files), len(sequence_counts)))
            with (
                tempfile.TemporaryDirectory(dir=scratch_root) as directory,
                _create_preprocess_pool(workers) as pool,
            ):
                ranges = index_sources(pool, directory)
                jobs = (
                    (
                        encoder,
                        config.indexed_passthrough,
                        ranges[sid],
                        Path(directory) / f"{sid}.parquet",
                        ROW_GROUP_BYTES // workers,
                    )
                    for sid in sequence_counts
                )
                # Bound queued frames even if an earlier sequence is slow.
                while batch := list(islice(jobs, workers)):
                    for result in pool.imap(_encode_sequence_run, batch):
                        if isinstance(result, pl.DataFrame):
                            owner.output.write_sequences(result, assignments)
                        else:
                            owner.output.write_sequences(
                                pl.read_parquet(result), assignments
                            )
                            result.unlink()
            check_sources()
        else:
            for _, items in groupby(
                selected_items(), key=lambda item: item.sequence_id
            ):
                owner.output.write_sequences(
                    _encoded_sequence(encoder, config.indexed_passthrough, items),
                    assignments,
                )
        return

    parallel_render = multi_file or parallel_groups is not None
    owner._export_metadata(fitted)

    def shard_path(split, index):
        return Path(owner.split_paths[split]).stem + f"-0-{index:08d}.pt"

    sequences = (
        (
            sid,
            first_positions[sid],
            count,
            assignments[sid] if assignments is not None else None,
        )
        for sid, count in sequence_counts.items()
    )

    if parallel_render:
        from sequifier.preprocess import _create_preprocess_pool

        row_group_audits = parallel_audits or []

        check_sources()
        with tempfile.TemporaryDirectory(
            prefix="depth-sequences-", dir=scratch_root
        ) as directory:

            def render_jobs():
                for index, sequence in enumerate(sequences):
                    sid = sequence[0]
                    yield {
                        **(
                            {"runs": sequence_runs[sid]}
                            if multi_file
                            else {
                                "path": files[0],
                                "row_groups": [
                                    audit.index
                                    for audit in row_group_audits
                                    if sid in audit.counts
                                ],
                            }
                        ),
                        "required": required,
                        "sequence": sequence,
                        "sequence_index": index,
                        "encoder": encoder,
                        "split_paths": owner.split_paths,
                        "scratch_root": scratch_root,
                        "plan": owner.window_plan,
                        "batches_per_file": config.batches_per_file,
                    }

            logger.info(
                "Depth windows: {} sequences across {} workers",
                len(sequence_counts),
                min(owner.num_workers, len(sequence_counts)),
            )
            with _create_preprocess_pool(
                min(owner.num_workers, max(len(sequence_counts), len(files)))
            ) as pool:
                sequence_runs = index_sources(pool, directory) if multi_file else {}
                for _ in pool.imap_unordered(_render_depth_sequence, render_jobs()):
                    pass
            check_sources()
    else:
        _render_depth_windows(
            selected_items(),
            sequences,
            owner.window_plan,
            config.batches_per_file,
            encoder,
            scratch_root,
            shard_path,
        )
