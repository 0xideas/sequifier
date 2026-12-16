"""Indexed table episode readers and canonical table-to-episode validation."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import polars as pl

from sequifier.config.column_names import INCOMING_ACTION_PRESENT
from sequifier.config.metadata import DatasetMetadata
from sequifier.config.policy_inputs import PolicyEpisodeSpec
from sequifier.config.policy_train_config import SequenceSourceConfig
from sequifier.diagnostics import InputError, brief, field_diff
from sequifier.io.feature_fitting import FeatureDecoder
from sequifier.io.parquet_rows import ParquetRows
from sequifier.io.sequence import (
    CONTEXT_RECORDS,
    ContextObservation,
    ProjectedEpisode,
    SequenceEpisode,
    TransitionColumns,
    episode_identity,
    ordered_sequence_rows,
)
from sequifier.io.values import domain_scalar, numeric_scalar, portable_value
from sequifier.trajectory.row_layout import ACTION_METADATA

if TYPE_CHECKING:
    from sequifier.io.images import ImageStore
    from sequifier.trajectory.sources import ResolvedSequenceSource

GROUP_COLUMN = "groupId"
SEQUENCE_NAME_COLUMN = "sequenceName"
REWARD_COLUMN = "reward"
TRANSITION_FLAGS = ("terminated", "truncated")


def scan_static(paths, manifest=None):
    if manifest and "static_records" in manifest:
        return pl.DataFrame(manifest["static_records"], infer_schema_length=None).lazy()
    return scan_tables(paths)


def scan_tables(paths: tuple[Path, ...], *, consistent=()):
    scans = []
    types = {}
    for path in paths:
        if path.suffix.lower() == ".csv":
            scan = pl.scan_csv(path, infer_schema_length=None)
        elif path.suffix.lower() == ".parquet" or path.is_dir():
            scan = pl.scan_parquet(path)
        else:
            raise ValueError("table sources require CSV or Parquet files")
        schema = scan.collect_schema()
        for name in consistent:
            if name in schema and schema[name] != pl.Null:
                if types.setdefault(name, schema[name]) != schema[name]:
                    raise ValueError(
                        f"{path}: inconsistent source type for policy column {name!r}: "
                        f"{schema[name]} differs from {types[name]}"
                    )
        if "sequenceId" in schema:
            if not schema["sequenceId"].is_integer():
                raise ValueError("sequenceId must contain non-null integers")
            scan = scan.with_columns(pl.col("sequenceId").cast(pl.Int64))
        scans.append(scan)
    return pl.concat(scans, how="vertical_relaxed")


def _episode_locations(paths, sequence_column, selected):
    """Locate contiguous sequence runs. Interleaved records need a sorted spool."""
    import pyarrow.parquet as pq

    locations = {}
    for path in paths:
        reader = ParquetRows(path)
        spans = {}
        offset = 0
        with pq.ParquetFile(path) as table:
            for batch in table.iter_batches(columns=[sequence_column]):
                for identity in batch.column(0).to_pylist():
                    if isinstance(identity, bool) or not isinstance(identity, int):
                        raise ValueError("sequenceId must contain non-null integers")
                    if selected is None or identity in selected:
                        span = spans.get(identity)
                        if span is None:
                            spans[identity] = [offset, offset + 1]
                        elif span[1] == offset:
                            span[1] = offset + 1
                        else:
                            return None
                    offset += 1
        for identity, (start, stop) in spans.items():
            locations.setdefault(identity, []).append((reader, start, stop))
    return locations


EPISODE_BUFFER_BYTES = 16 * 1024**2


def _buffered_episodes(data, column):
    """Budget projected rows rather than the size of the source files."""
    from sequifier.io.indexed_sequences import _BufferedRows

    batches = []
    size = 0
    for frame in data.collect_batches(chunk_size=8192):
        size += frame.estimated_size()
        if size > EPISODE_BUFFER_BYTES:
            return None
        batches.append(frame)
    if not batches:
        return {}, None
    rows = pl.concat(batches).sort(column)
    ids = rows[column]
    if ids.null_count() or not ids.dtype.is_integer():
        raise ValueError("sequenceId must contain non-null integers")
    reader = _BufferedRows(rows.to_arrow())
    offset = 0
    locations = {}
    for count, key in ids.rle().struct.unnest().iter_rows():
        locations[key] = [(reader, offset, offset + count)]
        offset += count
    return locations, reader


class IndexedTable:
    """Read each episode by Parquet row-group offsets, spilling interleaved input once."""

    def __init__(
        self,
        data,
        sequence_column,
        *,
        directory=None,
        paths=(),
        selected=None,
        depth=None,
        recorded=None,
    ):
        self.recorded = recorded if recorded is not None else data
        self.buffer = None
        self.directory = None
        self.depth = depth
        self.schema = data.collect_schema()
        if depth:
            self.schema = pl.Schema(
                {column: self.schema[column] for column in depth.columns}
            )
            data = data.select(depth.columns)
        self.arrow_schema = pl.DataFrame(schema=self.schema).to_arrow().schema
        if depth:
            self.arrow_schema = depth.schema(self.arrow_schema)
        locations = None
        if paths and all(Path(path).suffix.lower() == ".parquet" for path in paths):
            locations = _episode_locations(paths, sequence_column, selected)
        if locations is None:
            if selected is not None:
                data = data.filter(pl.col(sequence_column).is_in(sorted(selected)))
            buffered = _buffered_episodes(data, sequence_column)
            if buffered is not None:
                locations, self.buffer = buffered
        if locations is None:
            if directory is None:
                self.directory = tempfile.TemporaryDirectory(
                    prefix="sequifier-episodes-"
                )
                directory = self.directory.name
            path = Path(directory) / "episodes.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            order: list[str] = [sequence_column]
            if "itemPosition" in self.schema:
                order.append("itemPosition")
            data.sort(order).sink_parquet(path, row_group_size=8192)
            if recorded is None and not depth:
                self.recorded = pl.scan_parquet(path)
            locations = _episode_locations([path], sequence_column, None)
            assert locations is not None
        self.locations = locations
        self.ranges = {
            key: (0, sum(end - start for _, start, end in locations[key]))
            for key in sorted(locations)
        }

    def signature_rows(self):
        if self.buffer is not None and self.schema == self.recorded.collect_schema():
            return pl.DataFrame(self.buffer.table).lazy()
        return self.recorded

    def load(self, identity):
        rows = pl.concat(
            [
                reader.read(start, end, columns=self.schema.names()).cast(self.schema)
                for reader, start, end in self.locations[identity]
            ]
        )
        if "itemPosition" in self.schema and not rows["itemPosition"].is_sorted():
            rows = rows.sort("itemPosition")
        return self.depth.collapse(rows) if self.depth else rows


class IndexedEpisodeTable:
    """Read split-owned episodes directly from the committed sequence store."""

    def __init__(self, view, context_length, *, exclude=()):
        self.exclude = exclude
        self.context_length = context_length
        self.view = view
        self.ranges = {
            identity: (low, high)
            for identity, (low, high) in view.split_bounds().items()
            if high > max(low, view.dataset["sequences"][str(identity)]["position"] + 1)
        }
        if not self.ranges:
            raise ValueError(
                f"{view.path}: policy episodes require recorded split membership"
            )

    def training_coordinates(self, identity, model_view):
        width = self.view.layout(model_view).window_length
        interval = self.view.window_range(identity, *self.ranges[identity], width)
        return ((start, pad, width) for start, pad in interval.placement())

    def load(self, identity):
        start, end = self.ranges[identity]
        history = self.view.history_start(
            identity, start, end, start - self.context_length
        )
        record = self.view.dataset["sequences"][str(identity)]
        rows = self.view.read(
            identity,
            max(record["position"], min(history, start - 1)),
            end,
            exclude=self.exclude,
        )
        for field, column in (
            ("episode_id", SEQUENCE_NAME_COLUMN),
            ("group_id", GROUP_COLUMN),
        ):
            if record.get(field) is not None and column not in rows.columns:
                rows = rows.with_columns(pl.lit(record[field]).alias(column))
        return rows


def observation_mask(frame, raw_column, *, recorded_column=None):
    """Combine the available recorded and configured row masks in boolean form."""
    from sequifier.io.feature_fitting import mask_expression

    schema = frame.collect_schema()
    columns = [
        name
        for name in dict.fromkeys((recorded_column, raw_column))
        if name is not None and name in schema
    ]
    if raw_column and not columns:
        raise ValueError(f"Missing observation mask column {raw_column!r}")
    result = pl.repeat(False, pl.len())
    for name in columns:
        if isinstance(frame, pl.LazyFrame):
            values = frame.select(pl.col(name).unique()).collect().to_series()
        else:
            values = frame[name]
        if values.null_count():
            raise ValueError(f"Mask column {name} contains null values")
        result = result | mask_expression(values, schema[name], name)
    return result


@dataclass(frozen=True)
class EpisodeRows:
    rows: pl.DataFrame
    static: pl.DataFrame | None

    def columns_at(self, positions, columns):
        if missing := set(columns) - set(self.rows.columns):
            raise InputError(f"Missing recorded columns: {brief(sorted(missing))}")
        offset = positions[0] - self.rows["itemPosition"][0]
        if offset < 0 or offset + len(positions) > len(self.rows):
            raise ValueError("Source columns do not cover the requested observations")
        return self.rows.slice(offset, len(positions)).select(columns)


@dataclass(frozen=True)
class TableEpisodeReference:
    source: SequenceSourceConfig
    policy: PolicyEpisodeSpec
    sequence_id: int
    table: IndexedTable | IndexedEpisodeTable
    metadata: DatasetMetadata | None = None
    decoder: FeatureDecoder | None = None
    static_table: IndexedTable | None = None
    image_store: ImageStore | None = None
    action_mapping: dict | None = None
    mask_column: str | None = None
    recorded_mask_column: str | None = None
    seed: dict | None = None
    projected: bool = False

    @property
    def prepared(self):
        return isinstance(self.table, IndexedEpisodeTable)

    def source_columns(self, positions, columns):
        """Read auxiliary fields at the same contiguous observation coordinates."""
        rows = self.table.load(self.sequence_id)
        return EpisodeRows(rows, None).columns_at(positions, columns)

    def read_rows(self):
        static = self.static_table.load(self.sequence_id) if self.static_table else None
        rows = self.table.load(self.sequence_id)
        if self.source.manifest_path and not self.recorded_mask_column:
            mask = (
                self.mask_column
                or (self.metadata.raw_mask_column if self.metadata else None)
                or self.policy.raw_mask_column
            )
            if mask and mask not in rows.columns:
                rows = rows.with_columns(pl.lit(False).alias(mask))
        if static is not None and not self.prepared:
            identities = [
                name
                for name in (SEQUENCE_NAME_COLUMN, GROUP_COLUMN)
                if name in static.columns and name not in rows.columns
            ]
            if identities:
                rows = rows.with_columns(
                    pl.lit(static[name][0]).alias(name) for name in identities
                )
        return EpisodeRows(rows, static)

    def load(self, rows=None, *, compact_media=False) -> SequenceEpisode:
        rows = self.read_rows() if rows is None else rows
        data = ordered_sequence_rows(rows.rows)
        owned_start = None
        seed = self.seed or {}
        if isinstance(self.table, IndexedEpisodeTable):
            view = self.table.view
            record = view.dataset["sequences"][str(self.sequence_id)]
            seed = record.get("trajectory") or seed
            if data["itemPosition"][0] != record["position"]:
                seed = {}
            low, high = self.table.ranges[self.sequence_id]
            owned = data.filter(pl.col("itemPosition").is_between(low, high - 1))
            if owned.is_empty():
                raise ValueError("prepared episode contains no split-owned decisions")
            owned_start = max(low - 1, data["itemPosition"][0])
            if low > record["position"] and data["itemPosition"][0] >= low:
                raise ValueError(
                    "Split lacks the observation preceding its first target"
                )
        context = ()
        if payload := seed.get("context"):
            if self.prepared and self.policy.input_encoding == "model":
                from sequifier.io.prepare_inference import encode_seed_context

                payload = encode_seed_context(
                    payload, self.metadata, self.policy.observation_columns
                )
            context = CONTEXT_RECORDS.validate_json(payload)
            if self.image_store is not None:
                context = self.image_store.complete_context(
                    context, self.sequence_id, data["itemPosition"][0]
                )
        static_data = rows.static
        if self.image_store is not None:
            data, static_data = self.image_store.attach_to_rows(
                self.sequence_id, data, static_data
            )
        return table_episode(
            data,
            self.policy,
            sequence_id=self.sequence_id,
            static_data=static_data,
            owned_start=owned_start,
            episode_end=self.source.episode_end,
            episode_namespace=self.source.episode_namespace,
            decoder=self.decoder,
            action_mapping=self.action_mapping,
            mask_column=self.mask_column
            or (self.metadata.raw_mask_column if self.metadata else None),
            recorded_mask_column=(
                self.metadata.raw_mask_column
                if self.prepared and self.metadata is not None
                else self.recorded_mask_column
            ),
            seed_context=context,
            ordered=True,
            allow_fragment=self.prepared,
            compact_media=compact_media,
            projected=self.projected,
        )


def dense_media_column(series):
    """Expose rectangular Arrow pixel buffers without allocating Python pixel objects."""
    import numpy as np
    import pyarrow as pa

    array = series.to_arrow()
    shape = [len(array)]
    while pa.types.is_nested(array.type):
        if array.null_count:
            raise ValueError(f"{series.name}: null media frame")
        if pa.types.is_fixed_size_list(array.type):
            size = array.type.list_size
        else:
            lengths = array.value_lengths().to_numpy()
            size = int(lengths[0])
            if not (lengths == size).all():
                raise ValueError(f"{series.name}: inconsistent media dimensions")
        shape.append(size)
        array = array.flatten()
    if array.null_count:
        raise ValueError(f"{series.name}: null media value")
    dtype = np.bool_ if series.name.startswith("__image_mask:") else np.uint8
    # Own the compact backing store so a cached slice cannot retain a
    # whole Arrow row group and its resident byte count stays accurate.
    values = np.empty(shape, dtype=dtype)
    values.reshape(-1)[:] = array.to_numpy(zero_copy_only=False)
    return values


def table_episode(
    data,
    policy,
    *,
    sequence_id,
    owned_start=None,
    static_data=None,
    episode_end="unknown",
    episode_namespace="",
    decoder=None,
    action_mapping=None,
    mask_column=None,
    recorded_mask_column=None,
    seed_context=(),
    ordered=False,
    allow_fragment=False,
    compact_media=False,
    projected=False,
) -> SequenceEpisode:
    """Read an episode using the policy's canonical feature names."""
    if not ordered:
        data = ordered_sequence_rows(data)
    if data.is_empty():
        raise ValueError("sequence source changed while loading")

    observations = policy.observation_columns
    static_inputs = policy.static_columns
    action_names = policy.action_columns
    if data["itemPosition"][0] != 0 and not allow_fragment:
        raise ValueError("Trajectory tables must start at itemPosition zero")
    action_fields = action_mapping or {name: name for name in action_names}
    if set(action_fields) != set(action_names):
        raise InputError(
            f"Recorded action columns differ from policy actions: {field_diff(action_names, action_fields)}"
        )
    if len(set(action_fields.values())) != len(action_fields):
        from collections import Counter

        duplicates = (
            name for name, count in Counter(action_fields.values()).items() if count > 1
        )
        raise InputError(
            f"Multiple actions use the same recorded column: {brief(duplicates)}"
        )
    action_columns = set(action_fields.values())
    inputs = set(observations) | (set(static_inputs) if static_data is None else set())
    if action_columns & inputs:
        raise ValueError("Action and observation columns must be distinct")
    if missing := (inputs | action_columns | {"itemPosition"}) - set(data.columns):
        raise InputError(f"policy table is missing columns: {brief(sorted(missing))}")
    masks = (
        data.select(
            observation_mask(
                data,
                mask_column or policy.raw_mask_column,
                recorded_column=recorded_mask_column,
            )
        )
        .to_series()
        .to_list()
    )
    if len(data) < 2:
        raise ValueError(
            "Every arrival requires a complete action and a preceding observation"
        )
    if data["itemPosition"][0] == 0 and any(
        data[name][0] is not None
        for name in (*TRANSITION_FLAGS, REWARD_COLUMN)
        if name in data.columns
    ):
        raise ValueError("Initial observation cannot carry a transition outcome")

    def action_at(row):
        if decoder is not None:
            action = decoder.incoming(row, action_fields, policy.actions)
        else:
            action = {name: row[column] for name, column in action_fields.items()}
            if all(value is None for value in action.values()):
                action = None
        if action is None and row["itemPosition"] == 0:
            return None
        if action is None or any(value is None for value in action.values()):
            raise InputError(
                f"Every arrival requires a complete action and a preceding observation: "
                f"sequenceId={sequence_id}, itemPosition={row['itemPosition']}, fields={brief(sorted(action_columns))}"
            )
        return {
            **{
                name: value
                for name, value in (row.get(ACTION_METADATA) or {}).items()
                if value is not None
            },
            **action,
        }

    if (
        decoder is not None
        and REWARD_COLUMN in decoder.encoded
        and REWARD_COLUMN in data.columns
    ):
        recorded = data.select("sequenceId", "itemPosition", REWARD_COLUMN)
        data = data.with_columns(
            pl.Series(
                REWARD_COLUMN,
                [
                    decoder.value(row, REWARD_COLUMN)
                    for row in recorded.iter_rows(named=True)
                ],
            )
        )

    def optional_values(column, convert):
        if column not in data.columns or data[column].null_count() == len(data):
            return None
        return tuple(convert(value, column) for value in data[column])

    def constant(entries, label):
        entries = list(entries)
        if not entries or any(value != entries[0] for value in entries[1:]):
            raise ValueError(f"{label} must remain constant within an episode")
        return entries[0]

    first_position = data["itemPosition"][0]
    selected_actions = [
        pl.lit(sequence_id).alias("sequenceId"),
        "itemPosition",
        *action_columns,
    ]
    selected_actions.extend(
        name
        for name in (ACTION_METADATA, INCOMING_ACTION_PRESENT)
        if name in data.columns
    )
    incoming = tuple(
        action_at(row) for row in data.select(selected_actions).iter_rows(named=True)
    )
    if static_data is not None:
        if len(static_data) != 1:
            raise ValueError("static data requires exactly one row per sequenceId")
        if missing := set(static_inputs) - set(static_data.columns):
            raise InputError(
                f"static table is missing columns: {brief(sorted(missing))}"
            )
    else:
        static_data = data

    input_decoder = decoder if policy.input_encoding == "raw" else None
    static = {
        name: constant(static_data[name].to_list(), f"static input {name}")
        for name in static_inputs
    }
    if input_decoder is not None:
        static_row = {
            **static,
            "sequenceId": sequence_id,
            "itemPosition": first_position,
        }
        static = {name: input_decoder.value(static_row, name) for name in static_inputs}

    observation_values = {}
    for name in observations:
        if input_decoder is not None and name in input_decoder.encoded:
            columns = ["sequenceId", "itemPosition", name]
            if name in input_decoder.depth_masks:
                columns.append(input_decoder.depth_masks[name])
            rows = data.select(columns).iter_rows(named=True)
            observation_values[name] = tuple(
                input_decoder.value(row, name, masked=masked)
                for row, masked in zip(rows, masks, strict=True)
            )
        elif compact_media and name.startswith(("__image:", "__image_mask:")):
            observation_values[name] = dense_media_column(data[name])
        else:
            observation_values[name] = tuple(data[name].to_list())
    groups = optional_values(GROUP_COLUMN, domain_scalar)
    identity = (
        constant(data[SEQUENCE_NAME_COLUMN], "episode ID")
        if SEQUENCE_NAME_COLUMN in data.columns
        and data[SEQUENCE_NAME_COLUMN].null_count() < len(data)
        else None
    )

    if any(
        name in data.columns and data[name].head(-1).any() for name in TRANSITION_FLAGS
    ):
        raise ValueError("A trajectory cannot continue after a boundary")
    context = seed_context
    if owned_start is not None and owned_start > first_position:
        offset = owned_start - first_position
        first = max(0, offset - policy.context_length + 1)
        frames = []
        for i in range(first, offset):
            frames.append(
                ContextObservation(
                    observation={
                        name: portable_value(values[i])
                        for name, values in observation_values.items()
                    },
                    masked=masks[i],
                    previous_action=incoming[i],
                    reward=numeric_scalar(data[REWARD_COLUMN][i + 1], REWARD_COLUMN)
                    if REWARD_COLUMN in data.columns
                    and data[REWARD_COLUMN][i + 1] is not None
                    else None,
                )
            )
        context = (
            (*context, *frames)[-(policy.context_length - 1) :]
            if policy.context_length > 1
            else ()
        )
        incoming = incoming[offset:]
        first_position += offset
        data = data.slice(offset)
        masks = masks[offset:]
        observation_values = {
            name: values[offset:] for name, values in observation_values.items()
        }

    data = data.slice(1)
    transitions = {
        field: optional_values(field, lambda value, _: value)
        for field in TRANSITION_FLAGS
    }
    declared = episode_end
    if declared != "unknown":
        current = transitions.get(declared)
        if current is not None and not current[-1]:
            raise ValueError("episode_end conflicts with the recorded final boundary")
        transitions[declared] = (False,) * (len(data) - 1) + (True,)
    episode_type = ProjectedEpisode if projected else SequenceEpisode
    return episode_type(
        sequence_id=int(sequence_id),
        episode_id=episode_namespace + episode_identity(sequence_id, identity),
        context=context,
        first_position=first_position,
        observation_masks=tuple(masks),
        observations=observation_values,
        incoming_actions=incoming,
        collection=tuple(data["__collection"].to_list())
        if "__collection" in data.columns
        else None,
        static_inputs=static,
        group_id=str(constant(groups, "collection group"))
        if groups is not None
        else None,
        transitions=TransitionColumns(
            **transitions,
            rewards=optional_values(REWARD_COLUMN, numeric_scalar),
        ),
    )


def episode_signatures(references):
    """Scan each raw source once, before policy feature selection."""
    from sequifier.io.partitioning import sequence_signatures

    content = {}
    seen = set()
    for ref in references:
        if isinstance(ref, SequenceEpisode):
            from sequifier.trajectory.sequence_output import sequence_coordinate

            key = (
                ref.sequence_id
                if ref.sequence_id is not None
                else sequence_coordinate(ref.episode_id)
            )
            content[key] = sequence_coordinate(
                ref.model_dump(
                    mode="json",
                    exclude={"sequence_id", "episode_id", "group_id", "collection"},
                )
            )
            continue
        if (
            not isinstance(ref, TableEpisodeReference)
            or not isinstance(ref.table, IndexedTable)
            or ref.table in seen
        ):
            continue
        seen.add(ref.table)
        static = ref.static_table
        content.update(
            sequence_signatures(
                ref.table.signature_rows(),
                static.signature_rows() if static is not None else None,
            )
        )
    return content


def table_episodes(
    resolved: ResolvedSequenceSource,
    policy: PolicyEpisodeSpec,
    *,
    directory=None,
    consistent=(),
    auxiliary=(),
    stored_policy=None,
    depth=None,
):
    view = resolved.view
    source = resolved.declaration
    if set(source.columns.observations) - set(policy.observation_columns) or set(
        source.columns.static_inputs
    ) - set(policy.static_columns):
        raise ValueError("table columns must name declared policy features")
    static_path, image_store = resolved.static_path, None
    manifest = resolved.manifest or {}
    provenance = (
        (view.dataset if view else manifest).get("provenance")
        or getattr(resolved.metadata, "provenance", None)
        or {}
    )
    action_mapping = manifest.get("action_columns") or provenance.get("action_columns")
    sequence_seeds = provenance.get("sequence_seeds", {})
    policy.validate_source_units(provenance.get("policy_binding", {}).get("units"))
    policy.validate_source_units(provenance.get("source", {}).get("units"))
    if (
        provenance.get("task") == "forecast"
        and source.action_semantics != "executed_predictions"
    ):
        raise ValueError(
            "Forecast sources require action_semantics='executed_predictions'"
        )

    if source.action_columns:
        action_mapping = {
            name: name for name in policy.action_columns
        } | source.action_columns
    mask_column = source.mask_column
    recorded_mask_column = manifest.get("mask_column")
    metadata = resolved.metadata
    excluded = (
        (set(policy.observation_columns) | set(policy.static_columns))
        - (set(stored_policy.observation_columns) | set(stored_policy.static_columns))
        if stored_policy
        else set()
    )
    if view is not None:
        table = IndexedEpisodeTable(view, policy.context_length, exclude=excluded)
        assert metadata is not None
        if stored_policy is None and not metadata.indexed_inline_media:
            image_store = cast("ImageStore | None", view.image_store())
    else:
        recorded = scan_tables(resolved.paths, consistent=consistent)
        data = recorded.drop(excluded, strict=False)
        if {"sequenceId", "itemPosition"} - set(data.collect_schema().names()):
            raise ValueError(
                "Policy tables require sequenceId and itemPosition. "
                "For prepared data, select an indexed split manifest."
            )
        if depth is None:
            required = {
                "sequenceId",
                "itemPosition",
                SEQUENCE_NAME_COLUMN,
                GROUP_COLUMN,
                *policy.observation_columns,
                *policy.static_columns,
                *(action_mapping.values() if action_mapping else policy.action_columns),
                INCOMING_ACTION_PRESENT,
                ACTION_METADATA,
                "__collection",
                REWARD_COLUMN,
                *TRANSITION_FLAGS,
                mask_column,
                recorded_mask_column,
                policy.raw_mask_column,
                metadata.raw_mask_column if metadata else None,
                *auxiliary,
            }
            data = data.select(
                [name for name in data.collect_schema() if name in required]
            )
        table = IndexedTable(
            data,
            "sequenceId",
            directory=directory,
            paths=resolved.paths,
            depth=depth,
            recorded=recorded,
        )

    static_table = None
    if static_path or (view is not None and view.buffered_static is not None):
        from sequifier.io.sequence import validate_static_coverage

        static_files = (
            ()
            if static_path is None
            else tuple(sorted(static_path.glob("*.parquet")))
            if static_path.is_dir()
            else (static_path,)
        )
        recorded = resolved.recorded_static
        override = recorded is not None and recorded != static_path
        static = (
            view.scan_static()
            if view is not None
            else scan_static(static_files, None if override else manifest)
        )
        wanted = set(policy.static_columns) - excluded
        if recorded is not None:
            identities = (SEQUENCE_NAME_COLUMN, GROUP_COLUMN)
            if override:
                original = scan_static((recorded,), manifest)
                static = static.drop(identities, strict=False).join(
                    original.select("sequenceId", *identities),
                    on="sequenceId",
                    how="left",
                    validate="1:1",
                )
                # The joined columns do not exist at offsets in the original file.
                static_files = ()
            elif "static_records" in manifest:
                static_files = ()
            wanted.update(identities)
        static = static.select(
            "sequenceId", *[name for name in static.collect_schema() if name in wanted]
        )
        static_table = IndexedTable(
            static,
            "sequenceId",
            directory=directory / "static" if directory else None,
            paths=static_files,
            selected=set(table.ranges),
        )
        validate_static_coverage(
            table.ranges,
            {key: end - start for key, (start, end) in static_table.ranges.items()},
        )
    decoder = (
        view.decoder
        if view is not None
        else (FeatureDecoder(metadata) if source.encoding == "model" else None)
    )
    return [
        TableEpisodeReference(
            source,
            stored_policy or policy,
            identity,
            table,
            metadata=metadata,
            decoder=decoder,
            static_table=static_table,
            image_store=image_store,
            action_mapping=action_mapping,
            mask_column=mask_column,
            recorded_mask_column=recorded_mask_column,
            seed=sequence_seeds.get(str(identity)),
            projected=stored_policy is not None,
        )
        for identity in table.ranges
    ]
