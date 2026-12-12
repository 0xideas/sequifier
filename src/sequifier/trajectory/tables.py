"""Indexed table episode readers and canonical table-to-episode validation."""

from __future__ import annotations

import tempfile
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import polars as pl

from sequifier.config.column_names import INCOMING_ACTION_PRESENT
from sequifier.config.metadata import DatasetMetadata
from sequifier.config.policy_inputs import PolicyEpisodeSpec
from sequifier.config.policy_train_config import SequenceSourceConfig
from sequifier.io.feature_fitting import FeatureDecoder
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


def scan_tables(paths: tuple[Path, ...], *, consistent=()):
    scans = []
    types = {}
    for path in paths:
        if path.suffix.lower() == ".csv":
            scan = pl.scan_csv(path, infer_schema_length=None)
        elif path.suffix.lower() == ".parquet":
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


class IndexedTable:
    """Canonical sorted storage with direct row-group access per episode.

    The temporary directory lives as long as its episode references. CSV parsing
    and sorting happen once; cache misses never filter the original source.
    """

    def __init__(self, data, sequence_column, *, directory=None):
        import pyarrow.parquet as pq

        self.directory = None
        if directory is None:
            self.directory = tempfile.TemporaryDirectory(prefix="sequifier-episodes-")
            directory = self.directory.name
        self.path = Path(directory) / "episodes.parquet"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        order = (
            [sequence_column, "itemPosition"]
            if "itemPosition" in data.collect_schema()
            else [sequence_column]
        )
        data.sort(order).sink_parquet(self.path, row_group_size=8192)
        table = pq.ParquetFile(self.path)
        self.offsets = [0]
        for i in range(table.num_row_groups):
            self.offsets.append(self.offsets[-1] + table.metadata.row_group(i).num_rows)
        self.ranges = {}
        offset = 0
        for batch in table.iter_batches(columns=[sequence_column]):
            for identity in batch.column(0).to_pylist():
                if isinstance(identity, bool) or not isinstance(identity, int):
                    raise ValueError("sequenceId must contain non-null integers")
                if identity not in self.ranges:
                    self.ranges[identity] = [offset, offset + 1]
                else:
                    self.ranges[identity][1] = offset + 1
                offset += 1
        table.close()

    def load(self, identity):
        import pyarrow.parquet as pq

        start, end = self.ranges[identity]
        first = bisect_right(self.offsets, start) - 1
        last = bisect_right(self.offsets, end - 1) - 1
        with pq.ParquetFile(self.path) as table:
            rows = table.read_row_groups(list(range(first, last + 1)))
        return cast(
            pl.DataFrame,
            pl.from_arrow(rows.slice(start - self.offsets[first], end - start)),
        )


class IndexedEpisodeTable:
    """Read split-owned episodes directly from the committed sequence store."""

    def __init__(self, view, context_length, *, exclude=()):
        self.exclude = exclude
        self.context_length = context_length
        self.view = view
        self.windows_by_width = {}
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
        from sequifier.io.indexed_sequences import WindowIndex

        width = self.view.layout(model_view).window_length
        if width not in self.windows_by_width:
            windows = {}
            for chunk in WindowIndex(self.view, width).chunks():
                for row in chunk:
                    windows.setdefault(row["sequence"], []).append(
                        (row["start"], row["pad"], width)
                    )
            self.windows_by_width[width] = windows
        return self.windows_by_width[width].get(identity, ())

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
            raise ValueError(f"Missing recorded columns: {sorted(missing)}")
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
        return EpisodeRows(self.table.load(self.sequence_id), static)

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
            if low > 0 and data["itemPosition"][0] >= low:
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
    if set(action_fields) != set(action_names) or len(
        set(action_fields.values())
    ) != len(action_fields):
        raise ValueError("Recorded action columns differ from policy actions")
    action_columns = set(action_fields.values())
    inputs = set(observations) | (set(static_inputs) if static_data is None else set())
    if action_columns & inputs:
        raise ValueError("Action and observation columns must be distinct")
    if missing := (inputs | action_columns | {"itemPosition"}) - set(data.columns):
        raise ValueError(f"policy table is missing columns: {sorted(missing)}")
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
            raise ValueError(
                f"Every arrival requires a complete action and a preceding observation: "
                f"sequenceId={sequence_id}, itemPosition={row['itemPosition']}, fields={sorted(action_columns)}"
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
            raise ValueError(f"static table is missing columns: {sorted(missing)}")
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


def table_episodes(
    resolved: ResolvedSequenceSource,
    policy: PolicyEpisodeSpec,
    *,
    directory=None,
    consistent=(),
    stored_policy=None,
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
        data = scan_tables(resolved.paths, consistent=consistent).drop(
            excluded, strict=False
        )
        if {"sequenceId", "itemPosition"} - set(data.collect_schema().names()):
            raise ValueError(
                "Policy tables require sequenceId and itemPosition. "
                "For prepared data, select an indexed split manifest."
            )
        if manifest.get("sequence_metadata"):
            assert static_path is not None
            identities = pl.scan_parquet(static_path).select(
                "sequenceId", SEQUENCE_NAME_COLUMN, GROUP_COLUMN
            )
            data = data.join(identities, on="sequenceId", validate="m:1")
        table = IndexedTable(data, "sequenceId", directory=directory)

    static_table = None
    if static_path:
        static_table = IndexedTable(
            scan_tables((Path(static_path),)).drop(excluded, strict=False),
            "sequenceId",
            directory=directory / "static" if directory else None,
        )
        if (
            any(end - start != 1 for start, end in static_table.ranges.values())
            or not table.ranges.keys() <= static_table.ranges.keys()
        ):
            raise ValueError(
                "static data must cover every selected sequence ID without duplicates"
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
