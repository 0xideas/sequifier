"""Persistent item storage and coordinate-only views of sequence windows."""

import json
import os
from bisect import bisect_right
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cached_property
from itertools import groupby, islice
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp
from typing import Literal

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from sequifier.config.depth_layout import depth_mask_metadata_key
from sequifier.config.metadata import (
    INDEXED_DATASET_FORMAT,
    DatasetMetadata,
    indexed_metadata,
    indexed_reference,
    indexed_split_fields,
    resolve_dataset_metadata,
)
from sequifier.contract_versions import ContractVersions, require_contract_version
from sequifier.diagnostics import InputError, brief
from sequifier.helpers import PANDAS_TO_TORCH_TYPES, StoredWindowLayout
from sequifier.io.action_record import RecordedActions
from sequifier.io.parquet_rows import ParquetRows
from sequifier.io.preprocessing import normalization_statistics
from sequifier.io.pt_payload import StoredTensorBatch
from sequifier.io.sample_order import source_curriculum_column
from sequifier.io.sequence import (
    INLINE_STATIC_LIMIT,
    inline_static_records,
    ordered_sequence_rows,
    select_static_rows,
)
from sequifier.io.values import is_integer
from sequifier.io.window_placement import PredictionAlignment, WindowRange

DATASET_FORMAT = INDEXED_DATASET_FORMAT
ROW_GROUP_SIZE = 8192
WINDOW_CHUNK_SIZE = 256
PREFIX_IMAGE = "__preconditioning_image"
ITEM_SHARD_BYTES = 128 * 1024**2
ROW_GROUP_BYTES = 32 * 1024**2


def write_json(path, values):
    path.write_text(json.dumps(values), encoding="utf-8")


def read_contract(path, format_name):
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict) or values.get("format") != format_name:
        raise ValueError(f"{path}: expected {format_name}")
    require_contract_version(
        format_name, values.get("version"), ContractVersions.INDEXED_SEQUENCES
    )
    return values


def is_indexed_view(path):
    if not path:
        return False
    manifest, _ = indexed_reference(path)
    if manifest.suffix.lower() != ".json" or not manifest.is_file():
        return False
    with manifest.open(encoding="utf-8") as stream:
        values = json.load(stream)
    return isinstance(values, dict) and values.get("format") == DATASET_FORMAT


def prepared_split_form(path: Path) -> Literal["file", "folder", "indexed"]:
    if is_indexed_view(path):
        return "indexed"
    if path.is_dir():
        return "folder"
    if not path.is_file():
        raise ValueError(f"Training data path {str(path)!r} does not exist")
    return "file"


class _ShardBuffer:
    """Append Arrow tables to bounded Parquet shards in input order."""

    def __init__(self, root, prefix):
        self.root = root
        self.prefix = prefix
        self.shards = {}
        self.tables = []
        self.spans = []
        self.size = 0

    def append(self, frame, sequence=None):
        # A sliced Polars struct can expose a parent offset relative to its unsliced
        # buffer and child arrays relative to the slice. Align those before Arrow I/O.
        table = frame.with_columns(
            pl.col(pl.Struct).gather(pl.int_range(pl.len(), dtype=pl.get_index_type()))
        ).to_arrow()
        if self.tables and table.schema != self.tables[0].schema:
            self.flush()
        while len(table):
            available = ITEM_SHARD_BYTES - self.size
            count = len(table)
            if table.nbytes > available:
                low, high = 0, count
                while low < high:
                    mid = (low + high + 1) // 2
                    if table.slice(0, mid).nbytes <= available:
                        low = mid
                    else:
                        high = mid - 1
                if low == 0 and self.tables:
                    self.flush()
                    continue
                count = max(1, low)  # One physical row can exceed the target.
            part = table.slice(0, count)
            self.tables.append(part)
            self.size += part.nbytes
            if sequence is not None:
                if self.spans and self.spans[-1][0] == sequence:
                    self.spans[-1][1] += count
                else:
                    self.spans.append([sequence, count])
            table = table.slice(count)
            if len(table) or self.size >= ITEM_SHARD_BYTES:
                self.flush()

    def flush(self):
        if not self.tables:
            return
        name = f"{self.prefix}-{len(self.shards):08d}.parquet"
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.concat_tables(self.tables)
        group_size = min(
            ROW_GROUP_SIZE, max(1, len(table) * ROW_GROUP_BYTES // max(1, self.size))
        )
        pq.write_table(table, path, compression="zstd", row_group_size=group_size)
        self.shards[name] = self.spans
        self.spans = []
        self.tables.clear()
        self.size = 0


class IndexedSequenceWriter:
    """Write each encoded sequence once, sharing its item shards across splits."""

    def __init__(self, output_path, *, transient=False):
        self.transient = transient
        self.buffered_items = None
        self.buffered_static = None
        self.destination = Path(output_path).absolute()
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        if self.destination.exists():
            raise FileExistsError(self.destination)
        self.root = Path(
            mkdtemp(prefix=f".{self.destination.name}-", dir=self.destination.parent)
        )
        self.workspace = self.root / "scratch"
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.files = []
        self.sequences = {}
        self.split_ranges = {}
        self.items = _ShardBuffer(self.root, "items")
        self.static = _ShardBuffer(self.root, "static/part")
        self.shards = self.items.shards
        self.static_path = None
        self.static_records = None
        self.media = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.root.exists():
            rmtree(self.root)

    def bind_media(self, binding, config):
        if config.embed_media:
            from sequifier.io.media_preparation import EmbeddedMedia

            self.media = EmbeddedMedia(binding, config.project_root)

    def add(
        self,
        items,
        ranges,
        *,
        episode_id=None,
        group_id=None,
        trajectory=None,
        aliases=None,
    ):
        items = ordered_sequence_rows(items)
        ids = items["sequenceId"].unique()
        if len(ids) != 1 or not ids.dtype.is_integer() or ids.null_count():
            raise ValueError("Indexed sequence writes require one nonempty sequence")
        sequence = int(ids.item())
        if sequence in self.sequences:
            raise ValueError(f"Duplicate indexed sequence {sequence}")
        record: dict = {"position": int(items["itemPosition"][0]), "length": len(items)}
        if episode_id is not None:
            record["episode_id"] = episode_id
        if group_id is not None:
            record["group_id"] = group_id
        if trajectory:
            record["trajectory"] = trajectory
        if aliases:
            resets = {
                alias: items[alias][0]
                for alias, source in aliases.items()
                if items[alias][0] != items[source][0]
            }
            if resets:
                record["initial_values"] = resets
            items = items.drop(list(aliases))
        self.sequences[sequence] = record
        for split, (low, high) in ranges.items():
            self.split_ranges.setdefault(str(split), []).append((sequence, low, high))
        frames = self.media.frames(sequence, items, record) if self.media else (items,)
        for frame in frames:
            self.items.append(frame.drop("sequenceId"), sequence)

    def split_sequence_ids(self, split):
        return {sequence for sequence, _, _ in self.split_ranges.get(str(split), ())}

    def add_static(self, static):
        frames = self.media.static_frames(static) if self.media else (static,)
        for frame in frames:
            self.static.append(frame)

    def finish_items(self):
        # A one-shot reader can consume the bounded Arrow buffer directly. Once
        # a table has spilled, keep using the ordinary sharded reader for it.
        if self.transient and not self.items.shards and self.items.tables:
            self.buffered_items = _BufferedRows(pa.concat_tables(self.items.tables))
        else:
            self.items.flush()
        if (
            self.media
            and self.media.binding.prefix
            and not (self.static.shards or self.static.tables)
        ):
            self.add_static(
                pl.DataFrame(
                    {"sequenceId": list(self.sequences)},
                    schema={"sequenceId": pl.Int64},
                )
            )
        if not self.static.shards and self.static.tables:
            table = pa.concat_tables(self.static.tables)
            if self.transient:
                self.buffered_static = pl.DataFrame(table)
            elif (
                table.nbytes <= INLINE_STATIC_LIMIT
                and PREFIX_IMAGE not in table.column_names
            ):
                self.static_records = inline_static_records(table.to_pylist())
        if self.buffered_static is None and not self.static_records:
            self.static.flush()
        self.files.extend(self.root / name for name in self.items.shards)
        static_files = [self.root / name for name in self.static.shards]
        if len(static_files) == 1:
            self.static_path = "static.parquet"
            self.files.append(static_files[0].rename(self.root / self.static_path))
            static_files[0].parent.rmdir()
        elif static_files:
            self.static_path = "static"
            self.files.extend(static_files)
        if self.workspace.exists():
            rmtree(self.workspace)

    def publish(
        self,
        metadata,
        *,
        feature_columns,
        provenance=None,
        prediction=False,
    ):
        self.finish_items()
        metadata = dict(metadata)
        metadata["static_features_path"] = self.static_path
        columns = set(feature_columns) | set(metadata.get("static_columns", ()))
        for field in (
            "column_data_types",
            "id_maps",
            "categorical_label_types",
            "n_classes",
            "cardinality_config",
            "feedback_initial_values",
            "discretization_config",
            "selected_columns_statistics",
        ):
            metadata[field] = {
                name: value
                for name, value in metadata.get(field, {}).items()
                if name in columns
            }
        if not self.sequences:
            raise ValueError("Indexed output requires at least one sequence")
        manifest_path = self.root / "dataset.json"
        splits = (
            {"predict": None}
            if prediction
            else {
                name: self.split_ranges.get(str(index), [])
                for index, name in enumerate(metadata["split_names"])
            }
        )
        metadata.update(indexed_split_fields(splits, manifest_path))
        values = DatasetMetadata.model_validate(metadata)
        manifest = {
            "format": DATASET_FORMAT,
            "version": ContractVersions.INDEXED_SEQUENCES,
            "metadata": values.model_dump(
                mode="json", exclude={"split_names", "split_paths", "indexed_views"}
            ),
            "splits": splits,
            "sequences": self.sequences,
            "shards": self.shards,
            "members": sorted(
                {str(path.relative_to(self.root)) for path in self.files}
            ),
        }
        if self.static_records:
            manifest["static_records"] = self.static_records
        if provenance is not None:
            manifest["provenance"] = provenance
        if self.transient:
            manifest["sequences"] = {str(k): v for k, v in self.sequences.items()}
            if self.buffered_items is not None:
                manifest["shards"]["buffer"] = self.items.spans
            self.prediction = IndexedView(
                self.destination / "dataset.json#predict",
                self.destination / "dataset.json",
                {"view": "predict", "ranges": [], "shards": list(self.shards)},
                manifest,
                self.buffered_items,
                self.buffered_static,
            )
        else:
            write_json(manifest_path, manifest)
        os.rename(self.root, self.destination)

    def prediction_view(self):
        if self.transient:
            return self.prediction
        return IndexedView.load(self.destination / "dataset.json#predict")


class _BufferedRows:
    """One bounded group with the same range operations as a Parquet shard."""

    def __init__(self, table):
        self.table = table
        self.columns = table.column_names
        self.offsets = [0, len(table)]

    def locate(self, row):
        return 0, row

    def read(self, start, stop, columns):
        return pl.DataFrame(self.table.select(columns).slice(start, stop - start))

    def read_row_group(self, group, columns):
        return self.table.select(columns)


@dataclass
class IndexedView:
    path: Path
    manifest_path: Path
    view: dict
    dataset: dict
    buffered_items: _BufferedRows | None = None
    buffered_static: pl.DataFrame | None = None

    @classmethod
    def load(cls, path):
        manifest, name = indexed_reference(Path(path).absolute())
        dataset = read_contract(manifest, DATASET_FORMAT)
        splits = dataset["splits"]
        if name is None and len(splits) == 1:
            name = next(iter(splits))
        if name not in splits:
            raise ValueError(
                f"{manifest}: select an indexed split using #<name>; available splits are {brief(splits)}"
            )
        prediction = splits[name] is None
        ranges = splits[name] or []
        selected = {sequence for sequence, _, _ in ranges}
        parts = [
            shard
            for shard, spans in dataset["shards"].items()
            if prediction or any(sequence in selected for sequence, _ in spans)
        ]
        members = dataset["members"]
        if (
            not isinstance(members, list)
            or not all(
                isinstance(p, str)
                and p
                and not Path(p).is_absolute()
                and ".." not in Path(p).parts
                for p in members
            )
            or not set(parts).issubset(members)
        ):
            raise ValueError(f"{manifest}: invalid indexed member list")
        view = {
            "view": "predict" if prediction else str(list(splits).index(name)),
            "ranges": ranges,
            "shards": parts,
        }
        static = None
        if records := dataset.get("static_records"):
            from sequifier.helpers import polars_dtype_from_name

            types = dataset["metadata"]["column_data_types"]
            static = pl.DataFrame(
                records,
                schema_overrides={
                    "sequenceId": pl.Int64,
                    **{
                        column: polars_dtype_from_name(types[column])
                        for column in dataset["metadata"]["static_columns"]
                    },
                },
            )
        return cls(
            manifest.with_name(f"{manifest.name}#{name}"),
            manifest,
            view,
            dataset,
            buffered_static=static,
        )

    @property
    def root(self):
        return self.manifest_path.parent

    @property
    def metadata_path(self):
        return self.manifest_path

    @cached_property
    def item_shards(self):
        if self.buffered_items is not None:
            return {"buffer": self.buffered_items}
        return {name: ParquetRows(self.root / name) for name in self.view["shards"]}

    def dependencies(self):
        return [
            self.manifest_path,
            *(self.root / name for name in self.selected_members()),
        ]

    def selected_members(self):
        unused = self.dataset["shards"].keys() - self.item_shards.keys()
        return [name for name in self.dataset["members"] if name not in unused]

    def input_files(self, *, include_media=False):
        self.validate_resources()
        paths = self.dependencies()
        if not include_media:
            return paths
        from sequifier.io.images import media_files

        prefix = self._metadata.preconditioning_image
        locations = [source.path for source in self._metadata.image_sources.values()]
        if prefix and prefix.paths:
            locations.extend(prefix.paths.values())
        for location in filter(None, locations):
            paths.extend(media_files(location, str(self.root)))
        return paths

    @cached_property
    def _metadata(self):
        return resolve_dataset_metadata(
            indexed_metadata(self.dataset, self.manifest_path), self.manifest_path
        )

    @cached_property
    def incoming_action_columns(self):
        """Recover feedback roles on plain predictions as well as recorded sequences."""
        provenance = self.dataset.get("provenance", {})
        return provenance.get("action_columns") or RecordedActions.fitted_columns(
            self._metadata.arrival_action_columns, provenance.get("action_aliases")
        )

    @cached_property
    def decoder(self):
        from sequifier.io.feature_fitting import FeatureDecoder

        return FeatureDecoder(
            self._metadata, action_columns=self.incoming_action_columns
        )

    def metadata(self):
        return self._metadata.model_copy(deep=True)

    @cached_property
    def curriculum_columns(self):
        """Public names in the order WindowIndex reads the physical columns."""
        stored = getattr(self._metadata, "indexed_curriculum_columns", ())
        return tuple(map(source_curriculum_column, stored))

    @property
    def static_path(self):
        return self._metadata.static_features_path

    def scan_static(self):
        if self.buffered_static is not None:
            return self.buffered_static.lazy()
        if self.static_path is None:
            raise ValueError(f"{self.path}: no static feature table")
        return pl.scan_parquet(self.static_path)

    def image_store(self, sources=None, prefix=None, *, project_root=None):
        from sequifier.io.images import ImageStore

        if sources is None:
            sources = self._metadata.image_sources
            prefix = self._metadata.preconditioning_image
        if not sources and prefix is None:
            return None
        if self._metadata.indexed_inline_media:
            if any(source.path for source in sources.values()) or (
                prefix is not None and prefix.paths is not None
            ):
                raise ValueError(
                    "Indexed inline media cannot bind external image paths"
                )
            return IndexedImageStore(self, sources, prefix)
        return ImageStore(sources, prefix, project_root or str(self.root))

    @cached_property
    def locations(self):
        """Map visible episodes to their physical rows and validate shard coverage."""
        locations = {}
        selected = {seq for seq, _, _ in self.view["ranges"]}
        if self.view["view"] == "predict":
            selected = set(map(int, self.dataset["sequences"]))
        for path, shard in self.item_shards.items():
            offset = 0
            for sequence, length in self.dataset["shards"][path]:
                if not is_integer(sequence) or not is_integer(length) or length <= 0:
                    raise ValueError(f"{self.path}: invalid sequence span in {path}")
                if sequence in selected:
                    spans = locations.setdefault(sequence, [])
                    first = (
                        spans[-1][1]
                        if spans
                        else self.dataset["sequences"][str(sequence)]["position"]
                    )
                    spans.append((first, first + length, path, offset))
                offset += length
            if offset != shard.offsets[-1]:
                raise ValueError(f"{self.path}: sequence lengths disagree with {path}")
        for sequence in selected:
            record = self.dataset["sequences"][str(sequence)]
            if (
                sequence not in locations
                or locations[sequence][-1][1] != record["position"] + record["length"]
            ):
                raise ValueError(
                    f"{self.path}: incomplete item spans for sequence {sequence}"
                )
        return locations

    def locate(self, sequence, position):
        spans = self.locations[sequence]
        index = bisect_right(spans, position, key=lambda span: span[0]) - 1
        if index < 0 or position >= spans[index][1]:
            raise ValueError(
                f"Invalid indexed position {position} for sequence {sequence}"
            )
        first, _, path, offset = spans[index]
        return path, offset + position - first

    def validate_resources(self):
        locations = self.locations
        for seq, low, high in self.view["ranges"]:
            if not all(map(is_integer, (seq, low, high))) or seq not in locations:
                raise ValueError(f"{self.path}: invalid split sequence {seq!r}")
            first = self.dataset["sequences"][str(seq)]["position"]
            if not first <= low < high <= locations[seq][-1][1]:
                raise ValueError(f"{self.path}: invalid split range for sequence {seq}")
        metadata = self._metadata
        normalization_statistics(metadata.selected_columns_statistics)
        for column, mapping in metadata.id_maps.items():
            count = metadata.n_classes.get(column, 0)
            if column in metadata.column_data_types and any(
                not 0 <= code < count for code in mapping.values()
            ):
                raise ValueError(
                    f"{self.path}: {column} has IDs outside its vocabulary"
                )

        resources = set()
        resources.update(
            shard.path
            for shard in self.item_shards.values()
            if isinstance(shard, ParquetRows)
        )
        for source in metadata.image_sources.values():
            if source.video_index_paths and not set(locations).issubset(
                source.video_index_paths
            ):
                raise ValueError(f"{self.path}: incomplete video indexes")
            indexes = [source.time_index_path, *source.video_index_paths.values()]
            if metadata.indexed_inline_media == bool(source.path) or (
                metadata.indexed_inline_media and any(indexes)
            ):
                raise ValueError(
                    f"{self.path}: image resources disagree with the storage mode"
                )
            resources.update(Path(path) for path in indexes if path)
        prefix = metadata.preconditioning_image
        if prefix and metadata.indexed_inline_media == bool(prefix.paths):
            raise ValueError(
                f"{self.path}: preconditioning images disagree with the storage mode"
            )
        if self.static_path:
            static = Path(self.static_path)
            resources.update(static.glob("*.parquet") if static.is_dir() else [static])
        if missing := resources - {
            self.root / name for name in self.dataset["members"]
        }:
            raise InputError(
                f"{self.path}: unlisted dataset resources: {brief(sorted(missing))}"
            )

        columns = set(metadata.static_columns)
        if missing := columns - metadata.column_data_types.keys():
            raise InputError(
                f"{self.path}: static features lack dtypes: {brief(sorted(missing))}"
            )
        if prefix and metadata.indexed_inline_media:
            columns.add(PREFIX_IMAGE)
        if not self.static_path and self.buffered_static is None:
            if columns:
                raise ValueError(f"{self.path}: static features require a static table")
            return
        static = self.scan_static()
        if missing := (columns | {"sequenceId"}) - set(static.collect_schema().names()):
            raise InputError(
                f"{self.path}: static table lacks columns: {brief(sorted(missing))}"
            )
        select_static_rows(static.select("sequenceId").collect(), locations)

    def validate_item_columns(self, required):
        required = set(required) - {"sequenceId"}
        metadata = self._metadata
        masks = {depth_mask_metadata_key(name) for name in metadata.depth_layouts.root}
        coordinates = {"sequenceId", "itemPosition"}
        for shard in self.item_shards.values():
            if isinstance(shard, ParquetRows):
                location = shard.path
                schema = pl.scan_parquet(shard.path).collect_schema()
            else:
                location = self.path
                schema = pl.DataFrame(shard.table).schema
            aliases = self.dataset["metadata"].get("indexed_column_aliases", {})
            if missing := {
                name for name in required if aliases.get(name, name) not in schema
            }:
                raise InputError(
                    f"{location} lacks stored features: {brief(sorted(missing))}"
                )
            for column in required:
                dtype = schema[aliases.get(column, column)]
                if column in masks or metadata.depth_layouts.is_deep_column(column):
                    if not isinstance(dtype, (pl.List, pl.Array)):
                        raise ValueError(f"{location} needs a depth array for {column}")
                    dtype = dtype.inner
                declared = metadata.column_data_types.get(column, "").lower()
                if (
                    (column == metadata.raw_mask_column and dtype != pl.Boolean)
                    or (column in masks and dtype != pl.Boolean)
                    or (
                        ("int" in declared or column in coordinates)
                        and not dtype.is_integer()
                    )
                    or ("float" in declared and not dtype.is_float())
                ):
                    raise ValueError(
                        f"{location} has an incompatible dtype for {column}: {dtype}"
                    )

    @property
    def is_fitting_split(self):
        split = self.view["view"]
        return split != "predict" and int(split) in self._metadata.fit_split_indices

    @cached_property
    def fitted_sequences(self):
        """Sequence IDs appearing in a fitted split."""
        return {
            sequence
            for index in self._metadata.fit_split_indices
            for sequence, _, _ in self.dataset["splits"][
                self._metadata.split_names[index]
            ]
        }

    def split_bounds(self):
        return {sequence: (low, high) for sequence, low, high in self.view["ranges"]}

    @property
    def has_arrival_rows(self):
        return bool(self.dataset.get("provenance", {}).get("action_columns"))

    def window_range(self, sequence, low, high, width=None):
        metadata = self._metadata
        split = int(self.view["view"])
        width = width if width is not None else metadata.width_for_split(split)
        return WindowRange(
            self.dataset["sequences"][str(sequence)]["position"],
            low,
            high,
            width,
            getattr(metadata, "window_stride", None) or width,
            PredictionAlignment.for_split(metadata, split),
            self.has_arrival_rows,
        )

    def policy_history_start(self, sequence, low, context_length):
        """The first target at low uses the history ending at low - 1."""
        first = self.dataset["sequences"][str(sequence)]["position"]
        return max(first, low - context_length)

    def policy_intervals(self, sequence, low, high, context_length):
        interval = self.window_range(sequence, low, high)
        for start, stop in interval.covered_intervals():
            # A policy can look back across the split boundary regardless of
            # how the features were prepared. Gaps in sparse coverage reset it.
            if start <= low:
                start = self.policy_history_start(sequence, low, context_length)
            yield start, stop

    def layout(self, window_view):
        metadata = self._metadata
        index = int(self.view["view"])
        base = metadata.layout_for_split(index)
        offset = max(base.max_target_offset, window_view.target_offset)
        width = window_view.context_length + offset
        alignment = PredictionAlignment.for_split(metadata, index)
        if alignment:
            width = alignment.required_width(window_view.context_length, offset)
        return StoredWindowLayout(max(width, base.window_length), offset)

    def prediction_entries(self, context, offset, stride, right_edge, forecast):
        """Build prediction coordinates for a dataset without training splits."""
        for sequence, record in sorted(
            self.dataset["sequences"].items(), key=lambda entry: int(entry[0])
        ):
            first = record["position"]
            end = first + record["length"]
            latest = end - context
            # Only observed forecasts need room for a target after the input.
            if forecast and not right_edge:
                latest -= offset
            if right_edge or latest < first:
                starts = (latest,)
            else:
                earliest = first + (latest - first) % stride
                # BERT and embeddings read observed positions. Keep the stride
                # anchored at the newest item and pad a partial leading window.
                previous = earliest - stride
                if not forecast and earliest > first and previous + context > first:
                    earliest = previous
                starts = range(earliest, latest + 1, stride)
            for index, start in enumerate(starts):
                yield {
                    "sequence": int(sequence),
                    "id": index,
                    "start": start,
                    "pad": min(context, max(0, first - start)),
                    "low": end if right_edge and forecast else first,
                    "high": end + offset if right_edge and forecast else end,
                    "curriculum": [],
                }

    def read(
        self, sequence, start=None, end=None, columns=None, *, exclude=()
    ) -> pl.DataFrame:
        spans = self.locations[sequence]
        low = spans[0][0] if start is None else max(spans[0][0], start)
        high = spans[-1][1] if end is None else min(end, spans[-1][1])
        if low >= high:
            raise ValueError(f"Empty indexed read for sequence {sequence}")
        first_span = bisect_right(spans, low, key=lambda span: span[0]) - 1
        aliases = self.dataset["metadata"].get("indexed_column_aliases", {})
        if columns is None:
            names = self.item_shards[spans[first_span][2]].columns
            columns = ["sequenceId", *names, *aliases]
        selected = [name for name in columns if name not in exclude]
        record = self.dataset["sequences"][str(sequence)]
        constants = {
            "sequenceName": record.get("episode_id"),
            "groupId": record.get("group_id"),
        }
        constants = {
            key: value
            for key, value in constants.items()
            if key not in self.item_shards[spans[first_span][2]].columns
        }
        physical = list(
            dict.fromkeys(
                aliases.get(name, name)
                for name in selected
                if name != "sequenceId" and name not in constants
            )
        )
        frames = []
        for index in range(first_span, len(spans)):
            first, last, name, offset = spans[index]
            if first >= high:
                break
            left, right = max(low, first), min(high, last)
            frame = pl.DataFrame()
            if physical:
                frame = self.item_shards[name].read(
                    offset + left - first,
                    offset + right - first,
                    physical,
                )
            frames.append(
                frame.select(
                    pl.repeat(sequence, right - left, dtype=pl.Int64).alias(column)
                    if column == "sequenceId"
                    else pl.repeat(
                        constants[column], right - left, dtype=pl.String
                    ).alias(column)
                    if column in constants
                    else pl.col(aliases.get(column, column)).alias(column)
                    for column in selected
                )
            )
        result = frames[0] if len(frames) == 1 else pl.concat(frames)
        if low == record["position"]:
            for key, value in record.get("initial_values", {}).items():
                if key in selected:
                    result[0, key] = value
        return result

    def tensor_batches(
        self, metadata, columns, width, entries=None, *, partition=(0, 1)
    ):
        if entries is None:
            chunks = WindowIndex(self, width).chunks()
        else:
            rows = iter(entries)
            chunks = iter(lambda: list(islice(rows, WINDOW_CHUNK_SIZE)), [])
        for chunk in islice(chunks, partition[0], None, partition[1]):
            yield self.tensor_batch(chunk, metadata, columns, width)

    def tensor_batch(self, entries, metadata: DatasetMetadata, columns, width):
        layouts = metadata.depth_layouts
        masks = {name: depth_mask_metadata_key(name) for name in layouts.root}
        features = {}
        for column in columns:
            layout = layouts.layout_for_column(column)
            shape = (len(entries), width)
            if layout is not None:
                shape += (layout.max_depth_length,)
            features[column] = torch.zeros(
                shape, dtype=PANDAS_TO_TORCH_TYPES[metadata.column_data_types[column]]
            )
        depth_masks = {
            name: torch.zeros(
                (len(entries), width, layouts.root[name].max_depth_length),
                dtype=torch.bool,
            )
            for name in masks
        }
        selected = [*columns, *masks.values()]
        mask_column = self._metadata.raw_mask_column
        observation_mask = None
        if mask_column:
            selected.append(mask_column)
            observation_mask = torch.zeros((len(entries), width), dtype=torch.bool)
        for sequence, rows in groupby(
            enumerate(entries), key=lambda pair: pair[1]["sequence"]
        ):
            rows = [
                (
                    i,
                    entry,
                    entry["start"] + entry["pad"],
                    min(entry["start"] + width, entry["high"]),
                )
                for i, entry in rows
            ]
            rows = [row for row in rows if row[2] < row[3]]
            if not rows:
                continue
            low, high = min(row[2] for row in rows), max(row[3] for row in rows)
            record = self.dataset["sequences"][str(sequence)]
            last = record["position"] + record["length"]
            low = max(low, record["position"])
            frame = (
                self.read(sequence, low, high, selected)
                if high - low <= width * len(rows) and low < last and selected
                else None
            )
            for i, entry, start, stop in rows:
                if start >= last or not selected:
                    continue
                items = (
                    frame.slice(start - low, stop - start)
                    if frame is not None
                    else self.read(sequence, start, stop, selected)
                )
                output = slice(entry["pad"], entry["pad"] + len(items))
                if observation_mask is not None:
                    observation_mask[i, output] = torch.tensor(
                        items[mask_column].to_numpy(), dtype=torch.bool
                    )
                for column, destination in features.items():
                    values = (
                        items[column].to_list()
                        if destination.ndim == 3
                        else items[column].to_numpy()
                    )
                    destination[i, output] = torch.tensor(
                        np.asarray(values), dtype=destination.dtype
                    )
                for name, column in masks.items():
                    depth_masks[name][i, output] = torch.tensor(
                        items[column].to_list(), dtype=torch.bool
                    )

        def vector(key):
            return torch.tensor([entry[key] for entry in entries], dtype=torch.int64)

        curriculum = entries[0]["curriculum"]
        return StoredTensorBatch(
            sequences=features,
            observation_mask=observation_mask,
            sequence_ids=vector("sequence"),
            subsequence_ids=vector("id"),
            start_item_positions=vector("start"),
            left_pad_lengths=vector("pad"),
            split_start_item_positions=vector("low"),
            split_end_item_positions=vector("high"),
            depth_valid_masks=depth_masks,
            sample_positions=vector("curriculum") if curriculum else None,
            curriculum_columns=self.curriculum_columns if curriculum else (),
        )


class WindowIndex:
    """Count and read bounded slices of windows derived from split ranges."""

    def __init__(self, view: IndexedView, width: int):
        self.view = view
        self.width = width
        self.curriculum = getattr(view._metadata, "indexed_curriculum_columns", ())
        self.ends = []
        self.count = 0
        self.ranges = view.view["ranges"]
        for sequence, low, high in self.ranges:
            self.count += view.window_range(sequence, low, high, width).count
            self.ends.append(self.count)

    @property
    def chunk_count(self):
        return (self.count + WINDOW_CHUNK_SIZE - 1) // WINDOW_CHUNK_SIZE

    def chunks(self, *, coordinates_only=False):
        for group in range(self.chunk_count):
            yield self.read_chunk(group, coordinates_only=coordinates_only)

    def read_chunk(self, group, *, coordinates_only=False):
        if not 0 <= group < self.chunk_count:
            raise IndexError(group)
        start = group * WINDOW_CHUNK_SIZE
        end = min(start + WINDOW_CHUNK_SIZE, self.count)
        rows = []
        part = bisect_right(self.ends, start)
        while start < end:
            sequence, low, high = self.ranges[part]
            base = self.ends[part - 1] if part else 0
            stop = min(end, self.ends[part])
            interval = self.view.window_range(sequence, low, high, self.width)
            placement = interval.placement(start - base, stop - base)
            rows.extend(
                self._entries(sequence, placement, start - base, coordinates_only)
            )
            start, part = stop, part + 1
        return rows

    def _entries(self, sequence, placement, first_id, coordinates_only):
        samples = [()] * len(placement.starts)
        if self.curriculum and not coordinates_only:
            for windows, first, last in placement.coverage():
                frame = self.view.read(sequence, first, last, self.curriculum)
                columns = {name: frame[name].to_numpy() for name in self.curriculum}
                samples[windows] = placement.curriculum(
                    columns, first, sequence, windows, first_id + windows.start
                ).tolist()
        for index, (start, pad) in enumerate(placement):
            yield {
                "sequence": sequence,
                "id": first_id + index,
                "start": start,
                "pad": pad,
                "low": placement.low,
                "high": placement.high,
                "curriculum": samples[index],
            }


class IndexedImageStore:
    """Gather already aligned frames stored in an indexed sequence."""

    def __init__(self, view, sources, prefix):
        self.view, self.sources, self.prefix = view, sources, prefix

    def _gather_frames(self, fields, sequence_ids, positions, valid):
        rows, steps = valid.nonzero(as_tuple=True)
        requests = {}
        for row, step, sequence, position in zip(
            rows.tolist(),
            steps.tolist(),
            sequence_ids[rows].tolist(),
            positions[rows, steps].tolist(),
            strict=True,
        ):
            path, physical = self.view.locate(sequence, position)
            group, offset = self.view.item_shards[path].locate(physical)
            groups = requests.setdefault(path, {})
            groups.setdefault(group, []).append((row, step, offset))

        for path, groups in requests.items():
            reader = self.view.item_shards[path]
            with (
                pq.ParquetFile(reader.path)
                if isinstance(reader, ParquetRows)
                else nullcontext(reader)
            ) as file:
                for group, requests_in_group in groups.items():
                    batch_rows, batch_steps, offsets = zip(*requests_in_group)
                    table = file.read_row_group(group, columns=list(fields))
                    table = table.take(pa.array(offsets, type=pa.int64()))
                    for name, tensor in fields.items():
                        # A fixed-size array checks each stored dimension and exposes
                        # dense pixels or masks to NumPy without Python pixel lists.
                        dtype = pl.UInt8 if tensor.dtype == torch.uint8 else pl.Boolean
                        shape = tuple(tensor.shape[2:])
                        values = pl.from_arrow(table[name]).cast(pl.Array(dtype, shape))
                        tensor.numpy()[batch_rows, batch_steps] = values.to_numpy()

    def gather(self, sequence_ids, positions, valid):
        inputs, masks = {}, {}
        for name, source in self.sources.items():
            shape = (*positions.shape, source.frame_capacity)
            inputs[f"__image:{name}"] = torch.zeros(
                (*shape, 3, source.crop_size, source.crop_size), dtype=torch.uint8
            )
            masks[f"__image_mask:{name}"] = torch.zeros(shape, dtype=torch.bool)
        fields = {**inputs, **masks}
        if fields:
            self._gather_frames(fields, sequence_ids, positions, valid)
        if self.prefix is not None:
            ids = sequence_ids.tolist()
            rows = (
                self.view.scan_static()
                .filter(pl.col("sequenceId").is_in(ids))
                .select("sequenceId", PREFIX_IMAGE)
                .collect()
            )
            prefixes = dict(rows.iter_rows())
            inputs[PREFIX_IMAGE] = torch.as_tensor(
                [prefixes[sequence] for sequence in ids], dtype=torch.uint8
            )
        return inputs, masks
