"""Prepare external media and bind its resources to a published dataset."""

import json
import os
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from shutil import copyfile

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from sequifier.config.image_config import (
    ImageSourceConfig,
    PreconditioningImageConfig,
    image_columns,
)
from sequifier.io.atomic import atomic_path
from sequifier.io.images import (
    ImageStore,
    _index,
    _scan_video,
    _source_frame_times,
    _time_ms,
    item_time_mode,
)
from sequifier.io.indexed_sequences import PREFIX_IMAGE, ROW_GROUP_SIZE
from sequifier.io.sequence import CONTEXT_RECORDS, seed_metadata, validate_sequence_ids
from sequifier.planning.artifacts import ProjectFiles


@dataclass(frozen=True)
class MediaBinding:
    sources: dict[str, ImageSourceConfig]
    prefix: PreconditioningImageConfig | None

    def stored_policy(self, policy):
        temporal = image_columns(self.sources)
        return policy.model_copy(
            update={
                "observation_columns": [
                    name for name in policy.observation_columns if name not in temporal
                ],
                "static_columns": [
                    name for name in policy.static_columns if name != PREFIX_IMAGE
                ],
            }
        )

    def metadata(self, *, inline=False):
        prefix = self.prefix
        if inline and prefix:
            prefix = prefix.model_copy(
                update={"paths": None, "view_names": sorted(prefix.views)}
            )
        metadata: dict = {
            "image_sources": {
                name: source.compatibility_signature()
                if inline
                else source.model_dump(mode="json")
                for name, source in self.sources.items()
            },
            "preconditioning_image": prefix.model_dump(mode="json") if prefix else None,
        }
        if inline:
            metadata["indexed_inline_media"] = bool(self.sources or prefix)
        return metadata

    def publish(self, writer, config):
        """Publish the external binding or embed its media into the completed tables."""
        if config.embed_media:
            metadata = self.metadata(inline=True)
            self._embed_items(writer, config.project_root, metadata)
            return metadata

        metadata = self.metadata()
        root = Path(config.project_root)
        destination = config._published_directory or writer.destination

        def member(source, name):
            target = writer.root / name
            if root / source != target and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                copyfile(root / source, target)
            writer.files.append(target)
            return name

        for i, source in enumerate(metadata["image_sources"].values()):
            source["path"] = os.path.relpath(root / source["path"], destination)
            if path := source["time_index_path"]:
                source["time_index_path"] = member(path, "item-times.parquet")
            source["video_index_paths"] = {
                sequence: member(path, f"video-indexes/view-{i}-{sequence}.json")
                for sequence, path in source["video_index_paths"].items()
            }
        if prefix := metadata["preconditioning_image"]:
            prefix["paths"] = {
                name: os.path.relpath(root / path, destination)
                for name, path in prefix["paths"].items()
            }
        return metadata

    def _embed_items(self, writer, project_root, metadata):
        """Embed once at publication, leaving resumable item checkpoints untouched."""
        store = ImageStore(self.sources, self.prefix, str(project_root))
        frame_bytes = sum(
            s.frame_capacity * 3 * s.crop_size**2 for s in self.sources.values()
        )
        if self.sources:
            for sequence, record in writer.sequences.items():
                path = writer.root / record["path"]
                record["offsets"] = _write_batches(
                    path,
                    _embedded_frames(
                        path, sequence, store, _media_batch_size(frame_bytes)
                    ),
                )
                if payload := (record.get("trajectory") or {}).get("context"):
                    context = CONTEXT_RECORDS.validate_json(payload)
                    record["trajectory"].update(
                        seed_metadata(
                            store.complete_context(
                                context, sequence, record["position"]
                            )
                        )
                    )
        if self.prefix:
            path = writer.root / "static.parquet"
            size = _media_batch_size(
                len(self.prefix.views) * 3 * self.prefix.crop_size**2
            )

            static_rows = (
                _parquet_batches(path, size)
                if path.exists()
                else pl.DataFrame({"sequenceId": list(writer.sequences)}).iter_slices(
                    size
                )
            )
            _write_batches(
                path,
                (
                    rows.with_columns(
                        pl.Series(
                            PREFIX_IMAGE,
                            store.gather_prefix(rows["sequenceId"]).numpy(),
                        )
                    )
                    for rows in static_rows
                ),
            )
            if path not in writer.files:
                writer.files.append(path)
            metadata["static_features_path"] = path.name


def _media_batch_size(row_bytes):
    return min(ROW_GROUP_SIZE, max(1, (32 * 1024**2) // row_bytes))


def _parquet_batches(path, size):
    with pq.ParquetFile(path) as file:
        for batch in file.iter_batches(batch_size=size):
            yield pl.DataFrame(pa.Table.from_batches([batch]))


def _embedded_frames(path, sequence, store, batch_size):
    for rows in _parquet_batches(path, batch_size):
        frames = store.sequence_frames(sequence, rows["itemPosition"])
        yield rows.with_columns(pl.Series(k, v.numpy()) for k, v in frames.items())


def _write_batches(path, frames):
    offsets = [0]
    with atomic_path(path, track=False) as temporary:
        tables = (rows.to_arrow() for rows in frames)
        first = next(tables)
        with pq.ParquetWriter(temporary, first.schema) as output:
            for table in chain((first,), tables):
                output.write_table(table, row_group_size=len(table))
                offsets.append(offsets[-1] + len(table))
    return offsets


def _coordinates(paths, time_column, max_rows, repeated, read_format):
    coordinates = ["sequenceId", "itemPosition"]
    fields = [*coordinates, time_column] if time_column else coordinates
    remaining = max_rows
    mode = None
    parts = []
    for path in map(Path, paths):
        if remaining == 0:
            break
        kind = read_format or path.suffix.lower().lstrip(".")
        scan = pl.scan_parquet(path) if kind == "parquet" else pl.scan_csv(path)
        scan = scan.select(fields)
        if remaining is not None:
            scan = scan.head(remaining)
        frame = scan.collect()
        if remaining is not None:
            remaining -= frame.height
        if frame.is_empty():
            continue
        for column in coordinates:
            validate_sequence_ids(frame, column)
        frame = frame.with_columns(pl.col(coordinates).cast(pl.Int64))
        if time_column:
            times = []
            for value in frame[time_column]:
                current = item_time_mode(value)
                if mode is not None and current != mode:
                    raise ValueError(
                        "time_alignment_column must use one time representation"
                    )
                mode = current
                times.append(_time_ms(value, absolute=mode == "absolute"))
            frame = frame.select(coordinates).with_columns(pl.Series("timeMs", times))
        parts.append(frame)
    if not parts:
        raise ValueError("Image sources require at least one sequence")
    rows = pl.concat(parts)
    if repeated:
        rows = rows.unique()
    positions = pl.col("itemPosition")
    summary = rows.group_by("sequenceId").agg(
        length=pl.len(),
        contiguous=(positions.min() == 0)
        & (positions.max() == pl.len() - 1)
        & (positions.n_unique() == pl.len()),
    )
    if not summary["contiguous"].all():
        raise ValueError(
            "Image sequences require contiguous itemPosition starting at zero"
        )
    lengths = dict(summary.select("sequenceId", "length").iter_rows())
    starts = {}
    if time_column:
        rows = rows.sort(coordinates)
        stamps = pl.col("timeMs")
        times = rows.group_by("sequenceId").agg(
            start=stamps.first(),
            increasing=(stamps.diff() > 0).all(),
        )
        if mode == "relative" and (times["start"] != 0).any():
            raise ValueError("Relative item time must start at 000000000")
        if not times["increasing"].all():
            raise ValueError("Item times must increase within each sequence")
        starts = dict(times.select("sequenceId", "start").iter_rows())
    return lengths, starts, mode, rows if time_column else None


def prepare_media(
    sources,
    preconditioning,
    tables,
    project_root,
    *,
    time_column,
    time_index_path,
    video_index_dir,
    max_rows=None,
    repeated=False,
    read_format=None,
):
    """Discover timing from filenames before selecting the table columns to scan."""
    from PIL import Image

    indexes = {}
    for name, source in sources.items():
        if source.path is None:
            raise ValueError(f"Image view {name!r} needs a source path")
        indexes[name] = _index(source.path, project_root, kind=source.type)
    timed_views = [name for name, (_, _, mode) in indexes.items() if mode != "none"]
    if timed_views and not time_column:
        raise ValueError(
            f"Image view {timed_views[0]!r} requires time_alignment_column"
        )
    sequence_lengths, starts, time_mode, time_index = _coordinates(
        tables, time_column if timed_views else None, max_rows, repeated, read_format
    )
    validated = {}
    for view_index, (name, source) in enumerate(sources.items()):
        index, timing, filename_mode = indexes.pop(name)
        video_paths = {}
        timed = filename_mode != "none"
        representation = filename_mode.rsplit(":", 1)[-1] if timed else None
        if timed and representation != time_mode:
            raise ValueError(
                f"Image view {name!r} uses {representation} time but "
                f"time_alignment_column uses {time_mode} time"
            )
        if timed and source.max_frames_per_item is None:
            raise ValueError(f"Timed image view {name!r} requires max_frames_per_item")
        if set(index) != set(sequence_lengths):
            raise ValueError(
                f"Image view {name!r} sequence IDs differ from tabular data: "
                f"missing={sorted(set(sequence_lengths) - set(index))[:10]}, "
                f"extra={sorted(set(index) - set(sequence_lengths))[:10]}"
            )
        for sequence_id, length in sequence_lengths.items():
            files = index[sequence_id]
            expected = source.alignment.expected_frames(length)
            record = None
            if source.type == "images":
                required = len(files) if timed else expected
                if set(files) != set(range(required)):
                    raise ValueError(
                        f"Image view {name!r}, sequence {sequence_id}: expected "
                        f"frame indices 0..{required - 1}, found {sorted(files)}"
                    )
                for file in files.values():
                    try:
                        with Image.open(file) as image:
                            image.verify()
                    except Exception as error:
                        raise ValueError(
                            f"Cannot decode image {file}: {error}"
                        ) from error
            else:
                if set(files) != {0}:
                    raise ValueError(
                        f"Video view {name!r}, sequence {sequence_id} needs one video"
                    )
                record = _scan_video(files[0])
                if not timed and (actual := len(record["pts"])) != expected:
                    raise ValueError(
                        f"Video view {name!r}, sequence {sequence_id}: "
                        f"expected {expected} decoded frames, found {actual}"
                    )
            if timed:
                times = _source_frame_times(
                    source,
                    files,
                    timing[sequence_id],
                    filename_mode,
                    record["frame_times_ms"] if record is not None else None,
                )
                if not times:
                    raise ValueError(
                        f"Image view {name!r}, sequence {sequence_id} has no frames"
                    )
                if times[0] > starts[sequence_id]:
                    raise ValueError(
                        f"Image view {name!r}, sequence {sequence_id} starts after its first item"
                    )
            if record is not None:
                path = Path(video_index_dir) / f"view-{view_index}-{sequence_id}.json"
                with atomic_path(Path(project_root) / path) as temporary:
                    temporary.write_text(json.dumps(record, separators=(",", ":")))
                video_paths[sequence_id] = str(path)
        validated[name] = source.model_copy(
            update={
                "path": ProjectFiles(project_root).name(source.path),
                "timing_mode": representation,
                "time_index_path": str(time_index_path) if timed else None,
                "video_index_paths": video_paths,
            }
        )
    if preconditioning is not None:
        if preconditioning.paths is None:
            raise ValueError("Preconditioning images need a source path")
        for name, path in preconditioning.views.items():
            index, _, _ = _index(
                path, project_root, kind="images", preconditioning=True
            )
            if set(index) != set(sequence_lengths):
                raise ValueError(
                    f"Preconditioning view {name!r} requires one image per sequence"
                )
            for frames in index.values():
                try:
                    with Image.open(frames[0]) as image:
                        image.verify()
                except Exception as error:
                    raise ValueError(
                        f"Cannot decode preconditioning image {frames[0]}: {error}"
                    ) from error
        preconditioning = preconditioning.model_copy(
            update={
                "view_names": sorted(preconditioning.views),
                "paths": {
                    name: ProjectFiles(project_root).name(path)
                    for name, path in preconditioning.views.items()
                },
            }
        )
    if time_index is not None:
        with atomic_path(Path(project_root) / time_index_path) as temporary:
            time_index.write_parquet(temporary)
    return MediaBinding(validated, preconditioning)
