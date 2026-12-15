"""Prepare external media and bind its resources to a published dataset."""

import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import polars as pl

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
    item_times: pl.DataFrame | None = None
    video_records: dict | None = None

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
            return self.metadata(inline=True)

        metadata = self.metadata()
        root = Path(config.project_root)
        destination = config._published_directory or writer.destination

        selected = set(writer.sequences)
        times = writer.root / "item-times.parquet"
        for i, source in enumerate(metadata["image_sources"].values()):
            source["path"] = os.path.relpath(root / source["path"], destination)
            if path := source["time_index_path"]:
                if not times.exists():
                    pl.scan_parquet(root / path).filter(
                        pl.col("sequenceId").is_in(sorted(selected))
                    ).sink_parquet(times)
                source["time_index_path"] = times.name
                if times not in writer.files:
                    writer.files.append(times)
            if paths := source["video_index_paths"]:
                name = f"video-indexes/view-{i}.json"
                target = writer.root / name
                original = root / next(iter(paths.values()))
                if original != target:
                    records = json.loads(original.read_text())
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(
                        json.dumps(
                            {str(s): records[str(s)] for s in sorted(selected)},
                            separators=(",", ":"),
                        )
                    )
                source["video_index_paths"] = {str(s): name for s in sorted(selected)}
                writer.files.append(target)
        if prefix := metadata["preconditioning_image"]:
            prefix["paths"] = {
                name: os.path.relpath(root / path, destination)
                for name, path in prefix["paths"].items()
            }
        return metadata


class EmbeddedMedia:
    """Bind event frames and prefix images as their final Parquet rows are written."""

    def __init__(self, binding, project_root):
        self.binding = binding
        self.store = ImageStore(
            binding.sources,
            binding.prefix,
            str(project_root),
            item_times=binding.item_times,
            video_records=binding.video_records,
        )

    def frames(self, sequence, rows, record):
        if not self.binding.sources:
            yield rows
            return
        frame_bytes = sum(
            s.frame_capacity * 3 * s.crop_size**2 for s in self.binding.sources.values()
        )
        for batch in rows.iter_slices(_media_batch_size(frame_bytes)):
            frames = self.store.sequence_frames(sequence, batch["itemPosition"])
            yield batch.with_columns(pl.Series(k, v.numpy()) for k, v in frames.items())
        if payload := (record.get("trajectory") or {}).get("context"):
            context = CONTEXT_RECORDS.validate_json(payload)
            record["trajectory"].update(
                seed_metadata(
                    self.store.complete_context(context, sequence, record["position"])
                )
            )

    def static_frames(self, rows):
        prefix = self.binding.prefix
        if not prefix:
            yield rows
            return
        size = _media_batch_size(len(prefix.views) * 3 * prefix.crop_size**2)
        for batch in rows.iter_slices(size):
            yield batch.with_columns(
                pl.Series(
                    PREFIX_IMAGE, self.store.gather_prefix(batch["sequenceId"]).numpy()
                )
            )


def _media_batch_size(row_bytes):
    return min(ROW_GROUP_SIZE, max(1, (32 * 1024**2) // row_bytes))


def add_media_hashes(config, content):
    """Compare external files only for sequences with matching table content."""
    views = [(s.path, s.type, False) for s in config.image_sources.values() if s.path]
    if prefix := config.preconditioning_image:
        views.extend((p, "images", True) for p in (prefix.paths or {}).values())
    for path, kind, static in views:
        counts = Counter(content.values())
        if len(counts) == len(content):
            break
        files, timing, _ = _index(
            path, config.project_root, kind=kind, preconditioning=static
        )
        for sid, frames in files.items():
            if sid not in content or counts[content[sid]] == 1:
                continue
            digest = hashlib.sha256()
            for frame, file in sorted(frames.items()):
                header = (frame, timing[sid][frame], file.stat().st_size)
                digest.update(str(header).encode())
                with file.open("rb") as stream:
                    while block := stream.read(1024 * 1024):
                        digest.update(block)
            content[sid] = content[sid], digest.digest()


def _coordinates(paths, time_column, max_rows, repeated, read_format):
    coordinates = ["sequenceId", "itemPosition"]
    fields = [*coordinates, time_column] if time_column else coordinates

    def scan_table(source):
        if isinstance(source, pl.LazyFrame):
            return source
        path = Path(source)
        kind = read_format or path.suffix.lower().lstrip(".")
        return pl.scan_parquet(path) if kind == "parquet" else pl.scan_csv(path)

    if repeated and max_rows is not None:
        # Depth merges files in coordinate order and counts whole outer items.
        rows = pl.concat(
            [scan_table(p).select(fields) for p in paths], how="vertical_relaxed"
        )
        items = rows.select(coordinates).unique().sort(coordinates).head(max_rows)
        paths = [rows.join(items, on=coordinates, how="semi").unique()]
        max_rows = None
    remaining = max_rows
    mode = None
    parts = []
    for source in paths:
        if remaining == 0:
            break
        scan = scan_table(source).select(fields)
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
    video_records = {}
    for view_index, (name, source) in enumerate(sources.items()):
        index, timing, filename_mode = indexes.pop(name)
        video_paths = {}
        records = {}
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
                if video_index_dir is None:
                    video_records[files[0]] = record
                else:
                    records[sequence_id] = record
        if video_index_dir is not None and records:
            path = Path(video_index_dir) / f"view-{view_index}.json"
            with atomic_path(Path(project_root) / path) as temporary:
                temporary.write_text(json.dumps(records, separators=(",", ":")))
            video_paths = dict.fromkeys(records, str(path))
        validated[name] = source.model_copy(
            update={
                "path": ProjectFiles(project_root).name(source.path),
                "timing_mode": representation,
                "time_index_path": str(time_index_path)
                if timed and time_index_path
                else None,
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
    if time_index is not None and time_index_path is not None:
        with atomic_path(Path(project_root) / time_index_path) as temporary:
            time_index.write_parquet(temporary)
        time_index = None
    return MediaBinding(validated, preconditioning, time_index, video_records or None)
