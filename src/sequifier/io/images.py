"""Validate original image media and read aligned frames without rewriting it."""

import json
import re
import tempfile
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date, datetime
from fractions import Fraction
from math import ceil
from pathlib import Path
from typing import Any, BinaryIO

import polars as pl
import torch

from sequifier.config.image_config import (
    ImageSourceConfig,
    PreconditioningImageConfig,
    image_columns,
)
from sequifier.contract_versions import ContractVersions, require_contract_version
from sequifier.diagnostics import InputError, brief
from sequifier.helpers import normalize_path
from sequifier.io.sequence import validate_sequence_ids
from sequifier.planning.artifacts import comparison

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
_IMAGE_NAME = re.compile(r"^(-?\d+)-(\d+)(?:-(\d{9}|\d{17})(?:-(\d+))?)?$")
_VIDEO_NAME = re.compile(r"^(-?\d+)(?:-(\d{9}|\d{17}))?$")
# Millisecond filenames and coarse video time bases can alternate adjacent gaps.
_FRAME_SPACING_TOLERANCE_US = 1000


@dataclass(frozen=True)
class _VideoIndex:
    pts: tuple[int, ...]
    keyframes: tuple[int, ...]
    seek_pts: tuple[int, ...]
    by_pts: dict[int, int]


def _civil_microseconds(value: datetime) -> int:
    delta = value.replace(tzinfo=None) - datetime(1970, 1, 1)
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def item_time_mode(value: Any) -> str:
    if value is None:
        raise ValueError("time_alignment_column cannot contain null")
    if isinstance(value, (date, datetime)):
        return "absolute"
    if isinstance(value, int) and not isinstance(value, bool):
        return "absolute" if len(str(value)) == 17 else "relative"
    if isinstance(value, str):
        return "relative" if len(value) == 9 and value.isdigit() else "absolute"
    raise ValueError(f"Invalid time_alignment_column value: {value!r}")


def _time_us(value: Any, *, absolute: bool) -> int:
    """Convert a civil timestamp or a clock duration to microseconds.

    Absolute timestamps are compared as written; no timezone conversion occurs.
    """
    if isinstance(value, int) and not isinstance(value, bool):
        value = str(value) if absolute else f"{value:09d}"
    if isinstance(value, datetime):
        if not absolute:
            raise ValueError(f"Invalid relative time: {value!r}")
        return _civil_microseconds(value)
    if isinstance(value, date):
        if not absolute:
            raise ValueError(f"Invalid relative time: {value!r}")
        return _civil_microseconds(datetime.combine(value, datetime.min.time()))
    if not isinstance(value, str):
        raise ValueError(f"Invalid time value: {value!r}")
    if absolute:
        if len(value) == 17 and value.isdigit():
            parsed = datetime.strptime(value, "%Y%m%d%H%M%S%f")
        elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            parsed = datetime.combine(date.fromisoformat(value), datetime.min.time())
        else:
            if not re.fullmatch(
                r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}\.\d{3,6}(?:Z|[+-]\d{2}:\d{2})?",
                value,
            ):
                raise ValueError(
                    f"Absolute timestamp needs 3 to 6 fractional digits: {value!r}"
                )
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError as error:
                raise ValueError(f"Invalid absolute timestamp: {value!r}") from error
        return _civil_microseconds(parsed)
    if len(value) != 9 or not value.isdigit():
        raise ValueError(f"Relative time must be HHmmssSSS: {value!r}")
    hours, minutes, seconds, millis = (
        int(value[:2]),
        int(value[2:4]),
        int(value[4:6]),
        int(value[6:]),
    )
    if hours > 23 or minutes > 59 or seconds > 59:
        raise ValueError(f"Invalid relative time: {value!r}")
    return ((hours * 60 + minutes) * 60 + seconds) * 1_000_000 + millis * 1000


def is_timed_video(path: Path) -> bool:
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        return False
    match = _VIDEO_NAME.fullmatch(path.stem)
    return match is not None and match[2] is not None


def media_files(path: str, project_root: str) -> list[Path]:
    directory = Path(normalize_path(path, project_root))
    if not directory.is_dir():
        raise ValueError(f"Image source is not a directory: {directory}")
    return sorted(
        file
        for file in directory.iterdir()
        if file.is_file()
        and not file.name.startswith(".")
        and file.suffix.lower() in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
    )


def _index(
    path: str, project_root: str, *, kind: str, preconditioning: bool = False
) -> tuple[
    dict[int, dict[int, Path]],
    dict[int, dict[int, tuple[str | None, int | None]]],
    str,
]:
    extensions = IMAGE_EXTENSIONS if kind == "images" else VIDEO_EXTENSIONS
    result: dict[int, dict[int, Path]] = {}
    timing: dict[int, dict[int, tuple[str | None, int | None]]] = {}
    for file in media_files(path, project_root):
        if file.suffix.lower() not in extensions:
            raise ValueError(f"Unsupported file in image source: {file}")
        if preconditioning:
            match = re.fullmatch(r"-?\d+", file.stem)
            if match is None:
                raise ValueError(f"Invalid preconditioning image filename: {file}")
            sequence_id, frame_index, stamp, interval = int(file.stem), 0, None, None
        elif kind == "videos":
            match = _VIDEO_NAME.fullmatch(file.stem)
            if match is None:
                raise ValueError(f"Invalid video filename: {file}")
            sequence_id, frame_index = int(match[1]), 0
            stamp, interval = match[2], None
        else:
            match = _IMAGE_NAME.fullmatch(file.stem)
            if match is None:
                raise ValueError(f"Invalid image filename: {file}")
            sequence_id, frame_index = int(match[1]), int(match[2])
            stamp, interval = match[3], int(match[4]) if match[4] else None
            if interval is not None and (frame_index != 0 or interval <= 0):
                raise ValueError(f"Frame interval belongs only on frame 0: {file}")
        frames = result.setdefault(sequence_id, {})
        if frame_index in frames:
            raise ValueError(
                f"Duplicate image coordinate in {file} and {frames[frame_index]}"
            )
        frames[frame_index] = file
        timing.setdefault(sequence_id, {})[frame_index] = (stamp, interval)
    modes = set()
    representations = set()
    for sequence_id, frames in timing.items():
        if preconditioning:
            modes.add("none")
            continue
        entries = [frames[i] for i in sorted(frames)]
        if kind == "videos":
            mode = "all" if entries[0][0] is not None else "none"
        elif entries[0][1] is not None and all(
            stamp is None and interval is None for stamp, interval in entries[1:]
        ):
            mode = "first"
        elif all(stamp is not None and interval is None for stamp, interval in entries):
            mode = "all"
        elif all(stamp is None and interval is None for stamp, interval in entries):
            mode = "none"
        else:
            raise ValueError(
                f"Mixed timestamp filename patterns for sequence {sequence_id}"
            )
        modes.add(mode)
        representations.update(len(stamp) for stamp, _ in entries if stamp is not None)
    if len(modes) > 1 or len(representations) > 1:
        raise ValueError(
            "Timestamp filename patterns must be uniform across sequence IDs"
        )
    mode = next(iter(modes), "none")
    representation = next(iter(representations), None)
    time_kind = "relative" if representation == 9 else "absolute"
    return result, timing, "none" if mode == "none" else f"{mode}:{time_kind}"


def _scan_video(path: Path) -> dict[str, Any]:
    try:
        import av
    except ImportError as error:
        raise ImportError(
            "Video sources require the sequifier[images] extra"
        ) from error
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            base = stream.time_base
            stamps = []
            anchors = []
            seek_points = []
            times: list[int] | None = []
            origin = None
            for number, frame in enumerate(container.decode(video=0)):
                stamps.append(frame.pts)
                if frame.key_frame:
                    anchors.append(number)
                    seek_points.append(
                        int(frame.pts * frame.time_base / base)
                        if frame.pts is not None
                        and frame.time_base is not None
                        and base is not None
                        else None
                    )
                if frame.pts is None or frame.time_base is None:
                    times = None
                elif times is not None:
                    # The first eligible item is at or after the exact PTS.
                    # Subtract the origin in rational time before rounding up.
                    frame_time = frame.pts * frame.time_base
                    if origin is None:
                        origin = frame_time
                    times.append(ceil((frame_time - origin) * 1_000_000))
            if times is None:
                rate = stream.average_rate
                if rate is not None and rate > 0:
                    period = 1_000_000 / Fraction(rate)
                    times = [ceil(index * period) for index in range(len(stamps))]
            return {
                "version": ContractVersions.VIDEO_FRAME_INDEX,
                "media": path.name,
                "time_base": [base.numerator, base.denominator] if base else None,
                "frame_count": len(stamps),
                "pts": stamps,
                "keyframes": anchors,
                "seek_pts": seek_points,
                "frame_times_us": times,
            }
    except Exception as error:
        raise ValueError(f"Cannot decode video {path}: {error}") from error


def _validated_video_times(path: Path, offsets: list[int] | None) -> list[int]:
    if offsets is None:
        raise ValueError(f"Video {path} needs presentation timestamps or a frame rate")
    if any(b <= a for a, b in zip(offsets, offsets[1:])):
        raise ValueError(f"Video {path} frame timestamps must increase")
    gaps = [b - a for a, b in zip(offsets, offsets[1:])]
    if gaps and max(gaps) - min(gaps) > _FRAME_SPACING_TOLERANCE_US:
        raise ValueError(f"Video {path} frames must be evenly spaced in time")
    return offsets


def _source_frame_times(
    source: ImageSourceConfig,
    files: dict[int, Path],
    stamps: dict[int, tuple[str | None, int | None]],
    filename_mode: str,
    video_offsets: list[int] | None = None,
) -> list[int]:
    mode, representation = filename_mode.split(":")
    absolute = representation == "absolute"
    if source.type == "videos":
        start = _time_us(stamps[0][0], absolute=absolute)
        offsets = _validated_video_times(files[0], video_offsets)
        times = [start + offset for offset in offsets]
    elif mode == "first":
        start = _time_us(stamps[0][0], absolute=absolute)
        interval = stamps[0][1]
        assert interval is not None
        times = [start + frame * interval * 1000 for frame in sorted(files)]
    else:
        times = [
            _time_us(stamps[frame][0], absolute=absolute) for frame in sorted(files)
        ]
        gaps = [b - a for a, b in zip(times, times[1:])]
        if gaps and max(gaps) - min(gaps) > _FRAME_SPACING_TOLERANCE_US:
            raise ValueError("Timestamped image frames must be evenly spaced")
    if not absolute and times and times[0] != 0:
        raise ValueError("Relative media time must start at 000000000")
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Image frame times must increase")
    return times


class ImageStore:
    """Worker-local media lookup with a bounded decoded-frame cache."""

    MAX_CACHED_FRAMES = 128

    def __init__(
        self,
        sources: dict[str, ImageSourceConfig],
        preconditioning: PreconditioningImageConfig | None,
        project_root: str,
        *,
        item_times: pl.DataFrame | None = None,
        video_records: dict | None = None,
    ) -> None:
        self.sources = sources
        if preconditioning and preconditioning.paths is None:
            raise ValueError("Preconditioning images need bound view paths")
        self.preconditioning = preconditioning
        self.indices = {}
        self.frame_times: dict[str, dict[int, list[int]]] = {}
        self.video_index_paths: dict[Path, tuple[Path, int]] = {}
        self.video_bundles: dict[Path, dict] = {}
        self.video_starts: dict[Path, int] = {}
        self.video_records: dict[Path, dict[str, Any]] = video_records or {}
        self.item_times: dict[int, list[int]] | None = None
        for name, source in sources.items():
            if source.path is None:
                raise ValueError(f"Image view {name!r} needs image_paths")
            index, timing, mode = _index(source.path, project_root, kind=source.type)
            self.indices[name] = index
            if source.type == "videos":
                if not set(source.video_index_paths).issubset(index):
                    raise ValueError(
                        f"Image view {name!r} has incomplete video indexes"
                    )
                for sequence_id, files in index.items():
                    path = files[0]
                    if sequence_id in source.video_index_paths:
                        self.video_index_paths[path] = (
                            Path(
                                normalize_path(
                                    source.video_index_paths[sequence_id], project_root
                                )
                            ),
                            sequence_id,
                        )
                    if source.timing_mode is not None:
                        self.video_starts[path] = _time_us(
                            timing[sequence_id][0][0],
                            absolute=source.timing_mode == "absolute",
                        )
            if source.timing_mode is not None:
                if mode.rsplit(":", 1)[-1] != source.timing_mode:
                    raise ValueError(
                        f"Image view {name!r} timing changed after preprocessing"
                    )
                self.frame_times[name] = (
                    {}
                    if source.type == "videos"
                    else {
                        sequence_id: _source_frame_times(
                            source, files, timing[sequence_id], mode
                        )
                        for sequence_id, files in index.items()
                    }
                )
                if self.item_times is None:
                    data = item_times
                    if data is None:
                        if source.time_index_path is None:
                            raise ValueError(f"Image view {name!r} has no time index")
                        data = pl.read_parquet(
                            normalize_path(source.time_index_path, project_root)
                        )
                    validate_sequence_ids(data)
                    if "timeUs" not in data.columns and "timeMs" in data.columns:
                        data = data.with_columns(timeUs=pl.col("timeMs") * 1000)
                    self.item_times = {}
                    for sequence_id, frame in data.partition_by(
                        "sequenceId", as_dict=True
                    ).items():
                        key = (
                            sequence_id[0]
                            if isinstance(sequence_id, tuple)
                            else sequence_id
                        )
                        ordered = frame.sort("itemPosition")
                        if ordered["itemPosition"].to_list() != list(
                            range(ordered.height)
                        ):
                            raise ValueError(
                                f"Invalid item-time index for sequence {key}"
                            )
                        self.item_times[int(key)] = ordered["timeUs"].to_list()
        self.prefix_indices = (
            {
                name: _index(path, project_root, kind="images", preconditioning=True)[0]
                for name, path in sorted(preconditioning.views.items())
            }
            if preconditioning is not None
            else None
        )
        self.cache: OrderedDict[tuple[str, int, int, int], torch.Tensor] = OrderedDict()
        self.video_indices: dict[Path, _VideoIndex | None] = {}
        self.video_spools: dict[tuple[str, int, int], tuple[BinaryIO, int]] = {}

    def _transform(self, image: Any, source: Any) -> torch.Tensor:
        from PIL import Image

        image = image.convert("RGB")
        width, height = image.size
        scale = source.resize_size / min(width, height)
        image = image.resize(
            (round(width * scale), round(height * scale)), Image.Resampling.BILINEAR
        )
        crop = source.crop_size
        left = (image.width - crop) // 2
        top = (image.height - crop) // 2
        image = image.crop((left, top, left + crop, top + crop))
        import numpy as np

        tensor = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1)
        return tensor

    def _cache_frame(self, path: Path, frame: int, source: Any, image: Any) -> None:
        key = (str(path), frame, source.resize_size, source.crop_size)
        self._remember_frame(key, self._transform(image, source))

    def _remember_frame(
        self, key: tuple[str, int, int, int], tensor: torch.Tensor
    ) -> None:
        self.cache[key] = tensor
        self.cache.move_to_end(key)
        if len(self.cache) > self.MAX_CACHED_FRAMES:
            self.cache.popitem(last=False)

    def _video_index(self, path: Path) -> _VideoIndex | None:
        if path not in self.video_indices:
            record = self._video_record(path)
            pts = tuple(record["pts"])
            keyframes = tuple(record["keyframes"])
            seek_points = tuple(record["seek_pts"])
            self.video_indices[path] = (
                _VideoIndex(
                    pts,
                    keyframes,
                    tuple(seek_points),
                    {stamp: i for i, stamp in enumerate(pts)},
                )
                if pts
                and all(stamp is not None for stamp in pts)
                and all(a < b for a, b in zip(pts, pts[1:]))
                and keyframes
                and keyframes[0] == 0
                and all(stamp is not None for stamp in seek_points)
                and len(keyframes) == len(seek_points)
                and len(set(pts)) == len(pts)
                else None
            )
        return self.video_indices[path]

    def _video_record(self, path: Path) -> dict[str, Any]:
        if path not in self.video_records:
            if path not in self.video_index_paths or comparison.get().strict:
                self.video_records[path] = _scan_video(path)
            else:
                index_path, sequence = self.video_index_paths[path]
                try:
                    if index_path not in self.video_bundles:
                        self.video_bundles[index_path] = json.loads(
                            index_path.read_text()
                        )
                    record = self.video_bundles[index_path][str(sequence)]
                    require_contract_version(
                        "video frame index",
                        record.get("version") if isinstance(record, dict) else None,
                        ContractVersions.VIDEO_FRAME_INDEX,
                    )
                    import av

                    with av.open(str(path)) as container:
                        base = container.streams.video[0].time_base
                        time_base = [base.numerator, base.denominator] if base else None
                    if (
                        not isinstance(record, dict)
                        or record.get("media") != path.name
                        or record.get("time_base") != time_base
                        or not isinstance(record.get("pts"), list)
                        or record.get("frame_count") != len(record["pts"])
                        or not isinstance(record.get("keyframes"), list)
                        or not isinstance(record.get("seek_pts"), list)
                        or any(
                            stamp is not None
                            and (not isinstance(stamp, int) or isinstance(stamp, bool))
                            for stamp in record["pts"]
                        )
                        or any(
                            stamp is not None
                            and (not isinstance(stamp, int) or isinstance(stamp, bool))
                            for stamp in record["seek_pts"]
                        )
                        or len(record["keyframes"]) != len(record["seek_pts"])
                        or (
                            record.get("frame_times_us") is not None
                            and (
                                not isinstance(record["frame_times_us"], list)
                                or len(record["frame_times_us"]) != len(record["pts"])
                                or any(
                                    not isinstance(stamp, int)
                                    or isinstance(stamp, bool)
                                    for stamp in record["frame_times_us"]
                                )
                            )
                        )
                        or any(
                            not isinstance(value, int) or isinstance(value, bool)
                            for value in record["keyframes"]
                        )
                        or any(
                            frame < 0 or frame >= len(record["pts"])
                            for frame in record["keyframes"]
                        )
                        or any(
                            a >= b
                            for a, b in zip(
                                record["keyframes"], record["keyframes"][1:]
                            )
                        )
                    ):
                        raise ValueError("invalid media binding or frame data")
                except (OSError, ValueError, TypeError, KeyError) as error:
                    raise ValueError(
                        f"Video index for {path} is missing, stale, or invalid: {error}"
                    ) from error
                self.video_records[path] = record
        return self.video_records[path]

    def _video_frame_times(self, name: str, sequence_id: int) -> list[int]:
        times = self.frame_times[name]
        if sequence_id not in times:
            path = self.indices[name][sequence_id][0]
            record = self._video_record(path)
            if "frame_times_us" not in record:
                raise ValueError(
                    f"Video index for {path} lacks microsecond timing. Re-run preprocessing."
                )
            offsets = _validated_video_times(path, record["frame_times_us"])
            times[sequence_id] = [
                self.video_starts[path] + offset for offset in offsets
            ]
        return times[sequence_id]

    def _spooled_video_frame(self, path: Path, frame: int, source: Any) -> torch.Tensor:
        import av
        import numpy as np

        key = (str(path), source.resize_size, source.crop_size)
        if key not in self.video_spools:
            spool = tempfile.TemporaryFile()
            try:
                with av.open(str(path)) as container:
                    count = 0
                    for decoded in container.decode(video=0):
                        image = self._transform(decoded.to_image(), source)
                        spool.write(image.contiguous().numpy().tobytes())
                        count += 1
                self.video_spools[key] = (spool, count)
            except Exception:
                spool.close()
                raise
        spool, count = self.video_spools[key]
        if frame >= count:
            raise ValueError(f"Missing decoded frame {frame} in {path}")
        width = 3 * source.crop_size * source.crop_size
        spool.seek(frame * width)
        data = spool.read(width)
        if len(data) != width:
            raise ValueError(f"Incomplete decoded frame {frame} in {path}")
        array = np.frombuffer(data, dtype=np.uint8).copy()
        return torch.from_numpy(array.reshape(3, source.crop_size, source.crop_size))

    def _prime_video(
        self, path: Path, frames: set[int], source: Any
    ) -> dict[int, torch.Tensor]:
        import av

        found = {
            frame: self.cache[(str(path), frame, source.resize_size, source.crop_size)]
            for frame in frames
            if (str(path), frame, source.resize_size, source.crop_size) in self.cache
        }
        for frame in found:
            self.cache.move_to_end(
                (str(path), frame, source.resize_size, source.crop_size)
            )
        missing = {frame for frame in frames if frame not in found}
        if not missing:
            return found
        index = self._video_index(path)
        if index is not None and max(missing) >= len(index.pts):
            raise InputError(
                f"Missing decoded frames {brief(sorted(missing))} in {path}"
            )
        if index is not None:
            groups: dict[int, set[int]] = {}
            for frame in missing:
                anchor = index.keyframes[bisect_right(index.keyframes, frame) - 1]
                groups.setdefault(anchor, set()).add(frame)
            try:
                with av.open(str(path)) as container:
                    stream = container.streams.video[0]
                    for anchor, requested in sorted(groups.items()):
                        pending = requested & missing
                        last = max(requested)
                        anchor_position = bisect_right(index.keyframes, anchor) - 1
                        container.seek(
                            index.seek_pts[anchor_position],
                            stream=stream,
                            backward=True,
                        )
                        for decoded in container.decode(video=0):
                            number = (
                                index.by_pts.get(decoded.pts)
                                if decoded.pts is not None
                                else None
                            )
                            if number in pending:
                                self._cache_frame(
                                    path, number, source, decoded.to_image()
                                )
                                found[number] = self.cache[
                                    (
                                        str(path),
                                        number,
                                        source.resize_size,
                                        source.crop_size,
                                    )
                                ]
                                missing.remove(number)
                                pending.remove(number)
                            if not pending or (number is not None and number >= last):
                                break
            except Exception:
                # A stream without reliable seeking still gets indexed reads.
                self.video_indices[path] = None
        if missing:
            self.video_indices[path] = None
            for frame in missing:
                key = (str(path), frame, source.resize_size, source.crop_size)
                tensor = self._spooled_video_frame(path, frame, source)
                self._remember_frame(key, tensor)
                found[frame] = tensor
            missing.clear()
        return found

    def _decode(self, path: Path, frame: int, source: Any) -> torch.Tensor:
        from PIL import Image, ImageOps

        key = (str(path), frame, source.resize_size, source.crop_size)
        if key not in self.cache:
            if path.suffix.lower() in VIDEO_EXTENSIONS:
                return self._prime_video(path, {frame}, source)[frame]
            else:
                with Image.open(path) as opened:
                    self._cache_frame(
                        path, frame, source, ImageOps.exif_transpose(opened)
                    )
        self.cache.move_to_end(key)
        return self.cache[key]

    def gather(
        self,
        sequence_ids: torch.Tensor,
        positions: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        inputs, masks = self._gather_frames(sequence_ids, positions, valid)
        if self.preconditioning is not None:
            inputs["__preconditioning_image"] = self.gather_prefix(sequence_ids)
        return inputs, masks

    def gather_prefix(self, sequence_ids):
        assert self.prefix_indices is not None and self.preconditioning is not None
        crop = self.preconditioning.crop_size
        prefix = torch.empty(
            len(sequence_ids),
            len(self.prefix_indices),
            3,
            crop,
            crop,
            dtype=torch.uint8,
        )
        for row, sequence in enumerate(sequence_ids):
            for view, index in enumerate(self.prefix_indices.values()):
                prefix[row, view] = self._decode(
                    index[int(sequence)][0], 0, self.preconditioning
                )
        return prefix

    def sequence_frames(self, sequence, positions):
        """Gather temporal columns for a single sequence at original item positions."""
        positions = torch.tensor([list(positions)], dtype=torch.long)
        inputs, masks = self._gather_frames(
            torch.tensor([sequence]),
            positions,
            torch.ones_like(positions, dtype=torch.bool),
        )
        return {key: value[0] for key, value in (inputs | masks).items()}

    def attach_to_rows(self, sequence, rows, static=None):
        """Attach aligned media to the observation and static tables of one episode."""
        frames = self.sequence_frames(sequence, rows["itemPosition"])
        rows = rows.with_columns(pl.Series(k, v.numpy()) for k, v in frames.items())
        if self.preconditioning:
            prefix = pl.Series(
                "__preconditioning_image", self.gather_prefix([sequence]).numpy()
            )
            if static is None:
                rows = rows.with_columns(pl.lit(prefix).first().alias(prefix.name))
            else:
                static = static.with_columns(prefix)
        return rows, static

    def complete_context(self, context, sequence, first_position):
        """Restore reference-backed history preceding the first stored observation."""
        required = image_columns(self.sources)
        start = first_position - len(context)
        missing = [
            i
            for i, step in enumerate(context)
            if start + i >= 0 and required - step.observation.keys()
        ]
        if not missing:
            return context
        frames = self.sequence_frames(sequence, [start + i for i in missing])
        result = list(context)
        for offset, i in enumerate(missing):
            values = {name: tensor[offset].tolist() for name, tensor in frames.items()}
            result[i] = context[i].model_copy(
                update={"observation": values | context[i].observation}
            )
        return tuple(result)

    def _gather_frames(self, sequence_ids, positions, valid):
        inputs: dict[str, torch.Tensor] = {}
        masks: dict[str, torch.Tensor] = {}
        batch, time = positions.shape
        for name, source in self.sources.items():
            capacity = source.frame_capacity
            images = torch.zeros(
                batch,
                time,
                capacity,
                3,
                source.crop_size,
                source.crop_size,
                dtype=torch.uint8,
            )
            mask = torch.zeros(batch, time, capacity, dtype=torch.bool)
            requests = []
            videos: dict[Path, set[int]] = {}
            for row in range(batch):
                sequence_id = int(sequence_ids[row])
                for step in range(time):
                    if not bool(valid[row, step]):
                        continue
                    item = int(positions[row, step])
                    if item < 0:
                        raise ValueError("Image item positions must start at zero")
                    if source.timing_mode is None:
                        selected = source.alignment.frame_indices(item)[-capacity:]
                    else:
                        assert self.item_times is not None
                        item_times = self.item_times[sequence_id]
                        if item >= len(item_times):
                            raise ValueError(
                                f"Missing item time for sequence {sequence_id}, item {item}"
                            )
                        frame_times = (
                            self._video_frame_times(name, sequence_id)
                            if source.type == "videos"
                            else self.frame_times[name][sequence_id]
                        )
                        stop = bisect_right(frame_times, item_times[item])
                        previous = (
                            bisect_right(frame_times, item_times[item - 1])
                            if item > 0
                            else 0
                        )
                        selected = range(max(previous, stop - capacity), stop)
                        if not selected and stop:
                            selected = range(stop - 1, stop)
                    for slot, frame in enumerate(selected):
                        path = self.indices[name][sequence_id][
                            frame if source.type == "images" else 0
                        ]
                        media_frame = frame if source.type == "videos" else 0
                        requests.append((row, step, slot, path, media_frame))
                        if source.type == "videos":
                            videos.setdefault(path, set()).add(media_frame)
            video_frames = {
                path: self._prime_video(path, frames, source)
                for path, frames in videos.items()
            }
            for row, step, slot, path, frame in requests:
                images[row, step, slot] = (
                    video_frames[path][frame]
                    if source.type == "videos"
                    else self._decode(path, frame, source)
                )
                mask[row, step, slot] = True
            inputs[f"__image:{name}"] = images
            masks[f"__image_mask:{name}"] = mask
        return inputs, masks
