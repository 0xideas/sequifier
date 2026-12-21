"""Window coordinates shared by dense and indexed sequence storage."""

import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from itertools import accumulate, chain, pairwise

import numpy as np
import polars as pl


@dataclass(frozen=True)
class PredictionAlignment:
    """Preprocessing contract for split-end-aligned prediction groups."""

    splits: tuple[int, ...]
    prediction_length: int
    target_offset: int
    steps: int = 1

    @classmethod
    def from_settings(cls, settings):
        if not settings.prediction_aligned_splits:
            return None
        assert (
            settings.prediction_length is not None
            and settings.target_offset is not None
        )
        return cls(
            tuple(settings.prediction_aligned_splits),
            settings.prediction_length,
            settings.target_offset,
            settings.prediction_alignment_steps,
        )

    @classmethod
    def for_split(cls, settings, index):
        if index not in settings.prediction_aligned_splits:
            return None
        return cls.from_settings(settings)

    def required_width(self, context_length, offset):
        return context_length + offset + (self.steps - 1) * self.prediction_length

    def validate_width(self, width, view, source):
        required = self.required_width(view.context_length, view.target_offset)
        if width < required:
            raise ValueError(
                f"{source}: prediction alignment requires window width at least {required}"
            )

    def validate_decoder(self, view, prediction_length, source):
        if (view.target_offset, prediction_length) != (
            self.target_offset,
            self.prediction_length,
        ):
            raise ValueError(
                f"{source}: prediction alignment requires target_offset={self.target_offset} "
                f"and prediction_length={self.prediction_length}"
            )

    @property
    def spacing(self) -> int:
        return self.steps * self.prediction_length


def split_intervals(length: int, ratios: Sequence[float]) -> list[tuple[int, int]]:
    """Partition every item, including the final item when ratios round down."""
    # Floor the cumulative decimal shares without losing an item at exact cuts.
    shares = (Decimal(str(ratio)) for ratio in ratios[:-1])
    cuts = (min(length, int(fraction * length)) for fraction in accumulate(shares))
    return list(pairwise((0, *cuts, length)))


def cutoff_intervals(values, cutoffs):
    if np.any(values[1:] < values[:-1]):
        raise ValueError(
            "split_column values must be non-decreasing within each sequence"
        )
    cuts = [0, *np.searchsorted(values, cutoffs, side="left").tolist(), len(values)]
    return list(pairwise(cuts))


def _timestamp_to_microseconds(value: str | date | datetime) -> int:
    """Convert an ISO timestamp-like cutoff to Unix microseconds."""
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError(f"Invalid timestamp split value: {value!r}") from error
    elif isinstance(value, datetime):
        parsed = value
    else:
        parsed = datetime.combine(value, datetime.min.time())
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    else:
        parsed = parsed.astimezone(timezone.utc)
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    delta = parsed - epoch
    return delta.days * 86_400_000_000 + delta.seconds * 1_000_000 + delta.microseconds


SPLIT_VALUE_COLUMN = "__sequifier_split_value"


@dataclass(frozen=True)
class CutoffSplit:
    column: str
    thresholds: tuple[int, ...]
    temporal: bool

    @classmethod
    def from_settings(cls, settings):
        values = settings.split_values
        if values is None:
            return None
        if all(
            isinstance(value, int) and not isinstance(value, bool) for value in values
        ):
            thresholds = tuple(values)
            temporal = False
        elif all(isinstance(value, (str, date)) for value in values):
            thresholds = tuple(_timestamp_to_microseconds(value) for value in values)
            temporal = True
        else:
            raise ValueError("split_values must contain either integers or timestamps")
        if any(low >= high for low, high in pairwise(thresholds)):
            raise ValueError("split_values must be strictly increasing")
        return cls(settings.split_column, thresholds, temporal)

    def normalize(self, data, source):
        if self.column not in data.columns:
            raise ValueError(f"split_column {self.column!r} not found in {source}")
        dtype = data.schema[self.column]
        value = pl.col(self.column)
        if self.temporal and dtype == pl.String:
            data = data.with_columns(
                value.str.to_datetime(time_unit="us", time_zone="UTC", strict=True)
            )
            dtype = data.schema[self.column]
        if self.temporal and isinstance(dtype, (pl.Date, pl.Datetime)):
            value = value.dt.epoch("us")
        elif not self.temporal and dtype.is_integer():
            value = value.cast(pl.Int64)
        else:
            raise ValueError(
                f"Split column {self.column!r} in {source} has incompatible dtype {dtype}"
            )
        return data.with_columns(value.alias(SPLIT_VALUE_COLUMN))

    def counts(self, data):
        groups = np.searchsorted(
            self.thresholds, data[SPLIT_VALUE_COLUMN].to_numpy(), side="right"
        )
        return np.bincount(groups, minlength=len(self.thresholds) + 1).tolist()


@dataclass(frozen=True)
class SplitWindowPlan:
    widths: tuple[int, ...]
    stride: int
    ratios: tuple[float, ...]
    alignment: PredictionAlignment | None
    cutoff: CutoffSplit | None
    arrivals: bool = False

    @classmethod
    def from_settings(cls, settings, *, arrivals=False):
        return cls(
            tuple(settings.window_lengths),
            settings.resolved_window_stride,
            tuple(settings.split_ratios or ()),
            PredictionAlignment.from_settings(settings),
            CutoffSplit.from_settings(settings),
            arrivals,
        )

    def validate_training_share(self, row_counts: Sequence[float]):
        """Estimate window shares using each split's configured spacing."""
        weights = [
            count
            / (
                self.alignment.spacing
                if self.alignment and i in self.alignment.splits
                else self.stride
            )
            for i, count in enumerate(row_counts)
        ]
        total = sum(weights)
        if not total or weights[0] / total >= 0.5:
            return
        details = ", ".join(
            f"split{i}: {weight / total:.1%}" for i, weight in enumerate(weights)
        )
        message = (
            "Split 0 is estimated to have less than 50% of the windows written to disk: "
            f"{details}. Set ALLOW_LARGE_SPLITS=1 to allow this."
        )
        if os.environ.get("ALLOW_LARGE_SPLITS") == "1":
            warnings.warn(message, UserWarning, stacklevel=2)
        else:
            raise ValueError(message)

    def assign_sequences(self, lengths, groups, seed):
        from sequifier.io.partitioning import sequence_assignments

        assignments = sequence_assignments(lengths, groups, list(self.ratios), seed)
        counts = [0] * len(self.ratios)
        for sid, length in lengths.items():
            counts[assignments[sid]] += length
        self.validate_training_share(counts)
        return assignments

    def intervals(self, count, assigned=None, bounds=None):
        if assigned is not None:
            return [(assigned, (0, count))]
        return list(
            enumerate(
                bounds if bounds is not None else split_intervals(count, self.ratios)
            )
        )

    def training_length(self, count, assigned=None, bounds=None):
        split, (_, stop) = self.intervals(count, assigned, bounds)[0]
        return stop if split == 0 else 0

    def ranges(self, first, count, *, assigned=None, bounds=None, target_start=None):
        for split, (low, high) in self.intervals(count, assigned, bounds):
            if target_start is not None:
                low = max(low, target_start - first)
            if low < high:
                yield (
                    split,
                    WindowRange(
                        first,
                        first + low,
                        first + high,
                        self.widths[split],
                        self.stride,
                        self.alignment
                        if self.alignment and split in self.alignment.splits
                        else None,
                        self.arrivals,
                    ),
                )


def indexed_ranges(ranges, sequence, curriculum):
    """Validate the configured windows and retain just their split bounds."""
    result = {}
    for split, interval in ranges:
        # The earliest padded start must fit in Int64 even without curriculum.
        placement = interval.placement(end=None if curriculum else 1)
        if curriculum:
            placement.curriculum(curriculum, interval.first, sequence)
        result[split] = (interval.low, interval.high)
    return result


@dataclass(frozen=True)
class WindowRange:
    """A split's target interval and the rules for placing windows over it."""

    first: int
    low: int
    high: int
    width: int
    stride: int
    alignment: PredictionAlignment | None = None
    arrivals: bool = False

    @property
    def context_start(self):
        if self.arrivals and self.alignment is None:
            return max(self.first, self.low - self.width + 1)
        return self.low

    @property
    def count(self):
        span = self.high - self.context_start
        if span <= 0:
            return 0
        if self.alignment is not None:
            spacing = self.alignment.spacing
            return (span + spacing - 1) // spacing
        return 1 + (max(0, span - self.width) + self.stride - 1) // self.stride

    def covered_intervals(self):
        """Contiguous physical rows represented by the preprocessing windows."""
        if self.alignment is not None or self.stride <= self.width:
            start, pad = next(iter(self.placement(end=1)))
            yield start + pad, self.high
            return
        for _, start, stop in self.placement().coverage():
            yield start, stop

    def placement(self, begin=0, end=None):
        """Place all or a slice of the windows in this target interval."""
        first, high, width = self.first, self.high, self.width
        if high > np.iinfo(np.int64).max:
            raise ValueError("splitEndItemPosition falls outside signed Int64.")
        count = self.count
        end = count if end is None else end
        if not 0 <= begin <= end <= count:
            raise ValueError(f"Window slice [{begin}, {end}) is outside [0, {count})")
        indices = np.arange(begin, end, dtype=np.int64)
        if self.alignment is None:
            first = self.context_start
            distance = high - first - width
            if count <= 1:
                offsets = np.full(len(indices), distance, dtype=np.int64)
            else:
                # Match linspace's evenly spaced starts and exact final endpoint.
                offsets = np.floor(indices * (distance / (count - 1))).astype(np.int64)
                if len(indices) and end == count:
                    offsets[-1] = distance
        else:
            offsets = (
                high - first - width - (count - 1 - indices) * self.alignment.spacing
            )
        if len(offsets) and first + int(offsets[0]) < np.iinfo(np.int64).min:
            raise ValueError(
                "startItemPosition falls outside signed Int64 after applying left padding."
            )
        return WindowPlacement(
            width, first, self.low, high, first + offsets, np.maximum(0, -offsets)
        )


@dataclass(frozen=True)
class WindowPlacement:
    width: int
    context_start: int
    low: int
    high: int
    starts: np.ndarray
    padding: np.ndarray

    def __iter__(self):
        return zip(map(int, self.starts), map(int, self.padding))

    def gather(self, values, first):
        """Gather dense feature windows from one contiguous sequence."""
        values = values[self.context_start - first : self.high - first]
        pad = int(self.padding[0])
        if pad:
            values = np.pad(values, (pad, 0), mode="constant")
        windows = np.lib.stride_tricks.sliding_window_view(values, self.width)
        return np.ascontiguousarray(windows[self.starts - self.context_start + pad])

    def coverage(self):
        """Yield window slices and the contiguous item interval each slice covers."""
        starts = self.starts + self.padding
        stops = self.starts + self.width
        gaps = np.flatnonzero(starts[1:] > stops[:-1]) + 1
        begin = 0
        for end in chain(gaps, [len(starts)]):
            yield slice(begin, end), int(starts[begin]), int(stops[end - 1])
            begin = end

    def curriculum(self, columns, first, sequence, windows=slice(None), first_id=0):
        starts = self.starts[windows] + self.padding[windows]
        stops = self.starts[windows] + self.width
        low, high = int(starts[0]), int(stops[-1])
        starts -= low
        stops -= low
        samples = []
        for values in columns.values():
            values = values[low - first : high - first]
            changes = np.concatenate(
                ([0], np.cumsum(values[1:] != values[:-1], dtype=np.int64))
            )
            invalid = np.flatnonzero(changes[stops - 1] != changes[starts])
            if len(invalid):
                raise ValueError(
                    "Curriculum columns must be identical within each generated "
                    f"subsequence; sequenceId={sequence}, subsequenceId={first_id + int(invalid[0])}"
                )
            samples.append(values[starts].astype(np.int64))
        return np.column_stack(samples)
