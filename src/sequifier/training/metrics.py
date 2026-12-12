"""Append-only structured training and validation metric files."""

from __future__ import annotations

import csv
import json
import os
import sys
import uuid
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from torch import Tensor

from sequifier.io.atomic import atomic_path
from sequifier.logging_paths import dataset_artifact_prefix, model_log_directory
from sequifier.typechecking import beartype

TOTAL_TARGET = "__total__"

COMMON_FIELDS = [
    "phase",
    "algorithm",
    "iteration",
    "run_id",
    "session_id",
    "timestamp_utc",
    "model",
    "dataset",
    "part",
    "rank",
    "epoch",
    "batch",
    "batches_total",
    "global_step",
]

FULL_COMMON_FIELDS = [
    field for field in COMMON_FIELDS if field not in {"model", "rank"}
]

TRAINING_FIELDS = FULL_COMMON_FIELDS + [
    "iterations_total",
    "metric",
    "is_primary",
    "window_batches",
    "target",
    "value",
    "count",
    "learning_rate",
    "seconds_per_batch",
    "seconds_per_iteration",
]

CONDENSED_PROGRESS = [
    "run_id",
    "phase",
    "algorithm",
    "iteration",
    "global_step",
    "epoch",
    "batch",
]

TRAINING_CONDENSED_FIELDS = [
    *CONDENSED_PROGRESS,
    "iterations_total",
    "metric",
    "value",
    "learning_rate",
    "seconds_per_batch",
    "seconds_per_iteration",
]

VALIDATION_FIELDS = FULL_COMMON_FIELDS + [
    "iterations_total",
    "is_primary",
    "evaluation_id",
    "evaluation_kind",
    "metric",
    "target",
    "value",
    "count",
    "learning_rate",
    "elapsed_seconds",
]

VALIDATION_CONDENSED_FIELDS = [
    *CONDENSED_PROGRESS,
    "iterations_total",
    "metric",
    "value",
]

ROLLOUT_DIAGNOSTIC_FIELDS = [
    "run_id",
    "session_id",
    "phase",
    "algorithm",
    "iteration",
    "global_step",
    "event",
    "payload",
]

CLASS_SHARE_FIELDS = COMMON_FIELDS + [
    "evaluation_id",
    "evaluation_kind",
    "target",
    "class_id",
    "class_label",
    "count",
    "total_count",
    "share",
    "status",
]


def class_shares(ids, labels, counts):
    total = sum(counts)
    return [
        dict(
            class_id=key,
            class_label=labels[key],
            count=count,
            total_count=total,
            share=count / total,
        )
        for key, count in zip(ids, counts, strict=True)
        if count
    ]


@beartype
def _timestamp_utc() -> str:
    """Return an RFC 3339 UTC timestamp suitable for tabular interchange."""
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


@beartype
def _metric_value(value: Any) -> float:
    """Convert scalar tensor/NumPy/Python values without display rounding."""
    scalar: Any = (
        value.item() if isinstance(value, (Tensor, np.generic, np.ndarray)) else value
    )
    return float(scalar)


@beartype
def _format_number(number: float) -> str:
    """Format console metrics like the historical training reports."""
    if np.isnan(number):
        return "NaN"
    order_of_magnitude = 0 if number == 0 else int(np.floor(np.log10(abs(number))))
    adjusted = number * (10 ** (-order_of_magnitude))
    return f"{adjusted:5.2f}e{order_of_magnitude}"


def _log_training_progress(
    dataset, progress, metric, value, learning_rate, seconds, unit
):
    logger.bind(dataset=dataset).info(
        f"[INFO] {progress} | {metric}: {_format_number(value)} | "
        f"LR: {_format_number(learning_rate)} | S/{unit} {_format_number(seconds)}"
    )


def validate_metrics_csv_header(fields, path):
    expected = next(
        (
            columns
            for suffix, columns in METRIC_SCHEMAS.items()
            if str(path).endswith(suffix)
        ),
        None,
    )
    if expected is None or fields != expected:
        raise ValueError(f"Unrecognized metric columns in {path}")


def progress_after(commits, offset):
    return commits[-1].result["clocks"]["global_step"] if commits else offset


METRIC_SCHEMAS = {
    "-rollout-diagnostics.csv": ROLLOUT_DIAGNOSTIC_FIELDS,
    "-training.csv": TRAINING_CONDENSED_FIELDS,
    "-training-full.csv": TRAINING_FIELDS,
    "-validation.csv": VALIDATION_CONDENSED_FIELDS,
    "-validation-full.csv": VALIDATION_FIELDS,
    "-validation-class-shares.csv": CLASS_SHARE_FIELDS,
}


def model_metric_tables(project_root, model_name, study_name=None, *, recorded=()):
    directory = model_log_directory(project_root, model_name, study_name)
    names = {path.name for path in directory.glob("*.csv")} | set(recorded)
    for name in sorted(names):
        if Path(name).name != name:
            raise ValueError(f"Invalid metric table name: {name}")
        for suffix, fields in METRIC_SCHEMAS.items():
            if name.endswith(suffix):
                yield directory / name, fields
                break


def _metric_rows(stream, fields, *, offset=0):
    reader = csv.DictReader(stream)
    if reader.fieldnames != fields:
        raise ValueError("Unexpected metric table header in checkpoint recovery")
    if offset:
        stream.seek(offset)
    if fields != ROLLOUT_DIAGNOSTIC_FIELDS:
        yield from reader
        return
    # Simulator tokens and episode lists can exceed the parser's default limit.
    previous = csv.field_size_limit(sys.maxsize)
    try:
        yield from reader
    finally:
        csv.field_size_limit(previous)


def retain_metric_history(envelope, tables):
    """Freeze this run's committed rows before a later rewind can truncate them."""
    run_id = envelope["phase_boundary"]["run_id"]
    history = {}
    for path, fields in tables:
        buffer = StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        with path.open(encoding="utf-8", newline="") as source:
            writer.writerows(
                row for row in _metric_rows(source, fields) if row["run_id"] == run_id
            )
        history[path.name] = buffer.getvalue().encode()

    def freeze(checkpoint):
        recovery = dict(checkpoint["recovery"])

        def rows(positions):
            return {
                name: history[name] if offset else b""
                for name, offset in positions.items()
            }

        if checkpoint["recovery_type"] == "supervised":
            state = dict(recovery["run_state"])
            state["metric_positions"] = {
                dataset: rows(positions)
                for dataset, positions in state["metric_positions"].items()
            }
            recovery["run_state"] = state
        else:
            recovery["metric_positions"] = rows(recovery["metric_positions"])
            if native := recovery.get("native_checkpoint"):
                recovery["native_checkpoint"] = freeze(native)
        return {**checkpoint, "recovery": recovery}

    return freeze(envelope)


def _restore_retained_rows(path, fields, run_id, saved):
    with (
        atomic_path(path, durable=True) as temporary,
        temporary.open("w", encoding="utf-8", newline="") as target,
    ):
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        if path.is_file() and path.stat().st_size:
            with path.open(encoding="utf-8", newline="") as source:
                writer.writerows(
                    row
                    for row in _metric_rows(source, fields)
                    if row["run_id"] != run_id
                )
        if saved:
            writer.writerows(_metric_rows(StringIO(saved.decode(), newline=""), fields))


def restore_metric_positions(tables, run_id, positions):
    tables = list(tables)
    sizes = {path.name: path.stat().st_size for path, _ in tables if path.is_file()}
    for name, offset in positions.items():
        if isinstance(offset, bytes):
            continue
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ValueError(f"Invalid metric checkpoint position for {name}")
        if sizes.get(name, 0) < offset:
            raise ValueError(f"Metric table shorter than checkpoint position: {name}")
    for path, fields in tables:
        # A table first created after a mixed-run boundary has no committed rows.
        offset = positions.get(path.name, 0)
        if (
            not offset
            and path.is_file()
            and fields in (CLASS_SHARE_FIELDS, ROLLOUT_DIAGNOSTIC_FIELDS)
        ):
            # Restore the absence of an opt-in table while preserving other runs.
            with path.open(encoding="utf-8", newline="") as stream:
                shared = sizes[path.name] > 0 and any(
                    row["run_id"] != run_id for row in _metric_rows(stream, fields)
                )
            if not shared:
                path.unlink()
                continue
        if isinstance(offset, bytes):
            if offset or path.is_file():
                _restore_retained_rows(path, fields, run_id, offset)
            continue
        if sizes.get(path.name, 0) == offset:
            continue
        with atomic_path(path, durable=True) as temporary:
            with path.open("rb") as source, temporary.open("wb") as target:
                # Copy only the prefix committed with the checkpoint.
                left = offset
                while left:
                    chunk = source.read(min(left, 1024 * 1024))
                    if not chunk:
                        raise ValueError(
                            f"Metric table shortened during recovery: {path}"
                        )
                    target.write(chunk)
                    left -= len(chunk)
            with temporary.open("a", encoding="utf-8", newline="") as target:
                writer = csv.DictWriter(target, fieldnames=fields)
                if offset == 0:
                    writer.writeheader()
                with path.open(encoding="utf-8", newline="") as source:
                    rows = _metric_rows(source, fields, offset=offset)
                    writer.writerows(row for row in rows if row["run_id"] != run_id)


class _CsvAppender:
    """Validate and append complete row groups to one CSV file."""

    @beartype
    def __init__(self, path: Path, fields: list[str]) -> None:
        self.path = path
        self.fields = fields
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_header()

    @beartype
    def _ensure_header(self) -> None:
        if self.path.exists() and self.path.stat().st_size > 0:
            with self.path.open("r", encoding="utf-8", newline="") as file:
                reader = csv.DictReader(file)
                existing = reader.fieldnames
            if existing != self.fields:
                raise ValueError(
                    f"Structured metric schema mismatch in {self.path}: "
                    f"expected {self.fields!r}, found {existing!r}."
                )
            return

        with self.path.open("a", encoding="utf-8", newline="") as file:
            csv.DictWriter(file, fieldnames=self.fields).writeheader()
            file.flush()

    @beartype
    def append(self, rows: Iterable[Mapping[str, Any]], *, durable: bool) -> None:
        row_group = [dict(row) for row in rows]
        if not row_group:
            return
        with self.path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=self.fields, extrasaction="raise")
            writer.writerows(row_group)
            file.flush()
            if durable:
                os.fsync(file.fileno())


class StructuredMetricWriters:
    """Own condensed, full, and class-share rank-0 metric tables for one model."""

    @beartype
    def __init__(
        self,
        project_root: str,
        model_name: str,
        rank: int,
        *,
        class_share_columns: Iterable[str] = (),
        study_name: str | None = None,
        dataset_name: str | None = None,
        dataset_count: int = 1,
        validation_enabled: bool = True,
    ) -> None:
        prefix = dataset_artifact_prefix(
            project_root,
            model_name,
            dataset_name=dataset_name,
            dataset_count=dataset_count,
            study_name=study_name,
        )
        self.model_name = model_name
        self.phase = ""
        self.algorithm = "supervised"
        self.iteration = 0
        self.dataset_name = dataset_name
        self.rank = rank
        self.class_share_columns = frozenset(class_share_columns)
        self.validation_enabled = validation_enabled
        self._paths = {suffix: Path(f"{prefix}{suffix}") for suffix in METRIC_SCHEMAS}
        self._writers: dict[str, _CsvAppender] = {}
        self._writer("-training.csv")
        self._writer("-training-full.csv")
        if validation_enabled:
            self._writer("-validation.csv")
            self._writer("-validation-full.csv")

    def _writer(self, suffix: str) -> _CsvAppender:
        if suffix not in self._writers:
            self._writers[suffix] = _CsvAppender(
                self._paths[suffix], METRIC_SCHEMAS[suffix]
            )
        return self._writers[suffix]

    def checkpoint_positions(self):
        return {
            path.name: path.stat().st_size if path.is_file() else 0
            for path in self._paths.values()
        }

    def restore_positions(self, run_id, positions):
        """Remove this run's uncommitted suffix, preserving other runs' rows."""
        if positions.keys() != {path.name for path in self._paths.values()}:
            raise ValueError("Checkpoint metric positions differ from the run's tables")
        tables = [
            (path, METRIC_SCHEMAS[suffix]) for suffix, path in self._paths.items()
        ]
        restore_metric_positions(tables, run_id, positions)
        self._writers = {
            suffix: writer
            for suffix, writer in self._writers.items()
            if writer.path.is_file()
        }

    @beartype
    def _common(
        self,
        *,
        run_id: str,
        session_id: str,
        epoch: int | None,
        batch: int | None,
        batches_total: int | None,
        global_step: int,
        dataset: str | None = None,
        part: str | None = None,
    ) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "algorithm": self.algorithm,
            "iteration": self.iteration,
            "run_id": run_id,
            "session_id": session_id,
            "timestamp_utc": _timestamp_utc(),
            "model": self.model_name,
            "dataset": dataset or self.dataset_name or "",
            "part": part or "",
            "rank": self.rank,
            "epoch": epoch,
            "batch": batch,
            "batches_total": batches_total,
            "global_step": global_step,
        }

    @beartype
    def write_training(
        self,
        *,
        window_batches: int,
        total_loss: Any,
        target_losses: Mapping[str, Any],
        learning_rate: float,
        seconds_per_batch: float,
        **position,
    ) -> None:
        common = self._common(**position)
        total_value = _metric_value(total_loss)
        self._write_metrics(
            common,
            {"loss": total_value},
            {"loss": target_losses},
            "loss",
            learning_rate=learning_rate,
            seconds_per_batch=seconds_per_batch,
            window_batches=window_batches,
        )
        _log_training_progress(
            common["dataset"],
            f"Epoch {common['epoch']:3d} | Batch {common['batch']:5d}/{common['batches_total']:5d}",
            "Loss",
            total_value,
            float(learning_rate),
            float(seconds_per_batch),
            "Batch",
        )

    @beartype
    def write_validation(
        self,
        *,
        evaluation_kind: str,
        completed_epochs: int | None = None,
        total_loss: Any,
        target_losses: Mapping[str, Any],
        accuracies: Mapping[str, Any] | None = None,
        baseline_loss: Any,
        baseline_target_losses: Mapping[str, Any],
        class_distributions: Mapping[str, Iterable[Mapping[str, Any]]],
        learning_rate: float,
        elapsed_seconds: float,
        **position,
    ) -> str:
        evaluation_id = uuid.uuid4().hex
        common = self._common(**position)
        total_value, baseline_value = (
            _metric_value(total_loss),
            _metric_value(baseline_loss),
        )
        values = {"loss": total_value, "baseline_loss": baseline_value}
        if completed_epochs is not None:
            values = {"epochs_completed": completed_epochs, **values}
        self._write_metrics(
            common,
            values,
            {
                "loss": target_losses,
                "accuracy": accuracies or {},
                "baseline_loss": baseline_target_losses,
            },
            "loss",
            evaluation_id=evaluation_id,
            evaluation_kind=evaluation_kind,
            class_distributions=class_distributions,
            elapsed_seconds=elapsed_seconds,
            learning_rate=learning_rate,
        )
        logger.bind(dataset=common["dataset"] or None).info(
            f"[INFO] Validation | Epoch: {common['epoch']:3d} | Batch: {common['batch']} | "
            f"Loss: {_format_number(total_value)} | "
            f"Baseline Loss: {_format_number(baseline_value)}"
        )

        return evaluation_id

    def _write_class_shares(
        self, common, evaluation_id, evaluation_kind, class_distributions
    ):
        if not class_distributions:
            return
        if unexpected := class_distributions.keys() - self.class_share_columns:
            raise ValueError(f"Unconfigured class-share targets: {sorted(unexpected)}")
        rows = []
        for target, distribution in class_distributions.items():
            context = dict(
                common,
                evaluation_id=evaluation_id,
                evaluation_kind=evaluation_kind,
                target=target,
            )
            entries = [dict(context, **entry, status="ok") for entry in distribution]
            rows.extend(
                entries
                or [
                    dict(context, status="no_valid_predictions", count=0, total_count=0)
                ]
            )
        self._writer("-validation-class-shares.csv").append(rows, durable=True)

    def _write_metrics(
        self,
        common,
        totals,
        targets,
        primary,
        *,
        target_counts=None,
        class_distributions=None,
        source_detail=False,
        **metadata,
    ):
        """Project one set of measurements into its full and condensed tables."""
        validation = "evaluation_id" in metadata
        if validation and not self.validation_enabled:
            raise ValueError("Metric tables are disabled for this dataset")
        stage = "validation" if validation else "training"
        if validation:
            self._write_class_shares(
                common,
                metadata["evaluation_id"],
                metadata["evaluation_kind"],
                class_distributions,
            )
        context = {
            key: value for key, value in common.items() if key in FULL_COMMON_FIELDS
        }
        target_counts = target_counts or {}
        measurements = [(name, TOTAL_TARGET, value) for name, value in totals.items()]
        for name, fields in targets.items():
            measurements.extend(
                (name, target, value) for target, value in fields.items()
            )
        rows = [
            dict(
                context,
                **metadata,
                metric=name,
                target=target,
                value=None if value is None else _metric_value(value),
                count=target_counts.get(name, {}).get(target),
                is_primary=name == primary and target == TOTAL_TARGET,
            )
            for name, target, value in measurements
        ]
        self._writer(f"-{stage}-full.csv").append(rows, durable=validation)
        if not source_detail:
            fields = (
                VALIDATION_CONDENSED_FIELDS if validation else TRAINING_CONDENSED_FIELDS
            )
            self._writer(f"-{stage}.csv").append(
                [
                    {key: row[key] for key in fields if key in row}
                    for row in rows
                    if row["target"] == TOTAL_TARGET
                    and row["metric"] in (primary, "baseline_loss")
                ],
                durable=validation,
            )

    def write_rollout_diagnostic(self, *, payload, **position):
        row = dict(
            position,
            payload=json.dumps(payload, allow_nan=False, separators=(",", ":")),
        )
        self._writer("-rollout-diagnostics.csv").append([row], durable=True)

    def write_observation(
        self,
        *,
        validation,
        iteration,
        batches_total,
        values,
        primary,
        learning_rate,
        elapsed_seconds=0.0,
        initial=False,
        target_metrics=None,
        target_counts=None,
        class_distributions=None,
        source_detail=False,
        **position,
    ):
        """Use the supervised tables for named algorithm-specific scalar metrics."""
        self.iteration = iteration
        common = self._common(batch=None, batches_total=None, **position)
        metadata = dict(iterations_total=batches_total, learning_rate=learning_rate)
        if validation:
            kind = "initial" if initial else "iteration_end"
            if source_detail:
                kind = f"source_{kind}"
            evaluation_id = uuid.uuid4().hex
            metadata.update(
                evaluation_id=evaluation_id,
                evaluation_kind=kind,
                elapsed_seconds=elapsed_seconds,
            )
        else:
            metadata["seconds_per_iteration"] = elapsed_seconds
        self._write_metrics(
            common,
            values,
            target_metrics or {},
            primary,
            source_detail=source_detail,
            target_counts=target_counts,
            class_distributions=class_distributions,
            **metadata,
        )
        if source_detail:
            return
        progress = (
            f"Phase {self.phase} ({self.algorithm}) | "
            f"Iteration {iteration:5d}/{batches_total:5d}"
        )
        if validation:
            value = (
                _format_number(values[primary])
                if values.get(primary) is not None
                else "unavailable"
            )
            logger.bind(dataset=common["dataset"] or None).info(
                f"[INFO] Validation | {progress} | {primary}: {value} | "
                f"Elapsed {_format_number(elapsed_seconds)}s"
            )
        else:
            _log_training_progress(
                common["dataset"],
                progress,
                primary,
                values[primary],
                learning_rate,
                elapsed_seconds,
                "Iteration",
            )
