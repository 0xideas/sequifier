"""Append-only structured training and validation metric files."""

from __future__ import annotations

import csv
import os
import uuid
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from torch import Tensor

from sequifier.contract_versions import ContractVersions, require_contract_version
from sequifier.io.atomic import atomic_path
from sequifier.logging_paths import dataset_artifact_prefix, model_log_directory
from sequifier.typechecking import beartype

TOTAL_TARGET = "__total__"

COMMON_FIELDS = [
    "schema_version",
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
    "schema_version",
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
    "learning_rate",
    "elapsed_seconds",
]

VALIDATION_CONDENSED_FIELDS = [
    "schema_version",
    *CONDENSED_PROGRESS,
    "iterations_total",
    "metric",
    "value",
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
    if fields is None or "schema_version" not in fields:
        raise ValueError(
            f"Unsupported metrics schema in {path}: missing schema_version"
        )


def _metric_version(fields):
    if "seconds_per_iteration" in fields or "iterations_total" in fields:
        return ContractVersions.ITERATION_METRICS_SCHEMA
    if list(fields) in (
        _batch_schema(TRAINING_CONDENSED_FIELDS),
        _batch_schema(VALIDATION_CONDENSED_FIELDS),
    ):
        return ContractVersions.CONDENSED_METRICS_SCHEMA
    return ContractVersions.METRICS_SCHEMA


def validate_metrics_csv_row(row, path):
    value = row.get("schema_version")
    if value != str(_metric_version(row)):
        raise ValueError(f"Unsupported metrics schema in {path}")


def progress_after(commits, offset, project_root, model_name, run_id):
    """Continue the committed run timeline, including pre-global-clock checkpoints."""
    if not commits:
        return offset
    clocks = commits[-1].result["clocks"]
    if "global_step" in clocks:
        return clocks["global_step"]

    names = {commit.result["name"] for commit in commits}
    directory = model_log_directory(project_root, model_name)
    for path in directory.glob("*-full.csv"):
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("run_id") == run_id and row.get("phase") in names:
                    offset = max(offset, int(row["global_step"]))
    return offset


METRIC_SCHEMAS = {
    "-training.csv": TRAINING_CONDENSED_FIELDS,
    "-training-full.csv": TRAINING_FIELDS,
    "-validation.csv": VALIDATION_CONDENSED_FIELDS,
    "-validation-full.csv": VALIDATION_FIELDS,
    "-validation-class-shares.csv": CLASS_SHARE_FIELDS,
}


def _batch_schema(fields):
    return [f for f in fields if f not in {"seconds_per_iteration", "iterations_total"}]


def _existing_fields(path, fields):
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as stream:
            existing = next(csv.reader(stream), [])
        if existing == _batch_schema(fields):
            return existing
    return fields


def _legacy_condensed_fields(path, fields):
    if (
        fields in (TRAINING_CONDENSED_FIELDS, VALIDATION_CONDENSED_FIELDS)
        and path.is_file()
    ):
        legacy = [
            f
            for f in _batch_schema(fields)
            if f not in {"phase", "algorithm", "iteration", "global_step"}
        ]
        with path.open(encoding="utf-8", newline="") as stream:
            if next(csv.reader(stream), []) == legacy:
                return legacy
    return None


def model_metric_tables(project_root, model_name):
    directory = model_log_directory(project_root, model_name)
    for path in directory.glob("*.csv"):
        for suffix, fields in METRIC_SCHEMAS.items():
            if path.name.endswith(suffix):
                yield (
                    path,
                    _legacy_condensed_fields(path, fields)
                    or _existing_fields(path, fields),
                )
                break


def restore_metric_positions(tables, run_id, positions, missing_offset=None):
    tables = list(tables)
    sizes = {path.name: path.stat().st_size for path, _ in tables if path.is_file()}
    for name, offset in positions.items():
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ValueError(f"Invalid metric checkpoint position for {name}")
        if sizes.get(name, 0) < offset:
            raise ValueError(f"Metric table shorter than checkpoint position: {name}")
    for path, fields in tables:
        offset = positions.get(path.name, missing_offset)
        if offset is None or sizes.get(path.name, 0) == offset:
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
                    source.seek(offset)
                    rows = csv.DictReader(source, fieldnames=fields if offset else None)
                    writer.writerows(row for row in rows if row["run_id"] != run_id)


class _CsvAppender:
    """Validate and append complete row groups to one CSV file."""

    @beartype
    def __init__(self, path: Path, fields: list[str]) -> None:
        self.path = path
        self.fields = _existing_fields(path, fields)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_header()

    @beartype
    def _ensure_header(self) -> None:
        if self.path.exists() and self.path.stat().st_size > 0:
            with self.path.open("r", encoding="utf-8", newline="") as file:
                reader = csv.DictReader(file)
                existing = reader.fieldnames
                if "schema_version" in self.fields:
                    validate_metrics_csv_header(existing, self.path)
                    for row in reader:
                        validate_metrics_csv_row(row, self.path)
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
        if "schema_version" in self.fields:
            expected = _metric_version(self.fields)
            for row in row_group:
                version = row.setdefault("schema_version", expected)
                require_contract_version("metrics schema", version, expected)
        if not row_group:
            return
        with self.path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=self.fields, extrasaction="raise")
            for row in row_group:
                if "metric" in self.fields:
                    row.setdefault("metric", "loss")
                if "is_primary" in self.fields:
                    row.setdefault(
                        "is_primary",
                        row.get("metric") == "loss"
                        and row.get("target") == TOTAL_TARGET,
                    )
                # Existing tables retain their physical schema and checkpoint byte offsets.
                if "iterations_total" not in self.fields and "iterations_total" in row:
                    total = row.pop("iterations_total")
                    if "batches_total" in self.fields:
                        row["batches_total"] = total
                    row["batch"] = row["iteration"]
                if (
                    "seconds_per_iteration" not in self.fields
                    and "seconds_per_iteration" in row
                ):
                    elapsed = row.pop("seconds_per_iteration")
                    if elapsed is not None:
                        row["seconds_per_batch"] = elapsed
                        if "window_batches" in self.fields:
                            row["window_batches"] = 1
                writer.writerow(row)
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
        dataset_name: str | None = None,
        dataset_count: int = 1,
        validation_enabled: bool = True,
    ) -> None:
        prefix = dataset_artifact_prefix(
            project_root,
            model_name,
            dataset_name=dataset_name,
            dataset_count=dataset_count,
        )
        self.model_name = model_name
        self.phase = ""
        self.algorithm = "supervised"
        self.iteration = 0
        self.dataset_name = dataset_name
        self.rank = rank
        self.class_share_columns = tuple(class_share_columns)
        self.training_path = Path(f"{prefix}-training.csv")
        self.training_full_path = Path(f"{prefix}-training-full.csv")
        self.validation_path = Path(f"{prefix}-validation.csv")
        self.validation_full_path = Path(f"{prefix}-validation-full.csv")
        self.class_share_path = Path(f"{prefix}-validation-class-shares.csv")
        # Recovery offsets refer to bytes. Leave legacy files in place and start
        # a companion table for observations that use the expanded header.
        self._legacy_tables = []
        for attr, fields in (
            ("training_path", TRAINING_CONDENSED_FIELDS),
            ("validation_path", VALIDATION_CONDENSED_FIELDS),
        ):
            path = getattr(self, attr)
            if legacy := _legacy_condensed_fields(path, fields):
                self._legacy_tables.append((path, legacy))
                suffix = path.name.removeprefix(prefix.name)
                setattr(self, attr, prefix.with_name(f"{prefix.name}.phases{suffix}"))
        self._training: _CsvAppender | None = _CsvAppender(
            self.training_path, TRAINING_CONDENSED_FIELDS
        )
        self._training_full: _CsvAppender | None = _CsvAppender(
            self.training_full_path, TRAINING_FIELDS
        )
        self._validation: _CsvAppender | None = (
            _CsvAppender(self.validation_path, VALIDATION_CONDENSED_FIELDS)
            if validation_enabled
            else None
        )
        self._validation_full: _CsvAppender | None = (
            _CsvAppender(self.validation_full_path, VALIDATION_FIELDS)
            if validation_enabled
            else None
        )
        self.validation_enabled = validation_enabled
        self._class_shares: _CsvAppender | None = None

    def _tables(self):
        return (
            *self._legacy_tables,
            (self.training_path, TRAINING_CONDENSED_FIELDS),
            (self.training_full_path, TRAINING_FIELDS),
            (self.validation_path, VALIDATION_CONDENSED_FIELDS),
            (self.validation_full_path, VALIDATION_FIELDS),
            (self.class_share_path, CLASS_SHARE_FIELDS),
        )

    def checkpoint_positions(self):
        return {
            path.name: path.stat().st_size if path.is_file() else 0
            for path, _ in self._tables()
        }

    def restore_positions(self, run_id, positions):
        """Remove this run's uncommitted suffix, preserving other runs' rows."""
        if self._legacy_tables and positions:
            positions = {
                self.training_path.name: 0,
                self.validation_path.name: 0,
                **positions,
            }
        tables = [
            (path, _existing_fields(path, fields)) for path, fields in self._tables()
        ]
        restore_metric_positions(tables, run_id, positions)

    @beartype
    def _common(
        self,
        *,
        run_id: str,
        session_id: str,
        timestamp: str,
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
            "timestamp_utc": timestamp,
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
        run_id: str,
        session_id: str,
        epoch: int,
        batch: int,
        batches_total: int,
        global_step: int,
        window_batches: int,
        total_loss: Any,
        target_losses: Mapping[str, Any],
        learning_rate: float,
        seconds_per_batch: float,
        dataset: str | None = None,
        part: str | None = None,
    ) -> None:
        timestamp = _timestamp_utc()
        common = self._common(
            run_id=run_id,
            session_id=session_id,
            timestamp=timestamp,
            epoch=epoch,
            batch=batch,
            batches_total=batches_total,
            global_step=global_step,
            dataset=dataset,
            part=part,
        )
        full_common = {
            field: value
            for field, value in common.items()
            if field in FULL_COMMON_FIELDS
        }
        measurements = [(TOTAL_TARGET, total_loss), *target_losses.items()]
        rows = [
            {
                **full_common,
                "window_batches": window_batches,
                "target": target,
                "value": _metric_value(value),
                "learning_rate": float(learning_rate),
                "seconds_per_batch": float(seconds_per_batch),
            }
            for target, value in measurements
        ]
        if self._training_full is None:
            self._training_full = _CsvAppender(self.training_full_path, TRAINING_FIELDS)
        self._training_full.append(rows, durable=False)

        total_value = _metric_value(total_loss)
        condensed = {
            **{field: common[field] for field in CONDENSED_PROGRESS},
            "metric": "loss",
            "value": total_value,
            "learning_rate": float(learning_rate),
            "seconds_per_batch": float(seconds_per_batch),
        }
        if self._training is None:
            self._training = _CsvAppender(self.training_path, TRAINING_CONDENSED_FIELDS)
        self._training.append([condensed], durable=False)
        _log_training_progress(
            dataset or self.dataset_name,
            f"Epoch {epoch:3d} | Batch {batch:5d}/{batches_total:5d}",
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
        run_id: str,
        session_id: str,
        evaluation_kind: str,
        epoch: int,
        completed_epochs: int | None = None,
        batch: int,
        batches_total: int,
        global_step: int,
        total_loss: Any,
        target_losses: Mapping[str, Any],
        accuracies: Mapping[str, Any] | None = None,
        baseline_loss: Any,
        baseline_target_losses: Mapping[str, Any],
        class_distributions: Mapping[str, Iterable[Mapping[str, Any]]],
        learning_rate: float,
        elapsed_seconds: float,
        dataset: str | None = None,
        part: str | None = None,
    ) -> str:
        timestamp = _timestamp_utc()
        evaluation_id = uuid.uuid4().hex
        common = self._common(
            run_id=run_id,
            session_id=session_id,
            timestamp=timestamp,
            epoch=epoch,
            batch=batch,
            batches_total=batches_total,
            global_step=global_step,
            dataset=dataset,
            part=part,
        )
        validation_context = {
            **{
                field: value
                for field, value in common.items()
                if field in FULL_COMMON_FIELDS
            },
            "evaluation_id": evaluation_id,
            "evaluation_kind": evaluation_kind,
            "learning_rate": float(learning_rate),
            "elapsed_seconds": float(elapsed_seconds),
        }
        measurements = [
            ("loss", TOTAL_TARGET, total_loss),
            ("baseline_loss", TOTAL_TARGET, baseline_loss),
            *(("loss", target, value) for target, value in target_losses.items()),
            *(
                ("accuracy", target, value)
                for target, value in (accuracies or {}).items()
            ),
            *(
                ("baseline_loss", target, value)
                for target, value in baseline_target_losses.items()
            ),
        ]
        if completed_epochs is not None:
            measurements.insert(0, ("epochs_completed", TOTAL_TARGET, completed_epochs))
        if not self.validation_enabled:
            raise ValueError("Validation metrics are disabled for this dataset")
        if self._validation_full is None:
            self._validation_full = _CsvAppender(
                self.validation_full_path, VALIDATION_FIELDS
            )
        self._validation_full.append(
            [
                {
                    **validation_context,
                    "metric": metric,
                    "target": target,
                    "value": _metric_value(value),
                }
                for metric, target, value in measurements
            ],
            durable=True,
        )

        total_value = _metric_value(total_loss)
        baseline_value = _metric_value(baseline_loss)
        condensed = [
            {
                **{field: common[field] for field in CONDENSED_PROGRESS},
                "metric": metric,
                "value": value,
            }
            for metric, value in (
                ("loss", total_value),
                ("baseline_loss", baseline_value),
            )
        ]
        if self._validation is None:
            self._validation = _CsvAppender(
                self.validation_path, VALIDATION_CONDENSED_FIELDS
            )
        self._validation.append(condensed, durable=True)
        logger.bind(dataset=dataset or self.dataset_name).info(
            f"[INFO] Validation | Epoch: {epoch:3d} | Batch: {batch} | "
            f"Loss: {_format_number(total_value)} | "
            f"Baseline Loss: {_format_number(baseline_value)}"
        )

        class_rows: list[dict[str, Any]] = []
        class_context = {
            **common,
            "evaluation_id": evaluation_id,
            "evaluation_kind": evaluation_kind,
        }
        for target, distribution in class_distributions.items():
            target_rows = list(distribution)
            if not target_rows:
                class_rows.append(
                    {
                        **class_context,
                        "target": target,
                        "class_id": "",
                        "class_label": "",
                        "count": 0,
                        "total_count": 0,
                        "share": "",
                        "status": "no_valid_predictions",
                    }
                )
                continue
            for class_row in target_rows:
                class_rows.append(
                    {
                        **class_context,
                        "target": target,
                        "class_id": class_row["class_id"],
                        "class_label": class_row["class_label"],
                        "count": class_row["count"],
                        "total_count": class_row["total_count"],
                        "share": class_row["share"],
                        "status": "ok",
                    }
                )
        if class_rows and not self.class_share_columns:
            raise ValueError(
                "Class-share rows were provided without configured class-share columns."
            )
        if class_rows and self._class_shares is None:
            self._class_shares = _CsvAppender(self.class_share_path, CLASS_SHARE_FIELDS)
        if self._class_shares is not None:
            self._class_shares.append(class_rows, durable=True)
        return evaluation_id

    def write_observation(
        self,
        *,
        validation,
        run_id,
        session_id,
        epoch,
        iteration,
        batches_total,
        global_step,
        values,
        primary,
        learning_rate,
        elapsed_seconds=0.0,
        dataset=None,
        part=None,
        initial=False,
    ):
        """Use the supervised tables for named algorithm-specific scalar metrics."""
        self.iteration = iteration
        common = self._common(
            run_id=run_id,
            session_id=session_id,
            timestamp=_timestamp_utc(),
            epoch=epoch,
            dataset=dataset,
            part=part,
            batch=None,
            batches_total=None,
            global_step=global_step,
        )
        common = {
            key: value for key, value in common.items() if key in FULL_COMMON_FIELDS
        }
        common["iterations_total"] = batches_total
        evaluation_id = uuid.uuid4().hex
        rows = []
        for name, value in values.items():
            row = {
                **common,
                "metric": name,
                "target": TOTAL_TARGET,
                "value": None if value is None else float(value),
                "is_primary": name == primary,
                "learning_rate": learning_rate,
            }
            if validation:
                row.update(
                    evaluation_id=evaluation_id,
                    evaluation_kind="initial" if initial else "iteration_end",
                    elapsed_seconds=elapsed_seconds,
                )
            else:
                row["seconds_per_iteration"] = elapsed_seconds
            rows.append(row)
        full = self._validation_full if validation else self._training_full
        condensed = self._validation if validation else self._training
        if full is None:
            full = _CsvAppender(
                self.validation_full_path if validation else self.training_full_path,
                VALIDATION_FIELDS if validation else TRAINING_FIELDS,
            )
            if validation:
                self._validation_full = full
            else:
                self._training_full = full
        if condensed is None:
            condensed = _CsvAppender(
                self.validation_path if validation else self.training_path,
                VALIDATION_CONDENSED_FIELDS
                if validation
                else TRAINING_CONDENSED_FIELDS,
            )
            if validation:
                self._validation = condensed
            else:
                self._training = condensed
        full.append(rows, durable=validation)
        fields = (
            VALIDATION_CONDENSED_FIELDS if validation else TRAINING_CONDENSED_FIELDS
        )
        condensed.append(
            [
                {key: row.get(key) for key in fields if key != "schema_version"}
                for row in rows
                if row["is_primary"]
            ],
            durable=validation,
        )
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
            logger.bind(dataset=dataset or self.dataset_name).info(
                f"[INFO] Validation | {progress} | {primary}: {value} | "
                f"Elapsed {_format_number(elapsed_seconds)}s"
            )
        else:
            _log_training_progress(
                dataset or self.dataset_name,
                progress,
                primary,
                values[primary],
                learning_rate,
                elapsed_seconds,
                "Iteration",
            )
