import argparse
import csv
import html
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import plotly.colors as pc
import plotly.graph_objects as go
from loguru import logger
from plotly.subplots import make_subplots

from sequifier.helpers import configure_logger
from sequifier.logging_paths import model_log_directory
from sequifier.training.metrics import (
    SOURCE_EVALUATION_PREFIX,
    TOTAL_TARGET,
    validate_metrics_csv_header,
)
from sequifier.typechecking import beartype


class DataContinuityError(Exception):
    """Non-monotonic training batch or epoch sequence."""


@dataclass
class EvaluationMetrics:
    """Losses measured on one evaluation source."""

    val_losses: dict[float, float] = field(default_factory=dict)
    baseline_losses: dict[float, float] = field(default_factory=dict)
    var_losses: dict[str, dict[float, float]] = field(default_factory=dict)

    def plot_data(self):
        steps = sorted(self.val_losses)
        return {
            "val_x": steps,
            "val_y": [self.val_losses[step] for step in steps],
            "base_y": (
                [self.baseline_losses[step] for step in steps]
                if self.val_losses.keys() <= self.baseline_losses.keys()
                else []
            ),
            "var_losses": self.var_losses,
        }


@dataclass
class TrainingMetrics:
    """One training curve and the evaluation sources for its phase."""

    evaluations: dict[str, EvaluationMetrics] = field(
        default_factory=lambda: defaultdict(EvaluationMetrics)
    )
    train_losses: dict[float, dict[int, tuple[int, float | None]]] = field(
        default_factory=dict
    )
    train_window_batches: dict[float, dict[int, int]] = field(default_factory=dict)
    use_iterations: bool = False
    training_label: str = "Training Loss"
    validation_label: str = "Validation Loss"


def _source_name(row):
    return ".".join(filter(None, (row["dataset"], row["part"])))


class StructuredMetricsParser:
    """Read rank-0 training and validation tables for the latest logical run."""

    @beartype
    def __init__(self, model_name: str):
        self.model = model_name

    @beartype
    def parse_files(self, training_file: str, validation_file: str) -> TrainingMetrics:
        training_rows = self._read_rows(training_file)
        validation_rows = self._read_rows(validation_file)
        return self.parse_rows(training_rows, validation_rows)

    def parse_rows(self, training_rows, validation_rows, *, allow_training_only=False):
        policy_windows = {
            (row["run_id"], row["phase"], row["iteration"]): int(float(row["value"]))
            for row in training_rows
            if row["metric"] == "window_iterations"
        }
        validation_rows = [
            row
            for row in validation_rows
            if not (row.get("evaluation_kind") or "").startswith(
                SOURCE_EVALUATION_PREFIX
            )
        ]
        total_training_rows = [
            row
            for row in training_rows
            if row["target"] == TOTAL_TARGET and row["is_primary"].lower() == "true"
        ]
        if not total_training_rows:
            raise DataContinuityError(
                f"[{self.model}]: No valid training loss data found."
            )
        run_id = total_training_rows[-1]["run_id"]
        total_training_rows = [
            row for row in total_training_rows if row["run_id"] == run_id
        ]
        last_row = total_training_rows[-1]
        policy_rows = last_row["algorithm"] != "supervised"
        if policy_rows:
            phase = last_row["phase"]
            training_metric = last_row["metric"]
            total_training_rows = [
                row
                for row in total_training_rows
                if row["phase"] == phase and row["metric"] == training_metric
            ]
            validation_rows = [row for row in validation_rows if row["phase"] == phase]
            primary_validation = [
                row
                for row in validation_rows
                if row["run_id"] == run_id
                and row.get("is_primary", "").lower() == "true"
            ]
            validation_metric = (
                primary_validation[-1].get("metric") if primary_validation else None
            )
        else:
            total_training_rows = [
                row for row in total_training_rows if row["algorithm"] == "supervised"
            ]
            validation_rows = [
                row for row in validation_rows if row["algorithm"] == "supervised"
            ]
            validation_metric = "loss"
        metrics = TrainingMetrics(use_iterations=policy_rows)
        if policy_rows:
            metrics.training_label = last_row["metric"]

        for row in total_training_rows:
            if row["run_id"] != run_id:
                continue
            epoch = 0 if policy_rows else int(row["epoch"])
            batch = int(row["iteration"] if policy_rows else row["batch"])
            batches_total = int(
                row["iterations_total"] if policy_rows else row["batches_total"]
            )
            metrics.train_losses.setdefault(epoch, {})[batch] = (
                batches_total,
                float(row["value"]) if row["value"] != "" else None,
            )
            previous_batches = metrics.train_window_batches.setdefault(epoch, {})
            window_batches = (
                policy_windows[run_id, row["phase"], row["iteration"]]
                if policy_rows
                else int(row["window_batches"])
            )
            if window_batches <= 0:
                raise DataContinuityError(
                    f"[{self.model} Epoch {epoch} Batch {batch}]: "
                    f"Invalid training metric window size {window_batches}."
                )
            previous_batches[batch] = window_batches

        for row in validation_rows:
            if row["run_id"] != run_id or row["value"] == "":
                continue
            source = "" if policy_rows else _source_name(row)
            evaluation = metrics.evaluations[source]
            epoch_position = (
                int(row["iteration"]) if policy_rows else self._epoch_position(row)
            )
            metric = row["metric"]
            target = row["target"]
            value = float(row["value"])
            if (
                metric == validation_metric
                and (not policy_rows or row.get("is_primary", "").lower() == "true")
            ) and target == TOTAL_TARGET:
                evaluation.val_losses[epoch_position] = value
                if policy_rows:
                    metrics.validation_label = metric
            elif metric == "baseline_loss" and target == TOTAL_TARGET:
                evaluation.baseline_losses[epoch_position] = value
            elif metric == validation_metric and target and target != TOTAL_TARGET:
                evaluation.var_losses.setdefault(target, {})[epoch_position] = value

        if (allow_training_only and not validation_rows) or (
            policy_rows and validation_metric
        ):
            return metrics
        if not metrics.evaluations:
            raise DataContinuityError(
                f"[{self.model}]: No valid validation loss data found."
            )
        for source, evaluation in metrics.evaluations.items():
            if not evaluation.val_losses:
                raise DataContinuityError(
                    f"[{self.model}]: No valid validation loss data for {source!r}."
                )
            missing = evaluation.val_losses.keys() - evaluation.baseline_losses.keys()
            if missing:
                raise DataContinuityError(
                    f"[{self.model}]: Missing baseline loss data for {source!r} at "
                    f"validation positions {sorted(missing)!r}."
                )
        return metrics

    @staticmethod
    @beartype
    def _read_rows(path: str) -> list[dict[str, str]]:
        with open(path, "r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            validate_metrics_csv_header(reader.fieldnames, path)
            rows = list(reader)
            return rows

    @staticmethod
    @beartype
    def _epoch_position(row: dict[str, str]) -> float:
        epoch = int(row["epoch"])
        batch = int(row["batch"])
        batches_total = int(row["batches_total"])
        # A phase's initial evaluation records the number of completed epochs.
        if batch > 0 and batches_total > 0:
            return round(epoch - 1 + batch / batches_total, 8)
        return float(epoch)


@beartype
def parse_args_to_models(args: argparse.Namespace) -> list[str]:
    """Read model names from a file or comma-separated argument."""
    if os.path.isfile(args.models) and args.models.endswith(".txt"):
        with open(args.models, "r") as f:
            content = f.read()
        return [m.strip() for m in re.split(r"[\n,]", content) if m.strip()]

    return [m.strip() for m in args.models.split(",") if m.strip()]


@beartype
def resolve_models(args: argparse.Namespace) -> tuple[list[str], Optional[str]]:
    """Resolve a model argument, expanding a hyperparameter-search name."""
    models = parse_args_to_models(args)
    if len(models) != 1:
        return models, None

    name = models[0]
    study = Path(args.project_root) / "logs" / name
    if any(study.glob("*.log")):
        return models, None
    pattern = re.compile(rf"{re.escape(name)}-run-(\d+)")
    runs = [
        (int(match[1]), entry.name)
        for entry in study.glob("*")
        if (match := pattern.fullmatch(entry.name)) and entry.is_dir()
    ]
    return ([run for _, run in sorted(runs)], name) if runs else (models, None)


def _log_study(root, model):
    """Prefer a direct model unless the caller selected its study."""
    logs = Path(root) / "logs"
    study, _, index = model.rpartition("-run-")
    if (logs / model).is_dir():
        return None
    if study and index.isdigit() and (logs / study / model).is_dir():
        return study
    return None


def _model_plot_data(args, model, study_name=None):
    """Match native phase tables to the same logical run before plotting them."""
    parser = StructuredMetricsParser(model)
    parent = model_log_directory(args.project_root, model, study_name)
    path = parent / f"{model}-training-full.csv"
    rows = parser._read_rows(str(path)) if path.is_file() else []
    if not rows:
        raise DataContinuityError(
            f"No training metrics found for {model!r} in {parent}"
        )
    run_id = rows[-1]["run_id"]
    path = parent / f"{model}-validation-full.csv"
    evaluations = parser._read_rows(str(path)) if path.is_file() else []
    training = defaultdict(list)
    for row in rows:
        if row["run_id"] == run_id:
            training[row["phase"], row["dataset"]].append(row)
    validation = defaultdict(list)
    for row in evaluations:
        if row["run_id"] == run_id:
            validation[row["phase"]].append(row)

    # Evaluation-only datasets and pooled policy scores belong to the phase.
    # Keep a dataset's own evaluation views with its training curve.
    phases = {}
    for (phase, dataset), records in training.items():
        sources = [
            row
            for row in validation[phase]
            if row["dataset"] == dataset or (phase, row["dataset"]) not in training
        ]
        metrics = parser.parse_rows(records, sources, allow_training_only=True)
        name = " / ".join(filter(None, (model, phase, dataset)))
        curve = _training_plot_data(metrics, args.bucket_training_batches, name)
        panels = metrics.evaluations or {"": EvaluationMetrics()}
        for source, evaluation in panels.items():
            label = f"{name} / {source}" if source else name
            phases[label] = {
                **curve,
                **evaluation.plot_data(),
                "validation_label": (
                    f"Validation Loss ({source})"
                    if source
                    else metrics.validation_label
                ),
            }
    if len(phases) == 1:
        return next(iter(phases.values()))
    return {"phases": phases}


@beartype
def _training_plot_data(
    metrics: TrainingMetrics, bucket_batches: Optional[int], model: str
) -> dict[str, Any]:
    """Bucket a training curve once for all of its evaluation views."""
    train_x, train_y = [], []

    def position(epoch, batch, total):
        return batch if metrics.use_iterations else round(epoch - 1 + batch / total, 8)

    for epoch in sorted(list(metrics.train_losses.keys())):
        epoch_dict = metrics.train_losses[epoch]
        if not epoch_dict:
            continue

        epoch_data = []
        previous_batch = 0
        epoch_window_batches = metrics.train_window_batches.get(epoch, {})
        for batch in sorted(epoch_dict):
            inferred_window_batches = batch - previous_batch
            epoch_data.append(
                (
                    batch,
                    epoch_dict[batch][0],
                    epoch_dict[batch][1],
                    epoch_window_batches.get(batch, inferred_window_batches),
                )
            )
            previous_batch = batch

        if bucket_batches is not None:
            chunk: list[tuple[int, int, float | None, int]] = []
            chunk_batches = 0

            def append_chunk() -> None:
                nonlocal chunk, chunk_batches
                # Empty windows still occupy their original positions in the bucket.
                weighted_loss = 0.0
                scored_batches = 0
                for _, _, loss, size in chunk:
                    if loss is not None:
                        weighted_loss += loss * size
                        scored_batches += size
                last_batch, num_batches = chunk[-1][0], chunk[-1][1]
                train_x.append(position(epoch, last_batch, num_batches))
                train_y.append(
                    weighted_loss / scored_batches if scored_batches else None
                )
                chunk = []
                chunk_batches = 0

            for entry in epoch_data:
                window_batches = entry[3]
                if window_batches > bucket_batches:
                    raise ValueError(
                        f"[{model} Epoch {epoch}]: --bucket-training-batches "
                        f"({bucket_batches}) cannot contain a logged metric window "
                        f"of {window_batches} batches."
                    )
                if chunk_batches + window_batches > bucket_batches:
                    raise ValueError(
                        f"[{model} Epoch {epoch}]: --bucket-training-batches "
                        f"({bucket_batches}) splits a logged metric window at "
                        f"batch {entry[0]}."
                    )
                chunk.append(entry)
                chunk_batches += window_batches
                if chunk_batches == bucket_batches:
                    append_chunk()

            if chunk:
                append_chunk()
        else:
            for batch, num_batches, loss, _ in epoch_data:
                train_x.append(position(epoch, batch, num_batches))
                train_y.append(loss)

    if not train_x:
        raise DataContinuityError(
            f"[{model}]: Training arrays ended up empty after formatting."
        )

    return {
        "progress_label": "Iteration" if metrics.use_iterations else "Epoch",
        "train_x": train_x,
        "train_y": train_y,
        "training_label": metrics.training_label,
    }


@beartype
def _add_invalid_runs(fig: go.Figure, invalid_runs: dict[str, str]) -> None:
    """Add skipped run details below a report."""
    invalid_text = "<br>".join(
        html.escape(f"{model}: {reason}") for model, reason in invalid_runs.items()
    )
    fig.add_annotation(
        text=f"<b>Invalid training runs:</b><br>{invalid_text or 'None'}",
        xref="paper",
        yref="paper",
        x=0,
        y=-0.2,
        yanchor="top",
        showarrow=False,
        align="left",
    )
    fig.update_layout(margin_b=max(120, 60 + 18 * len(invalid_runs)))


def _trace_mode(values):
    """Keep isolated measurements visible without connecting across gaps."""
    if len(values) == 1:
        return "markers"
    return "lines+markers" if None in values else "lines"


@beartype
def _single_model_figure(
    model: str,
    data: dict[str, Any],
    yaxis_type: str,
    invalid_runs: Optional[dict[str, str]] = None,
) -> go.Figure:
    """Build the training plot for a model or one phase of a mixed run."""
    progress_label = data.get("progress_label", "Epoch")
    policy_metrics = data.get("training_label", "Training Loss") != "Training Loss"
    if policy_metrics:
        yaxis_type = "linear"
    has_var_losses = bool(data.get("var_losses"))
    subplot_titles = (
        ("Global Losses", "Normalized Variable Validation Losses")
        if has_var_losses
        else (
            "Training and validation metrics" if policy_metrics else "Global Losses",
            "",
        )
    )

    fig = make_subplots(rows=1, cols=2, subplot_titles=subplot_titles)

    fig.add_trace(
        go.Scatter(
            x=data["val_x"],
            y=data["val_y"],
            mode=_trace_mode(data["val_y"]),
            name=data.get("validation_label", "Validation Loss"),
            hovertemplate=f"<b>{model}</b><br>{data.get('validation_label', 'Validation Loss')}: %{{y}}<br>{progress_label}: %{{x}}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data["train_x"],
            y=data["train_y"],
            mode=_trace_mode(data["train_y"]),
            name=data.get("training_label", "Training Loss"),
            hovertemplate=f"<b>{model}</b><br>{data.get('training_label', 'Training Loss')}: %{{y}}<br>{progress_label}: %{{x}}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    if data["base_y"]:
        fig.add_trace(
            go.Scatter(
                x=data["val_x"],
                y=data["base_y"],
                mode=_trace_mode(data["base_y"]),
                name="Baseline Loss",
                line=dict(dash="dash"),
                hovertemplate=f"<b>{model}</b><br>Baseline Loss: %{{y}}<br>{progress_label}: %{{x}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    fig.update_xaxes(title_text=progress_label, dtick=1, row=1, col=1)
    fig.update_yaxes(
        title_text="Metric" if policy_metrics else "Loss", type=yaxis_type, row=1, col=1
    )

    if has_var_losses:
        for var, epoch_dict in data["var_losses"].items():
            epochs = sorted(list(epoch_dict.keys()))
            if not epochs:
                continue
            base_val = epoch_dict[epochs[0]]
            y_norm = [
                epoch_dict[e] / base_val
                if base_val != 0 and not np.isnan(base_val)
                else epoch_dict[e]
                for e in epochs
            ]
            fig.add_trace(
                go.Scatter(
                    x=epochs,
                    y=y_norm,
                    mode=_trace_mode(y_norm),
                    name=var,
                    hovertemplate=f"<b>{var}</b>: %{{y}}<br>{progress_label}: %{{x}}<extra></extra>",
                ),
                row=1,
                col=2,
            )

        fig.update_xaxes(title_text=progress_label, dtick=1, row=1, col=2)
        fig.update_yaxes(
            title_text="Loss / Epoch 0 Loss", type=yaxis_type, row=1, col=2
        )
    else:
        logger.warning(
            f"No variable validation losses found for model '{model}'. Second subplot will be empty."
        )

    fig.update_layout(title_text=f"Training Visualization: {model}")
    if invalid_runs is not None:
        _add_invalid_runs(fig, invalid_runs)
    return fig


@beartype
def _generate_multi_model_plot(
    models: list[str],
    all_data: dict[str, Any],
    yaxis_type: str,
    out_path: str,
    invalid_runs: dict[str, str],
) -> None:
    """Write a multi-model training report."""
    fig = make_subplots(
        rows=1, cols=2, subplot_titles=("Validation Losses", "Training Losses")
    )
    if any(
        data.get("training_label", "Training Loss") != "Training Loss"
        for data in all_data.values()
    ):
        yaxis_type = "linear"
    initial_baseline = None
    check_baseline = (
        os.getenv("SKIP_BASELINE_CHECK") is None
        and os.getenv("SEQUIFIER_SKIP_BASELINE_CHECK") is None
    )
    colors = pc.qualitative.Plotly

    for i, model in enumerate(models):
        data = all_data[model]
        progress_label = data.get("progress_label", "Epoch")
        color = colors[i % len(colors)]

        fig.add_trace(
            go.Scatter(
                x=data["val_x"],
                y=data["val_y"],
                mode=_trace_mode(data["val_y"]),
                name=model,
                legendgroup=model,
                line=dict(color=color),
                showlegend=True,
                hovertemplate=f"<b>{model}</b><br>{data.get('validation_label', 'Validation Loss')}: %{{y}}<br>{progress_label}: %{{x}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=data["train_x"],
                y=data["train_y"],
                mode=_trace_mode(data["train_y"]),
                name=model,
                legendgroup=model,
                line=dict(color=color),
                showlegend=False,
                hovertemplate=f"<b>{model}</b><br>{data.get('training_label', 'Training Loss')}: %{{y}}<br>{progress_label}: %{{x}}<extra></extra>",
            ),
            row=1,
            col=2,
        )

        if data["base_y"]:
            first = data["base_y"][0]
            if initial_baseline is None:
                initial_baseline = first
            elif check_baseline and not np.isclose(
                initial_baseline, first, atol=1e-2, equal_nan=True
            ):
                raise DataContinuityError(
                    f"Initial baseline validation loss differs for {model!r}. "
                    f"Expected {initial_baseline}, got {first}."
                )
            fig.add_trace(
                go.Scatter(
                    x=data["val_x"],
                    y=data["base_y"],
                    mode=_trace_mode(data["base_y"]),
                    name=f"{model} Baseline Loss",
                    legendgroup=model,
                    line=dict(dash="dash", color=color),
                    hovertemplate=f"<b>{model}</b><br>Baseline Loss: %{{y}}<br>{progress_label}: %{{x}}<extra></extra>",
                ),
                row=1,
                col=1,
            )

    labels = {data.get("progress_label", "Epoch") for data in all_data.values()}
    progress_label = " / ".join(sorted(labels))
    fig.update_xaxes(title_text=progress_label, dtick=1, row=1, col=1)
    fig.update_yaxes(
        title_text="Metric" if "Iteration" in labels else "Loss",
        type=yaxis_type,
        row=1,
        col=1,
    )
    fig.update_xaxes(title_text=progress_label, dtick=1, row=1, col=2)
    fig.update_yaxes(title_text="Loss", type=yaxis_type, row=1, col=2)

    fig.update_layout(title_text="Multi-Model Training Visualization")
    _add_invalid_runs(fig, invalid_runs)
    fig.write_html(out_path, include_plotlyjs="cdn")
    logger.info(f"Visualization HTML generated and saved successfully to {out_path}")


@beartype
def generate_html_report(
    all_data: dict[str, Any],
    models: list[str],
    args: argparse.Namespace,
    report_name: Optional[str] = None,
    invalid_runs: Optional[dict[str, str]] = None,
) -> None:
    """Write the model-count-appropriate HTML report."""
    output_dir = os.path.join(args.project_root, "outputs", "visualization")
    os.makedirs(output_dir, exist_ok=True)

    yaxis_type = "log" if args.log_scale else "linear"

    if any("phases" in data for data in all_data.values()):
        filename = report_name or (
            f"{models[0]}-training-visualization"
            if len(models) == 1
            else "multi-model-training-visualization"
        )
        figures = [
            _single_model_figure(label, data, yaxis_type)
            for model in models
            for label, data in all_data[model]
            .get("phases", {model: all_data[model]})
            .items()
        ]
        if invalid_runs:
            _add_invalid_runs(figures[-1], invalid_runs)
        with open(
            os.path.join(output_dir, f"{filename}.html"), "w", encoding="utf-8"
        ) as file:
            file.write("<!doctype html><html><head><meta charset='utf-8'></head><body>")
            for index, figure in enumerate(figures):
                file.write(
                    figure.to_html(
                        full_html=False, include_plotlyjs="cdn" if index == 0 else False
                    )
                )
            file.write("</body></html>")
    elif len(models) == 1:
        model = models[0]
        filename = report_name or f"{model}-training-visualization"
        figure = _single_model_figure(
            model, all_data[model], yaxis_type, invalid_runs if report_name else None
        )
        figure.write_html(
            os.path.join(output_dir, f"{filename}.html"), include_plotlyjs="cdn"
        )
    else:
        filename = (
            f"{report_name}.html"
            if report_name
            else "multi-model-training-visualization.html"
        )
        out_path = os.path.join(output_dir, filename)
        _generate_multi_model_plot(
            models, all_data, yaxis_type, out_path, invalid_runs or {}
        )


@beartype
def visualize_training(args: argparse.Namespace) -> None:
    """Read structured metrics and write training visualization HTML."""
    models, report_name = resolve_models(args)
    if not models:
        raise ValueError("No models provided to visualize.")

    all_data: dict[str, Any] = {}
    invalid_runs: dict[str, str] = {}

    for model in models:
        # Route visualization events to the current model's operational logs.
        study_name = report_name or _log_study(args.project_root, model)
        configure_logger(args.project_root, model, rank=0, study_name=study_name)

        logger.info(f"Parsing structured metrics for model: {model}")
        try:
            all_data[model] = _model_plot_data(args, model, study_name)
        except (DataContinuityError, FileNotFoundError) as error:
            invalid_runs[model] = str(error).removeprefix(f"[{model}]: ")
            logger.warning(f"Skipping invalid training run '{model}': {error}")

    if not all_data:
        details = "; ".join(
            f"{model}: {reason}" for model, reason in invalid_runs.items()
        )
        if report_name is None:
            raise DataContinuityError(f"No valid training runs found. {details}")
        logger.warning("No valid training runs found; generating an empty report.")

    # Note: For multi-model setups, the logger context at this stage
    # will belong to the *last* model processed in the loop.
    logger.info("Generating HTML visualizations...")
    valid_models = list(all_data)
    generate_html_report(all_data, valid_models, args, report_name, invalid_runs)
