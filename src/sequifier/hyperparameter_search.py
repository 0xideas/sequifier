import csv
import ctypes
import json
import math
import os
import signal
import subprocess
import sys
import time
import warnings
from collections import deque
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass
from datetime import datetime
from itertools import count, groupby
from pathlib import Path
from typing import Any, Union

import numpy as np
import optuna
import torch._dynamo
import yaml
from loguru import logger
from optuna.trial import TrialState

from sequifier.config.composition import load_composed_yaml_config
from sequifier.diagnostics import InputError, brief
from sequifier.typechecking import beartype

torch._dynamo.config.suppress_errors = True
from sequifier.config.hyperparameter_search_config import (  # noqa: E402
    load_hyperparameter_search_config,
)
from sequifier.io.atomic import file_lock  # noqa: E402
from sequifier.io.yaml import TrainModelDumper  # noqa: E402
from sequifier.logging_paths import (  # noqa: E402
    artifact_directory,
    model_log_directory,
)
from sequifier.planning.catalog import SEARCH_CONFIG_ENV, current_receipt  # noqa: E402
from sequifier.planning.ownership import (  # noqa: E402
    capture_outputs,
    output_directory,
    published,
)
from sequifier.training.metrics import (  # noqa: E402
    SOURCE_EVALUATION_PREFIX,
    validate_metrics_csv_header,
)

_search_config: ContextVar[str | None] = ContextVar("search_config", default=None)

_DUPLICATE_OF_USER_ATTR = "sequifier_duplicate_of"
_MAX_CONSECUTIVE_DUPLICATE_PROPOSALS = 1000
_TRAINED_STATES = (TrialState.COMPLETE, TrialState.PRUNED)


@dataclass(frozen=True)
class TrialObservation:
    value: float
    step: int
    completed_epochs: int
    training_table: Path
    session_id: str

    def pruning_timeout(self, phase):
        # A policy update can include a full rollout before the next checkpoint.
        if phase.algorithm != "supervised":
            return 600.0
        times = deque(maxlen=2)
        try:
            with self.training_table.open(encoding="utf-8", newline="") as file:
                reader = csv.DictReader(line for line in file if line.endswith("\n"))
                validate_metrics_csv_header(reader.fieldnames, self.training_table)
                for row in reader:
                    if (
                        row["session_id"] != self.session_id
                        or row["phase"] != phase.name
                    ):
                        continue
                    if row["metric"] == "loss" and row["target"] == "__total__":
                        timestamp = row["timestamp_utc"].replace("Z", "+00:00")
                        times.append(datetime.fromisoformat(timestamp))
            if len(times) == 2:
                return 30 + 2 * (times[1] - times[0]).total_seconds()
        except (FileNotFoundError, ValueError):
            pass
        return 60.0


class TrialEvaluations:
    """Follow the objective phase in its run validation table."""

    def __init__(self, run_config, root):
        self.phase = run_config.ordered_phases[-1]
        self.monitor = self.phase.evaluation.monitor if self.phase.evaluation else None
        self.supervised = self.phase.algorithm == "supervised"
        self.direction = self.monitor.direction if self.monitor else "min"
        name = run_config.run.model_name
        self.study_name = run_config.run.study_name
        self.log_directory = model_log_directory(root, name, self.study_name)
        self.paths = [self.log_directory / f"{name}-validation-full.csv"]
        self.seen: set[str] = set()
        self.completed_epochs = 0
        self.positions: dict[Path, tuple[int, bytes]] = {}

    def _lines(self, stream, path):
        # Only advance past complete lines. Save the last line so recovery can
        # truncate and rewrite a table between polls without losing new rows.
        for line in iter(stream.readline, b""):
            if not line.endswith(b"\n"):
                break
            self.positions[path] = stream.tell(), line
            yield line.decode("utf-8")

    def rows(self):
        for path in self.paths:
            if not path.is_file():
                continue
            with path.open("rb") as stream:
                header = stream.readline()
                if not header.endswith(b"\n"):
                    continue
                names = next(csv.reader([header.decode("utf-8")]))
                validate_metrics_csv_header(names, path)
                if path in self.positions:
                    offset, previous = self.positions[path]
                    stream.seek(offset - len(previous))
                    if stream.read(len(previous)) != previous:
                        stream.seek(len(header))
                prefix = path.name.removesuffix("-validation-full.csv")
                training_table = path.with_name(f"{prefix}-training-full.csv")
                for row in csv.DictReader(self._lines(stream, path), fieldnames=names):
                    if None not in row.values():
                        yield {**row, "training_table": training_table}

    def observations(self):
        if self.monitor is None:
            return
        for evaluation_id, rows in groupby(
            self.rows(), key=lambda row: row["evaluation_id"]
        ):
            if not evaluation_id or evaluation_id in self.seen:
                continue
            selected = None
            for row in rows:
                if row["algorithm"] != self.phase.algorithm:
                    continue
                if row["phase"] != self.phase.name:
                    continue
                # Only the pooled policy observation participates in model selection.
                if row["evaluation_kind"].startswith(SOURCE_EVALUATION_PREFIX):
                    continue
                if self.supervised and (
                    row["dataset"] != self.monitor.dataset
                    or row["part"] != self.monitor.part
                ):
                    continue
                if row["metric"] == "epochs_completed" and (
                    self.supervised or self.phase.algorithm == "policy_imitation"
                ):
                    self.completed_epochs = max(
                        self.completed_epochs, int(float(row["value"]))
                    )
                if (
                    row["metric"] == self.monitor.metric
                    and row["target"] == "__total__"
                    and row["is_primary"].lower() == "true"
                ):
                    selected = row
            if selected is None or not selected["value"]:
                continue
            self.seen.add(evaluation_id)
            value = float(selected["value"])
            if not math.isfinite(value):
                continue
            step = int(
                selected["global_step"] if self.supervised else selected["iteration"]
            )
            yield TrialObservation(
                value,
                step,
                self.completed_epochs,
                selected["training_table"],
                selected["session_id"],
            )


@beartype
def create_sampler(config: Any, *, proposal: int = 0) -> optuna.samplers.BaseSampler:
    strategy = config.method
    sampler_seed = config.sampler_seed
    if strategy == "random":
        if sampler_seed is not None:
            stream = np.random.SeedSequence([sampler_seed, proposal])
            sampler_seed = stream.generate_state(1).item()
        return optuna.samplers.RandomSampler(seed=sampler_seed)
    if strategy == "grid":
        try:
            from optuna.samplers import BruteForceSampler
        except ImportError as error:
            raise RuntimeError(
                "Grid search requires Optuna >= 3.1 for BruteForceSampler."
            ) from error
        return BruteForceSampler(seed=sampler_seed)
    return optuna.samplers.TPESampler(
        seed=sampler_seed,
        multivariate=True,
    )


@beartype
def set_pdeathsig():
    """Ask Linux to SIGTERM children when this parent dies."""
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG = 1


def _trial_inference_command(config_path: Path, model_path: Path) -> list[str]:
    """Keep default model-scoped paths and isolate explicit destinations per trial."""
    command = [
        "sequifier",
        "infer",
        str(config_path),
        f"--model-paths={model_path.absolute()}",
    ]
    values = load_composed_yaml_config(str(config_path))
    rollout = values.get("rollout")
    output = (rollout if rollout is not None else values).get("output") or {}
    if path := output.get("manifest_path" if rollout is not None else "path"):
        base = Path(path)
        destination = base.with_name(f"{base.stem}-{model_path.stem}{base.suffix}")
        command.append(f"--output-path={destination}")
    return command


@beartype
def objective(
    trial: optuna.Trial, run_index: int, config, run_config: Any = None
) -> Union[float, tuple[float, ...]]:
    """Run one Optuna trial through the CLI trainer and validation metrics."""
    if run_config is None:
        run_config = config.sample_trial(trial, run_index)
    run_name = run_config.run.model_name
    evaluations = TrialEvaluations(run_config, config.run.project_root)

    config_path = (
        artifact_directory(config.run.project_root, "configs", evaluations.study_name)
        / f"{run_name}.yaml"
    )
    output_directory(config_path.parent)

    final_phase = run_config.ordered_phases[-1]
    if not config.evaluation_script_path and evaluations.monitor is None:
        raise ValueError(
            "Search requires a final phase evaluation monitor or a custom evaluation script"
        )
    expected_direction = (
        config.evaluation_metric_directions or [evaluations.direction]
    )[0]
    if (
        not config.evaluation_script_path
        and expected_direction != evaluations.direction
    ):
        raise ValueError(
            "search direction must match the final phase evaluation monitor"
        )
    serialized = run_config.trial_config_values()
    with open(config_path, "w") as f:
        yaml.dump(
            serialized,
            f,
            Dumper=TrainModelDumper,
            sort_keys=False,
        )

    published([config_path])

    log_dir = evaluations.log_directory
    output_directory(log_dir)
    prune_path = (log_dir / f"{run_name}.prune").resolve()
    prune_path.unlink(missing_ok=True)
    single_objective = len(config.evaluation_metrics or ()) <= 1
    # A custom score can use a different direction from the training monitor.
    report_intermediate = (
        single_objective
        and expected_direction == evaluations.direction
        and evaluations.monitor is not None
    )
    if report_intermediate:
        evaluations.seen.update(row["evaluation_id"] for row in evaluations.rows())

    env = os.environ.copy()
    if search := _search_config.get():
        env[SEARCH_CONFIG_ENV] = str(search)
    if report_intermediate and config.prune_trials:
        env["SEQUIFIER_HYPERPARAMETER_SEARCH_RUN"] = "1"
        env["SEQUIFIER_SEARCH_PRUNE_PATH"] = str(prune_path)
    else:
        env.pop("SEQUIFIER_HYPERPARAMETER_SEARCH_RUN", None)
    cmd = ["sequifier", "train", str(config_path)]
    process = subprocess.Popen(
        cmd,
        env=env,
        start_new_session=os.name == "posix",
        preexec_fn=set_pdeathsig if sys.platform.startswith("linux") else None,
    )

    def kill_training():
        # Include locally spawned training ranks and environment workers.
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            process.kill()
        process.wait()

    def consume_metrics(*, running):
        if not report_intermediate:
            return
        for observation in evaluations.observations():
            trial.report(observation.value, observation.step)
            if not running or not config.prune_trials:
                continue
            if config.pruning_warmup_epochs is not None:
                ready = observation.completed_epochs >= config.pruning_warmup_epochs
            else:
                warmup = (
                    config.pruning_warmup_batches
                    if evaluations.supervised
                    else config.pruning_warmup_iterations
                )
                ready = observation.step >= (warmup or 0)
            if ready and trial.should_prune():
                prune_path.touch()
                try:
                    exit_code = process.wait(
                        timeout=observation.pruning_timeout(evaluations.phase)
                    )
                except subprocess.TimeoutExpired:
                    kill_training()
                    raise optuna.TrialPruned() from None
                if exit_code == 143:
                    raise optuna.TrialPruned()
                # Training may already have finished, or failed independently.
                return

    try:
        while process.poll() is None:
            consume_metrics(running=True)
            time.sleep(2)
        consume_metrics(running=False)
        exit_code = process.returncode
        if exit_code == 143:
            if prune_path.exists():
                raise optuna.TrialPruned()
            raise RuntimeError(
                f"Trial pre-empted externally by cluster (SIGTERM). Exit code: {exit_code}"
            )
        if exit_code != 0:
            raise RuntimeError(f"Training failed with exit code {exit_code}")
    finally:
        if process.poll() is None:
            kill_training()
        prune_path.unlink(missing_ok=True)

    from sequifier.io.output_paths import run_manifest_path

    receipt = run_manifest_path(run_config.run)
    report = current_receipt(config.run.project_root, receipt, "train", recover=True)
    if report is None or report["status"] != "complete":
        raise ValueError(f"Missing completed training receipt for trial: {receipt}")
    trial.set_user_attr("sequifier_training_publication", report["publication"])
    phases = report["phases"]
    if not phases:
        raise ValueError("Training completed without a selected phase")
    final_report = phases[-1]
    selected_metric = final_report.get("selected_metric")
    if not config.evaluation_script_path:
        if final_report["name"] != final_phase.name:
            raise ValueError("Search plan stopped before its objective phase")
        if selected_metric is None or not math.isfinite(selected_metric):
            raise ValueError("Search requires a finite final phase selection metric")
    model_path = Path(config.run.project_root) / report["model_path"]
    evaluation_id = model_path.stem

    if inference_path := config.evaluation_inference_path:
        subprocess.run(
            _trial_inference_command(inference_path, model_path),
            check=True,
            env={**os.environ, SEARCH_CONFIG_ENV: search} if search else None,
        )

    if config.evaluation_script_path and config.evaluation_metrics:
        eval_script_path = config.evaluation_script_path
        cmd = [sys.executable, eval_script_path, evaluation_id]

        eval_json_path = Path(
            config.run.project_root, "outputs", "evaluations", f"{evaluation_id}.json"
        )
        with capture_outputs(config.run.project_root, search, [eval_json_path]):
            eval_process = subprocess.run(
                cmd, capture_output=True, text=True, cwd=config.run.project_root
            )

        if eval_process.returncode != 0:
            raise RuntimeError(
                f"Evaluation script failed (exit code {eval_process.returncode}):\n{eval_process.stderr}"
            )

        if not os.path.exists(eval_json_path):
            raise FileNotFoundError(
                f"Evaluation JSON not found at expected path: {eval_json_path}"
            )

        return _read_evaluation_metrics(eval_json_path, config.evaluation_metrics)

    return selected_metric


def _read_evaluation_metrics(path: Path, names: list[str]) -> float | tuple[float, ...]:
    with path.open() as file:
        results = json.load(file)
    if missing := set(names) - results.keys():
        raise InputError(
            f"Missing evaluation metrics in {path}: {brief(sorted(missing))}. "
            f"Available ({len(results)}): {brief(results) or 'none'}"
        )
    if extra := results.keys() - set(names):
        warnings.warn(
            "Some metrics output by the script are not used in hyperparameter "
            f"optimization: {brief(sorted(extra))}"
        )

    scores = []
    for name in names:
        value = results[name]
        score = float(value) if value is not None else math.nan
        if not math.isfinite(score):
            raise InputError(
                f"Evaluation metric {name!r} in {path} must be finite, got {value!r}"
            )
        scores.append(score)
    return scores[0] if len(scores) == 1 else tuple(scores)


@beartype
def _parameter_signature(params: dict[str, Any]) -> str:
    """Return a stable identity for one fully sampled Optuna parameter set."""
    return json.dumps(
        params,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


@beartype
def _trained_parameter_signatures(study: optuna.Study) -> dict[str, int]:
    """Map trained parameter sets to the first trial that used each set."""
    signatures: dict[str, int] = {}
    for trial in study.get_trials(deepcopy=False, states=_TRAINED_STATES):
        signatures.setdefault(_parameter_signature(trial.params), trial.number)
    return signatures


@beartype
def _trial_counts(study: optuna.Study) -> tuple[int, int]:
    """Return the consumed trial budget and the next free run index."""
    trained = next_run = 0
    for trial in study.get_trials(deepcopy=False):
        if (
            trial.state == TrialState.WAITING
            or _DUPLICATE_OF_USER_ATTR in trial.user_attrs
        ):
            continue
        # A failed or interrupted evaluation can leave a published model and YAML.
        next_run += 1
        if trial.state in _TRAINED_STATES:
            trained += 1
    return trained, next_run


class _ResumedGridSampler(optuna.samplers.BaseSampler):
    """Let Optuna explore only the grid points still missing a result."""

    def __init__(self, study):
        # BruteForceSampler considers failed attempts visited and can stop
        # early on interrupted ones. Keep those attempts in the real study
        # for run numbering, pruning and artifact history.
        self.visited = optuna.create_study(
            directions=study.directions, sampler=study.sampler
        )
        self.visited.add_trials(
            study.get_trials(deepcopy=False, states=_TRAINED_STATES)
        )
        # BruteForceSampler looks up and excludes the active trial by number.
        # Reserve one running slot for sequential proposals in this filtered
        # study. Finished results are appended separately by record_result.
        self.active_number = self.visited.ask().number

    def infer_relative_search_space(self, study, trial):
        return {}

    def sample_relative(self, study, trial, search_space):
        return {}

    def sample_independent(self, study, trial, param_name, param_distribution):
        proposal = copy(trial)
        proposal.number = self.active_number
        return self.visited.sampler.sample_independent(
            self.visited, proposal, param_name, param_distribution
        )

    def record_result(self, study, trial):
        if trial.state in _TRAINED_STATES:
            self.visited.add_trial(trial)


@beartype
def _optimize_grid(study: optuna.Study, config: Any) -> None:
    grid_size = config.trials if config.trials is not None else config.grid_size()
    visited = len(_trained_parameter_signatures(study))
    if visited >= grid_size:
        return

    _, run_index = _trial_counts(study)
    run_indices = count(run_index)
    callbacks = []
    if run_index > visited:
        resumed = _ResumedGridSampler(study)
        study.sampler = resumed
        callbacks.append(resumed.record_result)

    @beartype
    def grid_objective(trial: optuna.Trial):
        return objective(trial, next(run_indices), config)

    study.optimize(grid_objective, n_trials=grid_size - visited, callbacks=callbacks)


@beartype
def _optimize_distinct_trials(study: optuna.Study, config: Any, trials: int) -> None:
    """Train novel configurations until the study contains ``trials`` runs."""
    trained_signatures = _trained_parameter_signatures(study)
    accepted_trials, run_index = _trial_counts(study)
    consecutive_duplicates = 0

    if accepted_trials >= trials:
        logger.info(
            "Hyperparameter study already contains {} trained trials; "
            "requested total is {}.",
            accepted_trials,
            trials,
        )
        return

    # Each seeded random proposal has its own stream. Failed attempts and
    # duplicates must advance it too, even when they consume no run number.
    seeded_random = config.method == "random" and config.sampler_seed is not None
    proposal = len(study.get_trials(deepcopy=False)) if seeded_random else 0
    while accepted_trials < trials:
        if seeded_random:
            study.sampler = create_sampler(config, proposal=proposal)
            proposal += 1
        trial = study.ask()
        try:
            run_config = config.sample_trial(trial, run_index)
        except (Exception, KeyboardInterrupt):
            study.tell(trial, state=TrialState.FAIL)
            raise

        signature = _parameter_signature(trial.params)
        duplicate_of = trained_signatures.get(signature)
        if duplicate_of is not None:
            trial.set_user_attr(_DUPLICATE_OF_USER_ATTR, duplicate_of)
            study.tell(trial, state=TrialState.FAIL)
            consecutive_duplicates += 1
            logger.info(
                "Skipping duplicate hyperparameter trial {} (already trained "
                "as trial {}).",
                trial.number,
                duplicate_of,
            )
            if consecutive_duplicates >= _MAX_CONSECUTIVE_DUPLICATE_PROPOSALS:
                raise RuntimeError(
                    "Unable to sample a novel hyperparameter configuration after "
                    f"{consecutive_duplicates} consecutive duplicate proposals. "
                    "The search space may be exhausted."
                )
            continue

        consecutive_duplicates = 0
        try:
            value = objective(trial, run_index, config, run_config=run_config)
        except optuna.TrialPruned:
            study.tell(trial, state=TrialState.PRUNED)
        except (Exception, KeyboardInterrupt):
            study.tell(trial, state=TrialState.FAIL)
            raise
        else:
            study.tell(trial, value)

        trained_signatures[signature] = trial.number
        accepted_trials += 1
        run_index += 1


def _bind_study_objective(study, identity):
    from sequifier.planning.artifacts import setting_difference

    key = "sequifier_objective"
    stored = study.user_attrs.get(key)
    if stored is None:
        if study.get_trials(
            deepcopy=False,
            states=(TrialState.COMPLETE, TrialState.PRUNED, TrialState.RUNNING),
        ):
            raise ValueError(
                "The persisted study has trials without a recorded objective identity. Use a new study name."
            )
        study.set_user_attr(key, identity)
    elif diff := setting_difference(stored, identity, ordered=True):
        raise ValueError(
            f"The persisted study uses a different objective metric or evaluation source: {diff}"
        )


def study_storage_path(config):
    return (
        Path(config.run.project_root)
        / "state"
        / "optuna"
        / f"{config.run.study_name}.db"
    )


@beartype
def hyperparameter_search(config_path: str, skip_metadata: bool) -> None:
    """Load config, create Optuna study, and optimize trials."""
    config = load_hyperparameter_search_config(config_path, skip_metadata)

    root = Path(config.run.project_root)
    storage = study_storage_path(config)
    lock = storage.with_suffix(".db.lock")
    config_path = str(Path(config_path).resolve())
    token = _search_config.set(config_path)
    try:
        with capture_outputs(root, config_path, [storage], lock=file_lock(lock)):
            _run_study(config, str(storage))
    finally:
        _search_config.reset(token)


def _run_study(config, storage_path):
    sampler = create_sampler(config)
    is_multivariate = (
        config.evaluation_metrics is not None and len(config.evaluation_metrics) > 1
    )

    directions = [
        "minimize" if direction == "min" else "maximize"
        for direction in (config.evaluation_metric_directions or ["min"])
    ]
    study = optuna.create_study(
        study_name=config.run.study_name,
        directions=directions,
        sampler=sampler,
        storage=f"sqlite:///{storage_path}",
        load_if_exists=True,
    )
    if [direction.name.lower() for direction in study.directions] != directions:
        raise ValueError(
            "The persisted study has different objective directions from this search"
        )

    _bind_study_objective(study, config.objective_identity)

    if config.method == "grid":
        _optimize_grid(study, config)
    else:
        if config.trials is None:
            raise ValueError("trials must be specified for hyperparameter search.")
        _optimize_distinct_trials(study, config, config.trials)

    if not study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)):
        logger.info("Study finished without a completed trial.")
        return

    if is_multivariate:
        print("\nBest trials (Pareto front):")
        for trial in study.best_trials:
            print(f"  Values: {trial.values}")
            print("  Params: ")
            for key, value in trial.params.items():
                print(f"    {key}: {value}")
    else:
        print("\nBest trial:")
        trial = study.best_trial
        print(f"  Value: {trial.value}")
        print("  Params: ")
        for key, value in trial.params.items():
            print(f"    {key}: {value}")
