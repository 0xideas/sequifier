"""Schema and atomic storage for exact-resume run checkpoints."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from sequifier.artifacts.checkpoint_paths import checkpoint_paths
from sequifier.artifacts.model_artifact import ModelArtifact
from sequifier.artifacts.resume import has_folder_inputs, normalize_run
from sequifier.io.atomic import atomic_path
from sequifier.io.output_paths import checkpoint_run_directory


def read_training_plan(saved: dict):
    """Validate persisted storage versions before loading the resolved training plan."""
    from sequifier.artifacts.model_config import validate_interface_storage_versions
    from sequifier.config.metadata import validate_persisted_metadata_versions
    from sequifier.config.train_config import ResolvedSequifierConfig

    execution = saved["execution"]
    interfaces = execution["interfaces"]
    for name, storage in execution["interface_storage"].items():
        validate_interface_storage_versions(storage, interfaces[name]["depth_layouts"])
    for dataset in saved["dataset_training"].values():
        if (storage := dataset.get("storage")) is not None:
            interface = interfaces[dataset["model_interface"]]
            validate_interface_storage_versions(storage, interface["depth_layouts"])
        for part in dataset["parts"].values():
            validate_persisted_metadata_versions(part["metadata"])
    return ResolvedSequifierConfig.model_validate(saved)


def phase_contract(phase):
    values = phase.model_dump(mode="json", exclude={"optimization"})
    if "collection" in values and values["collection"].get("output") is None:
        values["collection"].pop("output", None)
    return {
        **values,
        "optimization": {
            name: role.compatibility_settings()
            for name, role in phase.optimization.items()
        },
    }


def training_resume_settings(config):
    """Collect the settings needed to reproduce the next optimizer update."""

    values = config.model_dump(
        mode="json",
        exclude={
            "run": {
                "retrain": True,
                "recovery": {"resume"},
                "execution": {"policy"},  # Policy compilation is runtime-only.
            },
            "training_plan": True,
        },
    )
    execution = values["run"]["execution"]
    if (
        execution.get("supervised")
        or config.run.execution.distribution_settings.strategy == "local"
    ):
        execution.pop("distribution", None)
    normalize_run(values, folder_inputs=has_folder_inputs(config))
    return values


@dataclass(frozen=True)
class OptimizationState:
    optimizer: dict[str, Any]
    scheduler: dict[str, Any]
    scaler: dict[str, Any]
    optimizer_step: int
    skip_next_scheduler_step: bool


@dataclass(frozen=True)
class DistributedRandomState:
    states: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class LoaderState:
    parts: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class IntegrationState:
    values: dict[str, Any]


@dataclass(frozen=True)
class RunCheckpoint:
    model: ModelArtifact
    optimization: OptimizationState
    run_state: dict[str, Any]
    random_state: DistributedRandomState
    loader_state: LoaderState
    integration_state: IntegrationState
    training_config: Any
    dependencies: dict[str, dict]
    input_selection: dict

    def validate(self) -> None:
        self.model.validate()

    def phase_boundary(self):
        from sequifier.artifacts.checkpoint_envelope import (
            phase_boundary,
            selected_model_identity,
        )

        state = self.run_state
        completed = state["phase_commits"]
        active = (
            {
                "index": state["phase_offset"] + state["phase_index"],
                "transaction": state["optimizer_step"],
            }
            if len(completed) <= state["phase_index"]
            else None
        )
        return phase_boundary(
            state["run_id"],
            selected=selected_model_identity(completed[-1]["result"])
            if completed
            else None,
            active=active,
        )

    def state_dict(self) -> dict[str, Any]:
        from sequifier.artifacts.checkpoint_envelope import checkpoint_envelope

        self.validate()
        state = self.run_state
        best = state["selection"]
        if (best["phase_index"], best["transaction"]) == (
            state["phase_offset"] + state["phase_index"],
            state["optimizer_step"],
        ):
            best = {**best, "weights": self.model.model_state_dict}
            state = {**state, "selection": best}
        recovery = {
            "last_weights": self.model.model_state_dict,
            "optimization": asdict(self.optimization),
            "run_state": state,
            "random_state": {"states": self.random_state.states},
            "loader_state": {"parts": self.loader_state.parts},
            "integration_state": {"values": self.integration_state.values},
            "dependencies": self.dependencies,
            "input_selection": self.input_selection,
            "command_identity": self.training_config._command_identity,
            "training_config": self.training_config.model_dump(mode="python"),
        }
        boundary = self.phase_boundary()
        model = self.model.state_dict()
        if (
            boundary["active"] is None
            and self.run_state["phase_commits"][-1]["result"]["handoff"] == "best"
        ):
            model["model_state_dict"] = best["weights"]
        return checkpoint_envelope("supervised", recovery, model, boundary=boundary)

    @classmethod
    def from_state_dict(cls, payload: Mapping[str, Any]) -> "RunCheckpoint":
        from sequifier.artifacts.checkpoint_envelope import (
            recovery_payload,
            require_phase_boundary,
        )

        envelope = payload
        payload = recovery_payload(envelope, "supervised")

        model = ModelArtifact.from_state_dict(
            {**envelope["model"], "model_state_dict": payload["last_weights"]}
        )
        training_config = read_training_plan(payload["training_config"])
        training_config._command_identity = payload["command_identity"]
        loader_parts = payload["loader_state"]["parts"]
        checkpoint = cls(
            model=model,
            optimization=OptimizationState(**dict(payload["optimization"])),
            run_state=dict(payload["run_state"]),
            random_state=DistributedRandomState(
                states=tuple(payload["random_state"]["states"])
            ),
            loader_state=LoaderState(parts=dict(loader_parts)),
            integration_state=IntegrationState(
                values=dict(payload["integration_state"]["values"])
            ),
            training_config=training_config,
            dependencies=dict(payload["dependencies"]),
            input_selection=payload["input_selection"],
        )
        checkpoint.validate()
        require_phase_boundary(envelope, checkpoint.phase_boundary())
        return checkpoint


class RunCheckpointStore:
    """Locate the rolling checkpoint for the run that owns this trainer."""

    def __init__(self, training_config: Any, model_name: str) -> None:
        self.latest_path = checkpoint_path(training_config, model_name=model_name)
        self.model_name = model_name


def load_run_checkpoint(path: str | Path, project_root) -> RunCheckpoint:
    return RunCheckpoint.from_state_dict(load_checkpoint_for_plan(path, project_root))


def write_checkpoint(payload, latest, config, *, pin=None):
    """Pin a complete generation before advancing the rolling recovery point."""
    payload = checkpoint_paths(payload, config.project_root, loading=False)
    with atomic_path(latest, durable=True) as generation:
        torch.save(payload, generation)
        if pin is not None and pin != latest:
            if pin.is_symlink() or pin.parent.resolve() != pin.parent:
                raise ValueError(f"checkpoint destination is a symlink: {pin}")
            with atomic_path(pin, durable=True, replace=False) as staged:
                staged.hardlink_to(generation)


def checkpoint_path(
    training_config: Any, *, resume=None, for_read=False, model_name=None
) -> Path:
    if for_read and resume is None:
        resume = training_config.run.recovery.resume
    configured_path = resume.checkpoint_path if resume is not None else None
    study_name = training_config.study_name
    root = Path(training_config.project_root)
    name = model_name or training_config.model_name
    if for_read and configured_path:
        from os.path import abspath

        return Path(abspath(root / configured_path))
    directory = checkpoint_run_directory(root, name, study_name)
    path = directory / f"{name}-latest.pt"
    if path.is_symlink() or path.parent != directory:
        raise ValueError(f"rolling checkpoint escapes run directory: {path}")
    return path


@contextmanager
def training_lock(checkpoint: Path):
    """Serialize training owners sharing a checkpoint publication directory."""
    import fcntl
    import os

    from sequifier.planning.ownership import output_directory

    output_directory(checkpoint.parent)
    descriptor = os.open(checkpoint.parent, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def select_run_checkpoint(path: Path, resume) -> Path | None:
    if resume is None or resume.policy == "never":
        return None
    if path.is_file():
        return path
    if resume.policy == "required":
        raise FileNotFoundError(f"Required run checkpoint does not exist: {path}")
    return None


def load_checkpoint_for_plan(path, project_root):
    from sequifier.artifacts.checkpoint_envelope import validate_checkpoint_envelope

    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    validate_checkpoint_envelope(payload)
    return checkpoint_paths(payload, project_root, loading=True)


def read_resume_seed(run, *, identity=None) -> int | None:
    """Read the saved run seed before resolving seed-dependent inputs."""
    resume = run.recovery.resume
    path = select_run_checkpoint(
        checkpoint_path(run, resume=resume, for_read=True), resume
    )
    if path is None:
        return None
    from sequifier.artifacts.extension import extends_plan
    from sequifier.planning.artifacts import ProjectFiles
    from sequifier.planning.training import checkpoint_matches, load_report

    report = load_report(run, path)
    if report:
        publication = report["computation"]
        if checkpoint_matches(
            ProjectFiles(run.project_root), report["checkpoint_path"], publication
        ):
            return publication["seed"]
        # An interrupted append advances latest before replacing the old report.
        # Only the CLI's fresh-run path can ignore a changed checkpoint.
        if (
            identity
            and resume.policy != "required"
            and not extends_plan(report["settings"], identity)
        ):
            return None
    envelope = load_checkpoint_for_plan(path, run.project_root)
    recovery = envelope["recovery"]
    if envelope["recovery_type"] == "supervised":
        recovery = recovery["training_config"]["run"]["reproducibility"]
    elif envelope["recovery_type"] == "policy":
        recovery = recovery["plan"]
    seed = recovery.get("seed")
    if not isinstance(seed, int):
        raise ValueError(
            f"Checkpoint {path} has no valid run seed. "
            "Set run.reproducibility.seed to the original integer."
        )
    return seed
