"""Schema and atomic storage for exact-resume run checkpoints."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from sequifier.artifacts.model_artifact import ModelArtifact
from sequifier.contract_versions import ContractVersions, require_contract_version
from sequifier.io.atomic import atomic_save
from sequifier.io.output_paths import checkpoint_run_directory, phase_checkpoint_path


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


def training_plan_identity(config, *, for_resume=False, phases=None):
    """Fingerprint the resolved plan independently of how recovery was requested."""
    from sequifier.fingerprints import fingerprint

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
    # Keep the default publication location stable in existing recovery digests.
    from sequifier.io.output_paths import run_manifest_path

    if values["run"]["outputs"]["report_path"] == str(run_manifest_path(config)):
        values["run"]["outputs"]["report_path"] = str(
            (
                Path(config.project_root)
                / "outputs/training"
                / config.model_name
                / "report.json"
            ).resolve()
        )
    execution = values["run"]["execution"]
    if (
        execution.get("supervised")
        or config.run.execution.distribution_settings.strategy == "local"
    ):
        execution.pop("distribution", None)
    values["training_plan"] = (
        [phase_contract(phase) for phase in config.training_plan]
        if phases is None
        else phases
    )
    if for_resume:
        from sequifier.artifacts.resume import (
            has_folder_inputs,
            normalize_phases,
            normalize_run,
        )

        normalize_run(values, folder_inputs=has_folder_inputs(config))
        normalize_phases(values["training_plan"])
    return fingerprint(values)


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
    format_version: int
    model: ModelArtifact
    optimization: OptimizationState
    run_state: dict[str, Any]
    random_state: DistributedRandomState
    loader_state: LoaderState
    integration_state: IntegrationState
    training_config: Any
    dependencies: dict[str, dict]
    input_selection: dict = field(default_factory=dict)

    def validate(self) -> None:
        require_contract_version(
            "supervised recovery",
            self.format_version,
            ContractVersions.SUPERVISED_RECOVERY,
        )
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
                "index": state.get("phase_offset", 0) + state["phase_index"],
                "transaction": state["optimizer_step"],
            }
            if len(completed) <= state["phase_index"]
            else None
        )
        return phase_boundary(
            state["run_id"], selected=selected_model_identity(completed), active=active
        )

    def state_dict(self) -> dict[str, Any]:
        from sequifier.artifacts.checkpoint_envelope import checkpoint_envelope

        self.validate()
        recovery = {
            "format_version": self.format_version,
            "optimization": asdict(self.optimization),
            "run_state": self.run_state,
            "random_state": {"states": self.random_state.states},
            "loader_state": {"parts": self.loader_state.parts},
            "integration_state": {"values": self.integration_state.values},
            "initialization_policy_version": ContractVersions.INITIALIZATION_POLICY,
            "initialization_seed_derivation_version": ContractVersions.INITIALIZATION_SEED_DERIVATION,
            "dependencies": self.dependencies,
            "input_selection": self.input_selection,
            "command_identity": self.training_config._command_identity,
            "training_config": self.training_config.model_dump(mode="python"),
        }
        return checkpoint_envelope(
            "supervised", recovery, self.model, boundary=self.phase_boundary()
        )

    @classmethod
    def from_state_dict(cls, payload: Mapping[str, Any]) -> "RunCheckpoint":
        from sequifier.artifacts.checkpoint_envelope import (
            recovery_payload,
            require_phase_boundary,
        )

        envelope = payload
        payload = recovery_payload(envelope, "supervised")
        require_contract_version(
            "supervised recovery",
            payload.get("format_version"),
            ContractVersions.SUPERVISED_RECOVERY,
        )

        require_contract_version(
            "initialization policy",
            payload.get("initialization_policy_version"),
            ContractVersions.INITIALIZATION_POLICY,
        )
        require_contract_version(
            "initialization seed derivation",
            payload.get("initialization_seed_derivation_version"),
            ContractVersions.INITIALIZATION_SEED_DERIVATION,
        )
        model = ModelArtifact.from_state_dict(envelope["model"])
        training_config = read_training_plan(payload["training_config"])
        loader_parts = payload["loader_state"]["parts"]
        checkpoint = cls(
            format_version=payload["format_version"],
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
            input_selection=payload.get("input_selection", {}),
        )
        checkpoint.validate()
        require_phase_boundary(envelope, checkpoint.phase_boundary())
        return checkpoint


class RunCheckpointStore:
    """Own filesystem layout and atomic persistence of run checkpoints."""

    def __init__(
        self, training_config: Any, model_name: str, *, checkpoint_model_name=None
    ) -> None:
        self.latest_path = checkpoint_path(training_config)
        self.model_name = model_name
        self.project_root = training_config.project_root
        self.checkpoint_model_name = checkpoint_model_name or model_name
        self.phases = training_config.training_plan

    def path_for(
        self, suffix: str | None, phase_index: int = 0, *, phase_offset: int = 0
    ) -> Path:
        return phase_checkpoint_path(
            self.project_root, self.checkpoint_model_name, self.phases[phase_index].name
        )

    def save(self, checkpoint: RunCheckpoint, suffix: str | None) -> Path:
        destination = self.path_for(suffix, checkpoint.run_state["phase_index"])
        write_checkpoint_files(checkpoint.state_dict(), destination, self.latest_path)
        return destination

    def load(self, path: str | Path) -> RunCheckpoint:
        return load_run_checkpoint(path)


def load_run_checkpoint(path: str | Path) -> RunCheckpoint:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError("Run checkpoint payload must be a mapping.")
    return RunCheckpoint.from_state_dict(payload)


def write_checkpoint_files(payload, phase_path: Path, rolling_path: Path | None):
    """Serialize a single captured state to the phase and rolling destinations."""
    atomic_save(phase_path, payload)
    if rolling_path is not None and rolling_path != phase_path:
        atomic_save(rolling_path, payload)


def checkpoint_path(training_config: Any, *, resume=None, for_read=False) -> Path:
    if resume is None:
        resume = training_config.run.recovery.resume
    configured_path = resume.checkpoint_path if resume is not None else None
    if configured_path:
        root = Path(training_config.project_root)
        path = (root / configured_path).resolve()
        deferred = getattr(training_config, "_rollout_plan", None)
        phases = (
            deferred.ordered_phases
            if deferred is not None
            else getattr(training_config, "training_plan", ())
        )
        is_phase_checkpoint = any(
            phase_checkpoint_path(root, training_config.model_name, phase.name) == path
            for phase in phases
        )
        if for_read or (
            path.is_relative_to((root / "checkpoints").resolve())
            and not is_phase_checkpoint
        ):
            return path
    directory = checkpoint_run_directory(
        training_config.project_root, training_config.model_name
    )
    path = (directory / f"{training_config.model_name}-latest.pt").resolve()
    if directory not in path.parents:
        raise ValueError(f"rolling checkpoint escapes run directory: {path}")
    return path


@contextmanager
def training_lock(checkpoint: Path):
    """Serialize training owners sharing a checkpoint publication directory."""
    import fcntl
    import os

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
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


def load_checkpoint_for_plan(path, *, allow_damaged=False):
    """Read checkpoint metadata without copying tensor storage on modern archives."""
    from pickle import UnpicklingError
    from zipfile import is_zipfile

    try:
        return torch.load(
            path, map_location="cpu", weights_only=False, mmap=is_zipfile(path)
        )
    except (EOFError, UnpicklingError, RuntimeError, IndexError):
        if allow_damaged:
            return None
        raise


def read_resume_seed(run) -> int | None:
    """Read the saved run seed before resolving seed-dependent inputs."""
    from sequifier.artifacts.checkpoint_envelope import validate_checkpoint_envelope

    resume = run.recovery.resume
    path = select_run_checkpoint(
        checkpoint_path(run, resume=resume, for_read=True), resume
    )
    if path is None:
        return None
    import json

    from sequifier.fingerprints import file_stamp
    from sequifier.io.output_paths import run_manifest_path
    from sequifier.planning.artifacts import read_record

    try:
        manifest = (
            read_record(
                Path(run.project_root)
                / (run.outputs.report_path or run_manifest_path(run))
            )
            or {}
        )
    except (UnicodeDecodeError, json.JSONDecodeError):
        manifest = {}
    publication = manifest.get("computation", {})
    if (
        manifest.get("checkpoint_path") == str(path)
        and publication.get("checkpoint") == file_stamp(path)
        and isinstance(publication.get("seed"), int)
    ):
        return publication["seed"]
    owned = manifest.get("checkpoint_path") == str(path) and isinstance(
        publication.get("seed"), int
    )
    envelope = load_checkpoint_for_plan(
        path, allow_damaged=owned and resume.policy != "required"
    )
    if envelope is None:
        return publication["seed"]
    validate_checkpoint_envelope(envelope)
    recovery = envelope["recovery"]
    if envelope["recovery_type"] == "supervised":
        require_contract_version(
            "supervised recovery",
            recovery.get("format_version"),
            ContractVersions.SUPERVISED_RECOVERY,
        )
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
