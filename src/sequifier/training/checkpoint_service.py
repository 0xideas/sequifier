"""Exact run-checkpoint save and staged restore services."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from sequifier.artifacts.dependencies import DependencyManifest
from sequifier.artifacts.model_artifact import build_model_artifact
from sequifier.artifacts.model_export import model_execution_config
from sequifier.artifacts.phase import PhaseCommit, PhasePublication
from sequifier.artifacts.resume import (
    has_folder_inputs,
    normalize_loader_settings,
    normalize_phases,
    validate_budget_changes,
)
from sequifier.artifacts.run_checkpoint import (
    IntegrationState,
    RunCheckpoint,
    RunCheckpointStore,
    load_run_checkpoint,
    phase_contract,
)
from sequifier.contract_versions import ContractVersions
from sequifier.integration.contexts import CheckpointSaved, CheckpointSaving
from sequifier.training.loader_state import LoaderStateService


@dataclass(frozen=True)
class CheckpointRequest:
    suffix: str | None = "latest"
    identity: Any | None = None


@dataclass(frozen=True)
class LoadedRunCheckpoint:
    checkpoint: RunCheckpoint
    path: Path


class CheckpointCompatibility:
    """Validate the current schema and exact-resume runtime compatibility."""

    def validate(self, checkpoint: RunCheckpoint) -> None:
        checkpoint.validate()

    def validate_for_restore(
        self,
        checkpoint: RunCheckpoint,
        current_config: Any,
        dependencies: DependencyManifest,
    ) -> None:
        self.validate(checkpoint)
        dependencies.validate(checkpoint.dependencies)
        state = checkpoint.run_state
        active = len(state["phase_commits"])
        progress = 0
        if active == state["phase_index"]:
            progress = max(
                0, state["phase_epoch"] - int(not state["phase_epoch_complete"])
            )
            if state.get("stopping_state", {}).get("triggered"):
                active = None
        if state.get("plan_stopped"):
            active = None
        validate_budget_changes(
            [p.budget.model_dump() for p in checkpoint.training_config.training_plan],
            [p.budget.model_dump() for p in current_config.training_plan],
            active,
            progress,
        )
        callbacks = bool(checkpoint.integration_state.values)
        saved = self._resume_settings(
            checkpoint.training_config,
            model_config=checkpoint.model.model_config.values,
            callbacks=callbacks,
        )
        current = self._resume_settings(current_config, callbacks=callbacks)
        mismatches = self._mismatches(saved, current)
        if mismatches:
            raise ValueError(
                "Checkpoint model/dataset topology or training plan does not match "
                "the current run. Use model initialization for a new run. "
                + "; ".join(mismatches[:20])
            )

    @staticmethod
    def _resume_settings(
        config: Any, *, model_config: Mapping[str, Any] | None = None, callbacks=False
    ) -> dict[str, Any]:
        import copy

        execution = copy.deepcopy(dict(model_config or model_execution_config(config)))
        execution.pop("embedding_layer_names", None)

        def strip_provenance(value: Any) -> Any:
            if isinstance(value, dict):
                return {
                    key: strip_provenance(item)
                    for key, item in value.items()
                    if key
                    not in {
                        "initialization",
                        "initialization_seed",
                        "execution_schema",
                    }
                    and not (key == "output_dim" and item is None)
                }
            if isinstance(value, (list, tuple)):
                return [strip_provenance(item) for item in value]
            return value

        execution = strip_provenance(execution)
        for interface in execution.get("interfaces", {}).values():
            # The loader paths are compared with their owning dataset parts.
            interface.pop("split_paths", None)
            interface.pop("split_names", None)
        datasets = {
            name: {
                "model_interface": dataset.model_interface,
                "parts": list(dataset.parts),
                "part_inputs": {
                    name: part.model_dump(mode="python", exclude={"metadata"})
                    for name, part in dataset.parts.items()
                },
            }
            for name, dataset in config.dataset_training.items()
        }
        phases = [phase_contract(phase) for phase in config.training_plan]
        normalize_phases(phases, callbacks=callbacks)
        owned_execution = config.run.execution.model_dump(
            mode="python", exclude={"policy", "distribution"}
        )
        normalize_loader_settings(
            owned_execution, folder_inputs=has_folder_inputs(config)
        )
        for phase in phases:
            phase.pop("trainability_summary", None)
            for source in phase["sources"] + phase["evaluation_sources"]:
                source.pop("parts", None)
        return {
            "model": execution,
            "initialization_provenance": {
                "backbone": config.execution.backbone.model_dump(
                    mode="python", exclude={"architecture", "repository"}
                ),
                "interfaces": {
                    name: interface.ingestion.model_dump(mode="python")
                    for name, interface in config.interfaces.items()
                },
            },
            "owned_execution": owned_execution,
            "callback_checkpoint_interval": (
                config.run.recovery.latest_checkpoint_interval_minutes
                if callbacks
                else None
            ),
            "enforce_determinism": config.run.reproducibility.enforce_determinism,
            "normalization_by_interface": {
                name: value.model_dump(mode="python")
                for name, value in config.normalization_by_interface.items()
            },
            "seed": config.seed,
            "datasets": datasets,
            "training_plan": phases,
        }

    @classmethod
    def _mismatches(
        cls,
        saved: Any,
        current: Any,
        path: str = "",
    ) -> list[str]:
        if isinstance(saved, Mapping) and isinstance(current, Mapping):
            mismatches: list[str] = []
            for key in sorted(set(saved) | set(current), key=str):
                child_path = f"{path}.{key}" if path else str(key)
                if key not in saved:
                    mismatches.append(f"{child_path}: missing from checkpoint")
                elif key not in current:
                    mismatches.append(f"{child_path}: missing from current run")
                else:
                    mismatches.extend(
                        cls._mismatches(saved[key], current[key], child_path)
                    )
            return mismatches
        if isinstance(saved, (list, tuple)) and isinstance(current, (list, tuple)):
            if len(saved) != len(current):
                return [
                    f"{path}: checkpoint length={len(saved)}, "
                    f"current length={len(current)}"
                ]
            mismatches = []
            for index, (saved_item, current_item) in enumerate(zip(saved, current)):
                mismatches.extend(
                    cls._mismatches(
                        saved_item,
                        current_item,
                        f"{path}[{index}]",
                    )
                )
            return mismatches
        if saved != current:
            return [f"{path}: checkpoint={saved!r}, current={current!r}"]
        return []


class CheckpointService:
    def __init__(
        self,
        store: RunCheckpointStore,
        distributed: Any,
        random_state: Any,
        loader_state: LoaderStateService,
        compatibility: CheckpointCompatibility | None = None,
        publication: PhasePublication = PhasePublication(),
    ) -> None:
        self.publication = publication
        self.store = store
        self.distributed = distributed
        self.random_state = random_state
        self.loader_state = loader_state
        self.compatibility = compatibility or CheckpointCompatibility()

    def save(
        self, request: CheckpointRequest, run: Any, *, commit: PhaseCommit | None = None
    ) -> Path | None:
        path = self.store.path_for(
            request.suffix, run.state.phase_index, phase_offset=run.state.phase_offset
        )
        access = run.optimization.access(run.network)
        run.integrations.emit(
            CheckpointSaving(access=access, identity=request.identity, path=path)
        )
        model_state = self.distributed.capture_model_state(run.network)
        optimizer_state = self.distributed.capture_optimizer_state(
            run.network, run.optimization.optimizer
        )
        random_state = self.random_state.gather(self.distributed)
        loader_state = self.loader_state.state_dict(run.datasets)
        integration_state = run.integrations.checkpoint_state_dict()
        from sequifier.training.distributed_strategy import on_writer

        def publish():
            run.state.metric_positions = {
                name: writer.checkpoint_positions()
                for name, writer in run.metrics.writers.items()
            }
            checkpoint = RunCheckpoint(
                format_version=ContractVersions.SUPERVISED_RECOVERY,
                model=build_model_artifact(
                    run.network,
                    run.config,
                    state_dict=model_state,
                    provenance={
                        "run_id": run.state.run_id,
                        "session_id": run.state.session_id,
                    },
                ),
                optimization=run.optimization.state_dict(optimizer_state),
                run_state=run.state.state_dict(),
                random_state=random_state,
                loader_state=loader_state,
                integration_state=IntegrationState(values=integration_state),
                dependencies=run.dependencies.identity,
                input_selection=run.dependencies.selection(),
                training_config=run.config.model_copy(
                    update={"training_plan": list(run.plan.phases)}
                ),
            )
            self.compatibility.validate(checkpoint)
            self.publication.checkpoint(
                checkpoint.state_dict(), path, self.store.latest_path, commit
            )
            run.integrations.emit(
                CheckpointSaved(access=access, identity=request.identity, path=path)
            )
            return path

        written = on_writer(self.distributed, publish)
        return written if self.distributed.rank == 0 else None


class CheckpointRestorer:
    def __init__(self, compatibility: CheckpointCompatibility | None = None) -> None:
        self.compatibility = compatibility or CheckpointCompatibility()

    def load(self, path: Path, *, envelope=None) -> LoadedRunCheckpoint:
        checkpoint = (
            load_run_checkpoint(path)
            if envelope is None
            else RunCheckpoint.from_state_dict(envelope)
        )
        self.compatibility.validate(checkpoint)
        return LoadedRunCheckpoint(checkpoint, path)

    def validate_for_restore(
        self,
        loaded: LoadedRunCheckpoint,
        current_config: Any,
        dependencies: DependencyManifest,
    ) -> None:
        self.compatibility.validate_for_restore(
            loaded.checkpoint, current_config, dependencies
        )

    def restore_model(
        self, loaded: LoadedRunCheckpoint, network: Any, distributed: Any
    ) -> None:
        distributed.restore_model_state(
            network, loaded.checkpoint.model.model_state_dict
        )

    def restore_optimization(
        self,
        loaded: LoadedRunCheckpoint,
        optimization: Any,
        network: Any,
        distributed: Any,
    ) -> None:
        distributed.restore_optimizer_state(
            network, optimization.optimizer, loaded.checkpoint.optimization.optimizer
        )
        optimization.load_non_optimizer_state(loaded.checkpoint.optimization)

    def restore_runtime(self, loaded: LoadedRunCheckpoint, run: Any) -> None:
        if run.state.optimizer_step != loaded.checkpoint.optimization.optimizer_step:
            raise ValueError(
                "Checkpoint optimizer-step values disagree between run and "
                "optimization state."
            )
        run.optimization.optimizer_step = run.state.optimizer_step
        run.integrations.load_state_dict(loaded.checkpoint.integration_state.values)
        run.loader_state.load_state_dict(
            run.datasets,
            loaded.checkpoint.loader_state,
            resume_from_iterator_start=not run.state.phase_epoch_complete,
        )

    def restore_randomness(self, loaded: LoadedRunCheckpoint, run: Any) -> None:
        if len(loaded.checkpoint.random_state.states) != run.distributed.world_size:
            raise ValueError(
                "Checkpoint random-state world size does not match execution: "
                f"{len(loaded.checkpoint.random_state.states)} != "
                f"{run.distributed.world_size}."
            )
        state = run.random.select_for_rank(
            loaded.checkpoint.random_state, run.distributed.rank
        )
        run.random.restore(state)
