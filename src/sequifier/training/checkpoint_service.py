"""Exact run-checkpoint save and staged restore services."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from sequifier.artifacts.dependencies import DependencyManifest
from sequifier.artifacts.model_artifact import (
    ModelExecutionConfig,
    build_model_artifact,
)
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
from sequifier.integration.contexts import CheckpointSaved, CheckpointSaving
from sequifier.planning.artifacts import setting_difference
from sequifier.training.distributed_strategy import on_writer
from sequifier.training.loader_state import LoaderStateService


@dataclass(frozen=True)
class LoadedRunCheckpoint:
    checkpoint: RunCheckpoint
    path: Path


def capture_supervised_weights(distributed, network):
    """Validate the assembled state before retaining it as best or last."""
    weights = distributed.capture_model_state(network)

    def validate():
        for name, value in weights.items():
            if not value.isfinite().all():
                raise ValueError(f"Non-finite supervised model tensor {name!r}")

    on_writer(distributed, validate)
    return weights


def supervised_dataset_settings(config):
    """Bindings and loader order shared by native and coordinated recovery."""
    return {
        name: {
            "model_interface": dataset.model_interface,
            "parts": list(dataset.parts),
            "part_inputs": {
                key: part.model_dump(mode="python", exclude={"metadata"})
                for key, part in dataset.parts.items()
            },
        }
        for name, dataset in config.dataset_training.items()
    }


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
        state = checkpoint.run_state
        active = len(state["phase_commits"])
        previous = checkpoint.training_config
        extending = active == len(previous.training_plan) and active < len(
            current_config.training_plan
        )
        dependencies.validate(checkpoint.dependencies, extending=extending)
        if extending:
            from sequifier.artifacts.extension import prefix_config

            current_config = prefix_config(
                current_config,
                active,
                previous.dataset_training,
                inherited=bool(state["phase_offset"]),
            )
        progress = 0
        if active == state["phase_index"]:
            progress = max(
                0, state["phase_epoch"] - int(not state["phase_epoch_complete"])
            )
            if state["stopping_state"].get("triggered"):
                active = None
        if state["plan_stopped"]:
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
        if mismatch := setting_difference(saved, current, ""):
            raise ValueError(
                "Checkpoint model/dataset topology or training plan does not match "
                "the current run. Use model initialization for a new run. " + mismatch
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
            # A proportional cursor is an offset into the ordered parts of a view.
            # Keep those bindings in the contract even across epoch boundaries.
            sources = phase["evaluation_sources"]
            if phase["selection"] != "proportional":
                sources = phase["sources"] + sources
            for source in sources:
                source.pop("parts", None)
        return {
            "model": ModelExecutionConfig(execution).contract(),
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
            "enforce_determinism": config.run.reproducibility.enforce_determinism,
            "normalization_by_interface": {
                name: value.model_dump(mode="python")
                for name, value in config.normalization_by_interface.items()
            },
            "seed": config.seed,
            "datasets": supervised_dataset_settings(config),
            "training_plan": phases,
        }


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
        self.publication_path = store.latest_path
        self.final_models = None
        self.distributed = distributed
        self.random_state = random_state
        self.loader_state = loader_state
        self.compatibility = compatibility or CheckpointCompatibility()

    def save(
        self,
        run: Any,
        identity=None,
        *,
        commit: PhaseCommit | None = None,
        retained: Path | None = None,
    ) -> Path | None:
        path = retained or (
            Path(commit.model_path) if commit else self.store.latest_path
        )
        from sequifier.artifacts.model_selection import model_selections
        from sequifier.artifacts.reports import HandoffCandidate

        def model(weights):
            return build_model_artifact(
                run.network,
                run.config,
                state_dict=weights,
                provenance={
                    "run_id": run.state.run_id,
                    "session_id": run.state.session_id,
                },
            )

        if commit and path == Path(run.config.outputs.model_path):
            # A portable-only finish has no optimizer capture or checkpoint events.
            last = capture_supervised_weights(self.distributed, run.network)

            def finish():
                best = run.state.selection
                candidate = HandoffCandidate(
                    phase_index=commit.result["index"],
                    transaction=run.state.optimizer_step,
                    weights=last,
                )
                selected = best if commit.result["handoff"] == "best" else candidate
                self.final_models = model_selections(
                    model(selected.require_weights()).state_dict(),
                    commit.model_identity,
                    candidate,
                    best,
                )
                if self.publication.publish_models is not None:
                    self.publication.publish_models(commit, self.final_models)

            on_writer(self.distributed, finish)
            return None

        access = run.optimization.access(run.network)
        run.integrations.emit(
            CheckpointSaving(access=access, identity=identity, path=path)
        )
        model_state = capture_supervised_weights(self.distributed, run.network)
        optimizer_state = self.distributed.capture_optimizer_state(
            run.network, run.optimization.optimizer
        )
        random_state = self.random_state.gather(self.distributed)
        loader_state = self.loader_state.state_dict(run.datasets)
        integration_state = run.integrations.checkpoint_state_dict()

        def publish():
            checkpoint = RunCheckpoint(
                model=model(model_state),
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
                checkpoint.state_dict(),
                self.store.latest_path,
                run.config,
                commit=commit,
                retained=retained,
            )
            run.integrations.emit(
                CheckpointSaved(access=access, identity=identity, path=path)
            )
            return path

        written = on_writer(self.distributed, publish)
        # A resumed run publishes from the selected input until a new save.
        self.publication_path = self.store.latest_path
        return written if self.distributed.rank == 0 else None


class CheckpointRestorer:
    def __init__(self, compatibility: CheckpointCompatibility | None = None) -> None:
        self.compatibility = compatibility or CheckpointCompatibility()

    def load(self, path: Path, project_root, *, envelope=None) -> LoadedRunCheckpoint:
        checkpoint = (
            load_run_checkpoint(path, project_root)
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
        loader_state = loaded.checkpoint.loader_state
        if len(loaded.checkpoint.training_config.training_plan) < len(run.plan.phases):
            # Keep fresh loaders for new parts, including in existing datasets.
            initial = run.loader_state.state_dict(run.datasets)
            for name, parts in loader_state.parts.items():
                initial.parts[name].update(parts)
            loader_state = initial
        run.loader_state.load_state_dict(
            run.datasets,
            loader_state,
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
