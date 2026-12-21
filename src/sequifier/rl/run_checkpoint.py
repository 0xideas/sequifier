"""Policy recovery with artifact-backed, authoritative committed phase boundaries."""

import math
from dataclasses import dataclass, field, fields
from pathlib import Path

import torch

from sequifier.artifacts.checkpoint_envelope import (
    checkpoint_envelope,
    phase_boundary,
    recovery_payload,
    require_phase_boundary,
)
from sequifier.artifacts.model_artifact import ModelArtifact, ModelArtifactMetadata
from sequifier.artifacts.phase import CommittedPhases, PhaseArtifacts, PhaseCommit
from sequifier.artifacts.reports import PhaseResult
from sequifier.artifacts.run_checkpoint import (
    load_checkpoint_for_plan,
    select_run_checkpoint,
)
from sequifier.contract_versions import ContractVersions
from sequifier.diagnostics import InputError, field_diff
from sequifier.rl.references import validate_reference_state
from sequifier.rl.run_state import (
    ActorRepresentation,
    OptimizerContinuation,
    PhaseExecution,
    require_equal,
)
from sequifier.rl.selection import candidate_record
from sequifier.runtime.plan import new_run_id


def select_policy_checkpoint(path, config):
    selected = select_run_checkpoint(
        Path(config.resume.checkpoint_path or path), config.resume
    )
    if selected is not None:
        return load_checkpoint_for_plan(selected, config.project_root)
    return None


def validate_policy_resume(config, current, saved, payload):
    from copy import deepcopy

    from sequifier.artifacts.resume import normalize_phases, validate_budget_changes

    active = len(payload["completed"])
    extending = active == len(saved["phases"]) and active < len(current["phases"])
    if extending:
        from sequifier.artifacts.extension import prefix_settings

        current = {
            **current,
            "phases": current["phases"][:active],
            "resume_settings": prefix_settings(
                saved["resume_settings"], current["resume_settings"]
            ),
        }
    state = payload["phase_state"]
    if payload["stopped"] or (state is not None and state["stopping"]["triggered"]):
        active = None
    progress = 0
    if state is not None and active is not None and active < len(config.phases):
        algorithm = config.phases[active].algorithm
        if algorithm == "policy_imitation":
            progress = state["batch_order"]["epoch"]
        elif algorithm in {"ppo", "grpo"}:
            progress = state["env_steps" if algorithm == "ppo" else "groups"]
        else:
            progress = state["transaction"]
    validate_budget_changes(
        [p["budget"] for p in saved["phases"]],
        [p["budget"] for p in current["phases"]],
        active,
        progress,
    )
    same_command = (
        payload["command_identity"]
        and config.parent._command_identity
        and (
            payload["command_identity"]["effective"]
            == config.parent._command_identity["effective"]
        )
    )
    # The coordinator checks the parent plan for a mixed extension. Native
    # policy checkpoints predate the added supervised execution settings.
    if not same_command and not (extending and config.parent.run_mode != "policy"):
        require_equal(
            saved["resume_settings"],
            current["resume_settings"],
            "resume.plan",
            ordered=True,
        )
    for key in ("seed", "phase_offset", "initialize_from"):
        require_equal(current[key], saved[key], f"resume.plan.{key}")
    previous, requested = deepcopy(saved["phases"]), deepcopy(current["phases"])
    normalize_phases(previous)
    normalize_phases(requested)
    require_equal(previous, requested, "resume.plan.phases", ordered=True)


@dataclass
class RunCheckpoint:
    plan: dict
    representation: ActorRepresentation
    data_identity: dict
    data_contract: list
    adapter_contract: dict
    initialization: dict
    incoming_actor: dict
    random_by_rank: list[dict]
    completed: CommittedPhases
    reference_contract: dict = field(default_factory=dict)
    phase_state: dict | None = None
    continuation: OptimizerContinuation | None = None
    stopped: bool = False
    run_id: str = field(default_factory=new_run_id)
    command_identity: dict | None = None
    input_selection: dict = field(default_factory=dict)

    @property
    def phase_index(self):
        return len(self.completed)

    def incoming_binding(self, previous_commit):
        previous = self.completed[-1] if self.completed else previous_commit
        result = previous.result if previous is not None else None
        return {
            "run": self.run_id,
            "phase": result["selected_phase_index"] if result else None,
            "transaction": result["selected_transaction"] if result else None,
        }

    @property
    def next_phase_index(self):
        return self.plan["phase_offset"] + self.phase_index

    @classmethod
    def load(
        cls,
        path,
        config,
        plan,
        data_identity=None,
        *,
        run_id=None,
        previous_commit=None,
        envelope=None,
    ):
        if envelope is None:
            envelope = select_policy_checkpoint(path, config)
            if envelope is None:
                return None
        payload = recovery_payload(envelope, "policy")
        if run_id is not None and payload["run_id"] != run_id:
            if config.resume.policy == "required":
                raise ValueError("Policy recovery belongs to another run")
            return None
        try:
            saved_plan = payload["plan"]
            validate_policy_resume(config, plan, saved_plan, payload)
            completed = CommittedPhases.load(
                config.phases,
                payload["completed"],
                offset=config.phase_offset,
            )
            checkpoint = cls(
                **{
                    f.name: payload[f.name]
                    for f in fields(cls)
                    if f.name not in {"representation", "completed"}
                },
                representation=ActorRepresentation(
                    ModelArtifact.from_state_dict(envelope["model"]).model_config,
                    payload["interface"],
                ),
                completed=completed,
            )
            if data_identity is not None:
                checkpoint.validate_dependencies(data_identity)
            if len(saved_plan["phases"]) != len(checkpoint.data_contract):
                raise InputError(
                    f"Policy checkpoint has {len(saved_plan['phases'])} phases but {len(checkpoint.data_contract)} data partitions"
                )
            checkpoint.command_identity = config.parent._command_identity
            checkpoint.plan = plan
            if len(saved_plan["phases"]) < len(config.phases):
                checkpoint.stopped = False
                next_phase = config.phases[checkpoint.phase_index]
                if next_phase.optimizer_state == "continue":
                    final = payload["final_state"]
                    checkpoint.continuation = {
                        "algorithm": config.phases[
                            checkpoint.phase_index - 1
                        ].algorithm,
                        "networks": final["networks"],
                        "optimization": final["optimization"],
                        "trainable_parameters": final["trainable_parameters"],
                    }
            checkpoint.validate(config, previous_commit=previous_commit)
            require_phase_boundary(envelope, checkpoint.phase_boundary())
            return checkpoint
        except (KeyError, TypeError, AttributeError, IndexError) as exc:
            raise ValueError(f"malformed policy run checkpoint: {exc}") from exc

    def validate_dependencies(self, data_identity):
        from sequifier.planning.artifacts import require_same_inputs

        require_same_inputs(
            self.data_identity, data_identity, "Training inputs changed"
        )

    def restore_inputs(self, dependencies, adapters, data):
        """Verify original phase inputs before binding any appended phases."""
        from sequifier.artifacts.extension import prefix_items

        count = len(self.data_contract)
        if count < len(data):
            self.validate_dependencies(
                prefix_items(self.data_identity, dependencies.identity)
            )
            require_equal(
                prefix_items(self.adapter_contract, adapters),
                self.adapter_contract,
                "resume.environments",
            )
            self.data_identity = dependencies.identity
            self.input_selection = dependencies.selection()
            self.adapter_contract = adapters
        else:
            self.validate_dependencies(dependencies.identity)
            require_equal(adapters, self.adapter_contract, "resume.environments")
        require_equal(data[:count], self.data_contract, "resume.partitions")
        self.data_contract = data

    def validate(self, config, *, previous_commit=None):
        validate_finite_state(self.incoming_actor, "incoming_actor")
        for record in self.completed:
            result = PhaseResult.model_validate(record.result)
            artifacts = PhaseArtifacts.for_phase(config, result.name, self.run_id)
            if Path(record.model_path) not in (
                artifacts.handoff(result.provenance["session_id"]),
                Path(config.checkpoint_path),
            ):
                raise ValueError(f"Unexpected handoff path: {record.model_path}")
            validate_finite_state(record.result, "completed_phase")
        state = self.phase_state
        if state is None:
            return
        if self.phase_index == len(config.phases):
            raise ValueError("completed run cannot have a live phase state")
        transaction = state["transaction"]
        if (
            not isinstance(transaction, int) or isinstance(transaction, bool)
        ) or transaction < 1:
            raise ValueError(
                "phase checkpoint must follow a completed optimizer transaction"
            )
        selection = state["selection"]["best"]
        best = selection["transaction"]
        origin = selection["phase_index"]
        if best is not None and (
            (isinstance(best, int) is False)
            or best < 0
            or (isinstance(origin, int) is False)
            or not 0 <= origin <= self.next_phase_index
            or (origin == self.next_phase_index and best > transaction)
        ):
            raise ValueError(
                "checkpoint selected transaction is outside committed progress"
            )
        if (
            (selection["metric"] is None) != (selection["weights"] is None)
            or (best is None) != (selection["weights"] is None)
            or (origin is None) != (selection["weights"] is None)
        ):
            raise ValueError(
                "checkpoint best actor, metric, phase and transaction must be recorded together"
            )
        phase = config.phases[self.phase_index]
        if origin is not None and origin < self.next_phase_index:
            previous = self.completed[-1] if self.completed else previous_commit
            carried = (previous.policy_selection or {}) if previous else {}
            if phase.model_selection.scope != "compatible_phases" or any(
                selection[field] != carried.get(field)
                for field in ("phase_index", "transaction", "metric")
            ):
                raise ValueError(
                    "checkpoint best actor disagrees with the preceding phase"
                )
        validate_reference_state(
            phase,
            self,
            self.next_phase_index,
        )
        validate_finite_state(state, "phase")

    def validate_actor(self, actor):
        self.representation.validate_actor(actor, "resume.representation")
        expected = actor.network.state_dict()
        weights = {"incoming_actor": self.incoming_actor}
        if self.phase_state is not None:
            state = self.phase_state
            weights.update(
                actor=state["networks"]["actor"],
                reference=state["reference"],
                best_actor=state["selection"]["best"]["weights"],
            )
        for role, snapshot in weights.items():
            if snapshot is None:
                continue
            if snapshot.keys() != expected.keys():
                raise InputError(
                    f"Checkpoint {role} tensors disagree with the resolved model: "
                    f"{field_diff(expected, snapshot)}"
                )
            for name, tensor in expected.items():
                saved = snapshot[name]
                if saved.shape != tensor.shape or saved.dtype != tensor.dtype:
                    raise InputError(
                        f"Checkpoint {role}.{name}: expected {tuple(tensor.shape)} {tensor.dtype}, "
                        f"found {tuple(saved.shape)} {saved.dtype}"
                    )
        actor.network.load_state_dict(self.incoming_actor, strict=True)

    def phase_boundary(self):
        state = self.phase_state
        active = None
        if state is not None:
            active = {
                "index": self.next_phase_index,
                "transaction": state["transaction"],
            }
        return phase_boundary(
            self.run_id,
            selected=self.completed.selected_model,
            active=active,
        )

    def payload(self, state, random_by_rank, *, model=None):
        """Capture the run and its algorithm-owned recovery state."""
        self.random_by_rank = random_by_rank
        self.phase_state = state
        if state is not None:
            self.continuation = None
        model = model or ModelArtifact(
            ContractVersions.MODEL_ARTIFACT,
            self.representation.execution,
            state["networks"]["actor"] if state else self.incoming_actor,
            ModelArtifactMetadata(),
        )
        return checkpoint_envelope(
            "policy",
            {
                **{
                    f.name: vars(self)[f.name]
                    for f in fields(self)
                    if f.name not in {"representation", "completed"}
                },
                "interface": self.representation.interface,
                "completed": self.completed.records(),
            },
            model,
            boundary=self.phase_boundary(),
        )

    def finish_phase(
        self,
        execution: PhaseExecution,
        evaluation,
        checkpoint,
        following,
    ):
        result = execution.result
        commit = PhaseCommit.create(
            result,
            checkpoint,
            candidate_record(execution.best, evaluation, result, following),
            collection_snapshot=execution.collection.snapshot
            if execution.collection
            else None,
        )
        self.completed.append(commit)
        self.stopped = result.stop_scope == "end_plan"
        self.incoming_actor = execution.weights
        self.continuation = execution.continuation
        self.phase_state = None
        return commit


def validate_finite_state(value, field):
    """Check algorithm-owned optimizer/network trees before restoring them."""
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise ValueError(f"non-finite checkpoint tensor: {field}")
    elif isinstance(value, dict):
        for key, item in value.items():
            validate_finite_state(item, f"{field}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            validate_finite_state(item, f"{field}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite checkpoint value: {field}")
