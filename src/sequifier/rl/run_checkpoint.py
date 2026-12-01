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
from sequifier.artifacts.run_checkpoint import select_run_checkpoint
from sequifier.artifacts.state_dict import weight_fingerprint
from sequifier.contract_versions import ContractVersions, require_contract_version
from sequifier.io.atomic import atomic_save
from sequifier.rl.checkpoint import phase_actor_path, policy_model_artifact
from sequifier.rl.references import validate_reference_state
from sequifier.rl.run_state import (
    ActorRepresentation,
    OptimizerContinuation,
    PhaseExecution,
    require_equal,
)
from sequifier.rl.selection import stage_candidate
from sequifier.runtime.plan import new_run_id
from sequifier.runtime.random_state import capture_rng_state


def validate_policy_resume(config, current, saved, payload):
    from copy import deepcopy

    from sequifier.artifacts.resume import normalize_phases, validate_budget_changes
    from sequifier.artifacts.run_checkpoint import (
        phase_contract,
        training_plan_identity,
    )

    active = len(payload["completed"])
    state = payload["phase_state"] or {}
    if payload["stopped"] or state.get("stopping", {}).get("triggered"):
        active = None
    progress = 0
    if active is not None and active < len(config.phases):
        algorithm = config.phases[active].algorithm
        if algorithm == "policy_imitation":
            progress = state.get("batch_order", {}).get("epoch", 0)
        elif algorithm in {"ppo", "grpo"}:
            progress = state.get("env_steps" if algorithm == "ppo" else "groups", 0)
        else:
            progress = state.get("transaction", 0)
    validate_budget_changes(
        [p["budget"] for p in saved["phases"]],
        [p["budget"] for p in current["phases"]],
        active,
        progress,
    )
    same_command = payload.get("command_identity") and (
        payload["command_identity"] == config.parent._command_identity
    )
    # The planner reconciles publication-only changes separately.
    if not same_command and "resume_identity" in saved:
        require_equal(
            current["resume_identity"], saved["resume_identity"], "resume.plan"
        )
    elif not same_command and saved["resolved_run"] != current["resolved_run"]:
        # Legacy checkpoints store the local phases but only a hash of the parent.
        # Reconstruct that hash with the saved phases before relaxing their fields.
        phases = [phase_contract(p) for p in config.parent.training_plan]
        start = config.phase_offset
        if start + len(saved["phases"]) <= len(phases):
            phases[start : start + len(saved["phases"])] = saved["phases"]
        if (
            training_plan_identity(config.parent, phases=phases)
            != saved["resolved_run"]
        ):
            raise ValueError(
                "Cannot verify changes against this legacy policy plan digest. "
                "Resume with its original settings and save a new checkpoint first."
            )
    for key in ("seed", "phase_offset", "initialize_from"):
        require_equal(current[key], saved[key], f"resume.plan.{key}")
    previous, requested = deepcopy(saved["phases"]), deepcopy(current["phases"])
    normalize_phases(previous)
    normalize_phases(requested)
    require_equal(requested, previous, "resume.plan.phases")


@dataclass
class RunCheckpoint:
    plan: dict
    representation: ActorRepresentation
    data_identity: dict
    data_contract: list
    adapter_contract: dict
    initialization: dict
    incoming_actor: dict
    random: dict
    completed: CommittedPhases
    metric_positions: dict = field(default_factory=dict)
    reference_contract: dict = field(default_factory=dict)
    phase_state: dict | None = None
    continuation: OptimizerContinuation | None = None
    stopped: bool = False
    run_id: str = field(default_factory=new_run_id)
    command_identity: str | None = None
    input_selection: dict = field(default_factory=dict)

    @property
    def phase_index(self):
        return len(self.completed)

    @property
    def next_phase_index(self):
        return self.plan.get("phase_offset", 0) + self.phase_index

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
    ):
        path = select_run_checkpoint(
            Path(config.resume.checkpoint_path or path), config.resume
        )
        if path is None:
            return None
        envelope = torch.load(path, map_location="cpu", weights_only=False)
        payload = recovery_payload(envelope, "policy")
        require_contract_version(
            "policy recovery",
            payload.get("format_version"),
            ContractVersions.POLICY_RECOVERY,
        )
        if payload.get("artifact_type") != "sequifier_policy_run":
            raise ValueError("Expected a policy checkpoint recovery payload")
        if run_id is not None and payload.get("run_id") != run_id:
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
                checkpoint_path=config.checkpoint_path,
            )
            checkpoint = cls(
                **{
                    f.name: payload[f.name]
                    for f in fields(cls)
                    if f.name
                    not in {
                        "representation",
                        "completed",
                        "metric_positions",
                        "command_identity",
                        "input_selection",
                    }
                },
                command_identity=payload.get("command_identity"),
                input_selection=payload.get("input_selection", {}),
                metric_positions=payload.get("metric_positions", {}),
                representation=ActorRepresentation(
                    ModelArtifact.from_state_dict(envelope["model"]).model_config,
                    payload["interface"],
                ),
                completed=completed,
            )
            require_equal(
                checkpoint.representation.identity,
                payload["representation_fingerprint"],
                "resume.representation_fingerprint",
            )
            if data_identity is not None:
                checkpoint.validate_dependencies(config, data_identity)
            checkpoint.command_identity = config.parent._command_identity
            checkpoint.plan = plan
            checkpoint.validate(config, previous_commit=previous_commit)
            require_phase_boundary(envelope, checkpoint.phase_boundary())
            return checkpoint
        except (KeyError, TypeError, AttributeError, IndexError) as exc:
            raise ValueError(f"malformed policy run checkpoint: {exc}") from exc

    def validate_dependencies(self, config, data_identity):
        if config.actor_initialization == "history_only":
            path = str((Path(config.project_root) / config.initialize_from).resolve())
            require_equal(
                self.initialization["transfer"]["source_sha256"],
                data_identity[path],
                "resume.initialize_from.sha256",
            )
        require_equal(data_identity, self.data_identity, "resume.data")

    def validate(self, config, *, previous_commit=None):
        validate_finite_state(self.incoming_actor, "incoming_actor")
        for position, record in enumerate(self.completed):
            result = PhaseResult.model_validate(record.result)
            phase = config.phases[position]
            index = config.phase_offset + position
            path = phase_actor_path(config.outputs.phase_directory, index, phase.name)
            require_equal(
                str(path), result.provenance["actor_path"], "resume.actor_path"
            )
            require_equal(
                str(path.with_name("report.json")),
                result.provenance["report_path"],
                "resume.report_path",
            )
            require_equal(str(path), record.result["model_path"], "resume.model_path")
            if sidecar := record.sidecars.get("telemetry"):
                require_equal(
                    str(PhaseArtifacts(path).telemetry),
                    sidecar["path"],
                    "resume.telemetry.path",
                )
            validate_finite_state(record.result, "completed_phase")
        incoming_identity = weight_fingerprint(self.incoming_actor)
        require_equal(
            self.completed[-1].result["selected_weight_hash"]
            if self.completed
            else self.initialization["weight_hash"],
            incoming_identity,
            "resume.incoming_actor",
        )
        state = self.phase_state
        if state is None:
            return
        if self.phase_index == len(config.phases):
            raise ValueError("completed run cannot have a live phase state")
        require_contract_version(
            "policy phase state",
            state.get("version"),
            ContractVersions.POLICY_PHASE_STATE,
        )
        artifacts = PhaseArtifacts.for_phase(
            config.outputs.phase_directory,
            self.next_phase_index,
            config.phases[self.phase_index].name,
        )
        require_equal(
            str(artifacts.telemetry), state["telemetry_path"], "resume.telemetry.path"
        )
        if not isinstance(state["telemetry_position"], str):
            raise ValueError("phase checkpoint requires a committed telemetry position")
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
            carried = previous.sidecars.get("policy_selection", {}) if previous else {}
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
        weights = [self.incoming_actor]
        if self.phase_state is not None:
            state = self.phase_state
            weights += [
                state["networks"]["actor"],
                state["reference"],
                state["selection"]["best"]["weights"],
            ]
        for snapshot in weights:
            if snapshot is None:
                continue
            if snapshot.keys() != expected.keys() or any(
                (
                    snapshot[k].shape != v.shape
                    and not (
                        ".prediction_scales.log_scales." in k
                        and snapshot[k].ndim == 0
                        and v.shape == (1,)
                    )
                )
                or snapshot[k].dtype != v.dtype
                for k, v in expected.items()
            ):
                raise ValueError(
                    "checkpoint actor tensors disagree with the resolved model"
                )
        actor.network.load_state_dict(self.incoming_actor, strict=True)

    def phase_boundary(self):
        state = self.phase_state
        active = None
        if state is not None:
            active = {
                "index": self.next_phase_index,
                "transaction": state["transaction"],
                "sidecars": {
                    "telemetry": {
                        "path": state["telemetry_path"],
                        "position": state["telemetry_position"],
                    }
                },
            }
        return phase_boundary(
            self.run_id,
            selected=self.completed.selected_model,
            active=active,
        )

    def save(self, path, device, state=None, *, random=None):
        """Atomically commit the run and its algorithm-owned recovery state."""
        self.random = random if random is not None else capture_rng_state(device)
        self.phase_state = state
        model = ModelArtifact(
            ContractVersions.MODEL_ARTIFACT,
            self.representation.execution,
            state["networks"]["actor"] if state else self.incoming_actor,
            ModelArtifactMetadata(),
        )
        atomic_save(
            path,
            checkpoint_envelope(
                "policy",
                {
                    "artifact_type": "sequifier_policy_run",
                    "format_version": ContractVersions.POLICY_RECOVERY,
                    **{
                        f.name: vars(self)[f.name]
                        for f in fields(self)
                        if f.name not in {"representation", "completed"}
                    },
                    "interface": self.representation.interface,
                    "representation_fingerprint": self.representation.identity,
                    "completed": self.completed.records(),
                },
                model,
                boundary=self.phase_boundary(),
            ),
        )

    def finish_phase(
        self, execution: PhaseExecution, telemetry_position, evaluation, checkpoint
    ):
        actor, result = execution.actor, execution.result
        require_equal(
            result.selected_weight_hash,
            weight_fingerprint(execution.weights),
            "handoff.selected_actor",
        )
        artifacts = PhaseArtifacts(Path(result.provenance["actor_path"]))
        sidecars = {}
        if telemetry_position is not None:
            sidecars["telemetry"] = {
                "path": str(artifacts.telemetry),
                "position": telemetry_position,
            }
        candidate = stage_candidate(
            artifacts, execution.best, evaluation, result.selected_weight_hash
        )
        if candidate is not None:
            sidecars["policy_selection"] = candidate
        commit = PhaseCommit.stage(
            artifacts,
            result,
            checkpoint_path=checkpoint,
            model=policy_model_artifact(
                actor,
                metadata=result.model_dump(mode="json"),
                weights=execution.weights,
            ),
            sidecars=sidecars,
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
