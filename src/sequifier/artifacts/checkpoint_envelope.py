"""Shared execution envelope around runner-owned exact recovery state."""

from collections.abc import Mapping

from sequifier.artifacts.model_artifact import ModelArtifact
from sequifier.contract_versions import ContractVersions, require_contract_version
from sequifier.diagnostics import InputError


def phase_boundary(run_id, *, selected=None, active=None):
    """References made authoritative by the same write as the runner state."""
    return {
        "run_id": run_id,
        "selected": selected,
        "active": active,
    }


def selected_model_identity(result):
    return {
        "path": result["model_path"],
        "phase": result["selected_phase_index"],
        "transaction": result["selected_transaction"],
    }


def checkpoint_envelope(recovery_type, recovery, model, *, boundary):
    return {
        "artifact_type": "sequifier_run_checkpoint",
        "format_version": ContractVersions.RUN_CHECKPOINT,
        "model": model.state_dict() if isinstance(model, ModelArtifact) else model,
        "recovery_type": recovery_type,
        "recovery": recovery,
        "phase_boundary": boundary,
    }


def validate_checkpoint_envelope(payload):
    if not isinstance(payload, Mapping):
        raise ValueError("Expected a Sequifier run checkpoint envelope mapping")
    if (
        payload.get("artifact_type") != "sequifier_run_checkpoint"
        or "model" not in payload
    ):
        raise ValueError("Expected a Sequifier run checkpoint envelope")
    require_contract_version(
        "run checkpoint envelope",
        payload.get("format_version"),
        ContractVersions.RUN_CHECKPOINT,
    )
    if payload.get("recovery_type") not in ("supervised", "policy", "learning"):
        raise ValueError(
            f"Unsupported checkpoint recovery kind {payload.get('recovery_type')!r}"
        )
    boundary = payload.get("phase_boundary")
    if (
        not isinstance(boundary, dict)
        or not {"run_id", "selected", "active"} <= boundary.keys()
    ):
        raise ValueError("Run checkpoint requires an active/completed phase boundary")
    recovery = payload.get("recovery")
    required = {
        "supervised": {
            "last_weights",
            "optimization",
            "run_state",
            "loader_state",
            "random_state",
            "integration_state",
            "dependencies",
            "training_config",
        },
        "policy": {
            "random_by_rank",
            "plan",
            "phase_state",
            "completed",
            "data_identity",
            "run_id",
        },
        "learning": {
            "active",
            "native_checkpoint",
            "completed",
            "dependencies",
            "deferred_dependencies",
            "resume_settings",
            "phase_budgets",
            "run_id",
        },
    }[payload["recovery_type"]]
    if not isinstance(recovery, dict) or not (
        required | {"input_selection", "command_identity"}
    ).issubset(recovery):
        raise ValueError(f"Incomplete {payload['recovery_type']} recovery state")


def recovery_payload(payload, recovery_type):
    """Validate the shared envelope before restoring runner-owned state."""
    validate_checkpoint_envelope(payload)
    if payload["recovery_type"] != recovery_type:
        raise ValueError(
            f"Checkpoint recovery kind {payload['recovery_type']!r}; expected {recovery_type!r}"
        )
    return payload["recovery"]


def require_phase_boundary(payload, expected):
    if payload.get("phase_boundary") != expected:
        from sequifier.planning.artifacts import setting_difference

        diff = setting_difference(
            payload.get("phase_boundary"), expected, "phase_boundary"
        )
        raise InputError(f"Phase boundary disagrees with checkpoint recovery: {diff}")
