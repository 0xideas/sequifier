"""Common, versioned discovery records for every training runner."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict
from torch import Tensor

from sequifier.io.output_paths import run_manifest_path
from sequifier.planning.artifacts import TRAINING_RECEIPT_FORMAT, ProjectFiles
from sequifier.planning.catalog import publish, restore_training_manifest
from sequifier.runtime.plan import NORMAL_COMPLETION, metric_improved


@dataclass(frozen=True)
class HandoffCandidate:
    metric: float | None = None
    transaction: int | None = None
    weights: dict[str, Tensor] | None = None

    phase_index: int | None = None

    def observe(
        self,
        metric: float | None,
        transaction: int,
        direction: str,
        capture: Callable[[], dict[str, Tensor] | None],
        *,
        phase_index: int,
    ) -> "HandoffCandidate":
        if metric is not None and metric_improved(metric, self.metric, direction):
            return HandoffCandidate(float(metric), transaction, capture(), phase_index)
        return self

    def require_weights(self) -> dict[str, Tensor]:
        if self.weights is None:
            raise ValueError("Selected handoff has no model weights")
        return self.weights

    def select(
        self, phase, last: Callable[[], "HandoffCandidate"]
    ) -> "HandoffCandidate":
        """Select the best snapshot or capture the final weights on demand."""
        if phase.handoff == "last":
            return last()
        if self.metric is None or self.transaction is None:
            raise ValueError(f"{phase.name}: best handoff requires a finite evaluation")
        return self


class PhaseResult(BaseModel):
    """Selected phase outcome shared by runners, checkpoints, and reports."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int
    name: str
    algorithm: str
    handoff: str
    monitor: str | None
    direction: str | None
    selected_metric: float | None
    selected_phase_index: int | None
    selected_transaction: int | None
    clocks: dict
    provenance: dict
    model_path: str | None = None
    stop_scope: str | None
    completion_reason: str

    @classmethod
    def from_phase(
        cls,
        index,
        phase,
        monitor,
        *,
        selection: HandoffCandidate,
        clocks,
        provenance,
        stop_scope,
        completion_reason=None,
    ):
        return cls(
            index=index,
            name=phase.name,
            algorithm=phase.algorithm,
            handoff=phase.handoff,
            monitor=monitor.metric if monitor else None,
            direction=monitor.direction if monitor else None,
            stop_scope=stop_scope,
            completion_reason=completion_reason
            or ("early_stopping" if stop_scope else NORMAL_COMPLETION),
            selected_metric=selection.metric,
            selected_transaction=selection.transaction,
            clocks=clocks,
            selected_phase_index=selection.phase_index,
            provenance=provenance,
        )


def _published_phases(commits, checkpoint):
    phases = [commit.result for commit in commits]
    if checkpoint is not None:
        # A recovered terminal checkpoint can be a copy at a different path.
        # Keep the original commit intact for recovery boundary validation.
        phases[-1] = {**phases[-1], "model_path": str(checkpoint)}
    return phases


def run_report(
    outputs,
    checkpoint,
    identity,
    commits,
    *,
    resume,
    completion_reason,
    source_provenance,
    exports=None,
    **details,
):
    if commits[-1].model_path == str(outputs.model_path):
        checkpoint = None
    return {
        "artifact_type": "sequifier_run_manifest",
        "model_path": str(outputs.model_path),
        "checkpoint_path": str(checkpoint) if checkpoint is not None else None,
        "phases": _published_phases(commits, checkpoint),
        "run_id": identity.run_id,
        "session_id": identity.session_id,
        "status": "complete",
        "completion_reason": completion_reason,
        "exports": [
            str(path)
            for path in ((outputs.model_path,) if exports is None else exports)
        ],
        "inputs": source_provenance,
        "initialization": {},
        "resume": resume.model_dump(mode="json") if resume is not None else {},
        **details,
        "format": TRAINING_RECEIPT_FORMAT,
        "stage": "train",
    }


def publish_training_outputs(
    config, checkpoint, parent_revision, run_id, phase, *, selections=None
):
    from sequifier.artifacts.backbone_repository import publish_selected_backbone
    from sequifier.artifacts.checkpoint_envelope import (
        phase_boundary,
        require_phase_boundary,
        selected_model_identity,
    )
    from sequifier.artifacts.model_selection import checkpoint_exports
    from sequifier.artifacts.run_checkpoint import load_checkpoint_for_plan
    from sequifier.export.service import export_paths_by_selection, publish_exports

    if selections is None:
        envelope = load_checkpoint_for_plan(checkpoint, config.project_root)
        require_phase_boundary(
            envelope, phase_boundary(run_id, selected=selected_model_identity(phase))
        )
        selections = checkpoint_exports(envelope)
    identities, artifact_for = selections
    return {
        "exports": publish_exports(config, identities, artifact_for),
        "export_paths_by_selection": export_paths_by_selection(config, identities),
        "weight_selections": identities,
        "backbone_publication": publish_selected_backbone(
            config,
            artifact_for("selected").model_state_dict,
            parent_revision,
            run_id,
            phase,
        ),
    }


def completed_run_report(config, checkpoint, run_id, commits):
    """Reuse a completed publication only for its validated recovery boundary."""
    from sequifier.planning.training import load_report

    report = load_report(config, checkpoint)
    if (
        not report
        or report["run_id"] != run_id
        or report["checkpoint_path"] != str(checkpoint)
        or report["phases"] != _published_phases(commits, checkpoint)
        or report["model_path"] != str(config.outputs.model_path)
        or any(not Path(path).is_file() for path in report["exports"])
    ):
        return None
    manifest = run_manifest_path(config)
    if not manifest.is_file():
        restore_training_manifest(config.project_root, manifest, report["publication"])
    return report


def resolved_settings(config):
    """Numerical settings for direct calls with no authored command."""
    from sequifier.planning.artifacts import settings_snapshot
    from sequifier.planning.settings import portable_settings

    values = config.model_dump(
        mode="json",
        exclude={"run": {"logging", "outputs", "export", "recovery", "retrain"}},
    )
    return settings_snapshot(
        {}, portable_settings(values, ProjectFiles(config.project_root))
    )


def publish_run_report(report, config):
    """Publish the run manifest at its resolved destination."""
    report = dict(report)
    parent = getattr(config, "parent", config)
    selection = report.pop("input_selection", None)
    from sequifier.planning.training import publication_observations

    if not report.get("settings"):
        report["settings"] = parent._command_identity or resolved_settings(parent)
    report["computation"] = publication_observations(parent, report, selection)
    write_run_report(config, report)


def report_paths(report, convert):
    """Translate the public report's file bindings at its serialization boundary."""
    fields = {
        "model_path",
        "checkpoint_path",
        "manifest_path",
        "weights_path",
        "sequence_manifest",
        "initialize_from",
        "source_path",
        "path",
    }

    def paths(values: dict) -> dict:
        result = dict(values)
        for key, value in values.items():
            if key in fields and isinstance(value, str) and value:
                result[key] = convert(value)
            elif key in {
                "provenance",
                "initialization",
                "actor_initialization",
                "transfer",
                "backbone_publication",
                "resume",
            } and isinstance(value, dict):
                result[key] = paths(value)
            elif key == "phases" and isinstance(value, list):
                result[key] = [paths(phase) for phase in value]
        return result

    result = paths(report)
    if "exports" in report:
        result["exports"] = [convert(path) for path in report["exports"]]
    if "export_paths_by_selection" in report:
        result["export_paths_by_selection"] = {
            name: [convert(path) for path in paths]
            for name, paths in report["export_paths_by_selection"].items()
        }
    return result


def write_run_report(config, report):
    project = ProjectFiles(config.project_root)
    record = report_paths(report, project.name)
    record["publication"] = uuid4().hex
    receipt = run_manifest_path(config)
    publish(project.root, receipt, project.path(record["model_path"]), record)
