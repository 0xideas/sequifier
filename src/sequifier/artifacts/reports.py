"""Common, versioned discovery records for every training runner."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict
from torch import Tensor

from sequifier.io.atomic import write_json_atomic
from sequifier.io.output_paths import run_manifest_path
from sequifier.planning.artifacts import RECEIPT_FORMAT, ProjectFiles
from sequifier.planning.catalog import publish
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

    model_config = ConfigDict(frozen=True)

    index: int
    name: str
    algorithm: str
    handoff: str
    monitor: str | None
    direction: str | None
    selected_metric: float | None
    selected_transaction: int | None
    clocks: dict
    provenance: dict
    metrics: tuple[dict, ...] = ()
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
            provenance={**provenance, "selected_phase_index": selection.phase_index},
        )

    def report(self, checkpoint_path, report_path):
        result = self.model_dump(mode="json")
        result["provenance"].update(
            actor_path=str(checkpoint_path), report_path=str(report_path)
        )
        return {
            **result,
            "artifact_type": "sequifier_phase_report",
            "model_path": str(checkpoint_path),
            "checkpoint_path": str(checkpoint_path),
        }


def run_report(
    outputs,
    checkpoint,
    identity,
    commits,
    *,
    resume,
    completion_reason,
    source_provenance,
    additional_exports=(),
    **details,
):
    return {
        "artifact_type": "sequifier_run_manifest",
        "model_path": str(outputs.model_path),
        "checkpoint_path": str(checkpoint),
        "phases": [commit.result for commit in commits],
        "run_id": identity.run_id,
        "session_id": identity.session_id,
        "status": "complete",
        "completion_reason": completion_reason,
        "exports": [
            *(str(path) for path in additional_exports),
            str(outputs.model_path),
        ],
        "inputs": source_provenance,
        "initialization": {},
        "resume": resume.model_dump(mode="json") if resume is not None else {},
        **details,
        "format": RECEIPT_FORMAT,
        "stage": "train",
    }


def publish_selected_model(config, artifact, *, report=None, graphs=None):
    """Export the terminal checkpoint's executable model at the public destination."""
    from dataclasses import replace

    from sequifier.artifacts.model_artifact import save_model_artifact

    if report is not None:
        project = ProjectFiles(config.project_root)
        provenance = report_paths(report, project.name)
        for key in (
            "computation",
            "settings",
            "outputs",
            "input_selection",
            "publication",
        ):
            provenance.pop(key, None)
        provenance["inputs"] = sorted(project.name(path) for path in report["inputs"])
        provenance["transfer"] = report["initialization"]["transfer"]
        artifact = replace(
            artifact, metadata=replace(artifact.metadata, provenance=provenance)
        )
    if graphs:
        from sequifier.export.policy import export_policy_graphs

        export_policy_graphs(config, artifact, graphs)
    save_model_artifact(artifact, config.outputs.model_path)


def completed_run_report(config, checkpoint, run_id, commits):
    """Reuse a completed publication only for its validated recovery boundary."""
    from sequifier.planning.training import load_report, outdated_reports

    report = load_report(config, checkpoint)
    if (
        not report
        or report["run_id"] != run_id
        or report["phases"] != [c.result for c in commits]
        or report["model_path"] != str(config.outputs.model_path)
        or any(not Path(path).is_file() for path in report["exports"])
    ):
        return None
    for commit in commits:
        commit.publish_report(config.project_root)
    if outdated_reports(config, report):
        write_run_report(config, report)
    return report


def publish_run_report(report, config):
    """Publish the run manifest at its resolved destination."""
    report = dict(report)
    parent = getattr(config, "parent", config)
    selection = report.pop("input_selection", None)
    from sequifier.planning.training import publication_observations

    if not report.get("settings"):
        identity = parent._command_identity
        if identity is None:
            from sequifier.planning.artifacts import settings_snapshot
            from sequifier.planning.settings import portable_settings

            supplied = portable_settings(
                parent.model_dump(
                    mode="json",
                    exclude={
                        "run": {
                            "logging",
                            "outputs",
                            "export",
                            "recovery",
                            "retrain",
                        }
                    },
                ),
                ProjectFiles(parent.project_root),
            )
            identity = settings_snapshot({}, supplied)
        report["settings"] = identity
    report["computation"] = publication_observations(parent, report, selection)
    write_run_report(config, report)


def report_paths(report, convert):
    """Translate the public report's file bindings at its serialization boundary."""
    fields = {
        "model_path",
        "checkpoint_path",
        "actor_path",
        "report_path",
        "manifest_path",
        "weights_path",
        "sequence_manifest",
        "committed_sequence_manifest",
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
    return result


def write_run_report(config, report):
    project = ProjectFiles(config.project_root)
    record = report_paths(report, project.name)
    record["publication"] = uuid4().hex
    destination = Path(config.outputs.report_path)
    receipt = run_manifest_path(config)
    if destination != receipt:
        readable = {
            k: v
            for k, v in record.items()
            if k not in {"format", "stage", "computation"}
        }
        readable["artifact_type"] = "sequifier_training_report"
        write_json_atomic(destination, readable)
        record["computation"]["report"] = project.inventory([destination])
    else:
        record["computation"].pop("report", None)
    publish(project.root, receipt, project.path(record["model_path"]), record)
