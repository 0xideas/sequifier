"""Phase handoffs, retained recovery points and their reports."""

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from sequifier.artifacts.reports import PhaseResult
from sequifier.io.atomic import write_json_atomic


@dataclass(frozen=True)
class PhaseArtifacts:
    directory: Path
    report: Path

    @classmethod
    def for_phase(cls, config, name, run_id, *, model_name=None):
        from sequifier.config.naming import directory_name
        from sequifier.io.output_paths import checkpoint_history_directory
        from sequifier.logging_paths import model_log_directory

        owner = model_name or config.model_name
        history = checkpoint_history_directory(
            config.project_root, owner, config.study_name
        )
        folder = history / directory_name(run_id) / directory_name(name)
        logs = model_log_directory(config.project_root, owner, config.study_name)
        return cls(folder, logs.resolve() / f"{name}-report.json")

    def handoff(self, session_id):
        from sequifier.config.naming import directory_name

        return self.directory / f"handoff-{directory_name(session_id)}.pt"

    def snapshot(self, clock, position, requested):
        if position in requested:
            return self.directory / f"{clock}-{position:06d}.pt"
        return None


@dataclass(frozen=True)
class PhaseCommit:
    """The selected model is the executable payload of this phase's checkpoint."""

    result: dict
    policy_selection: dict | None = None

    @classmethod
    def create(
        cls, result: PhaseResult, checkpoint, report_path, policy_selection=None
    ):
        return cls(result.report(checkpoint, report_path), policy_selection)

    def as_dict(self):
        return asdict(self)

    @classmethod
    def load(cls, values):
        commit = cls(**values)
        PhaseResult.model_validate(commit.result)
        provenance = commit.result["provenance"]
        if snapshot := provenance.get("committed_sequence_manifest"):
            from sequifier.config.policy_train_config import SequenceSourceConfig
            from sequifier.trajectory.sources import resolve_source

            resolve_source(SequenceSourceConfig(manifest_path=snapshot))
        return commit

    @property
    def model_path(self):
        return self.result["model_path"]

    @property
    def model_identity(self):
        from sequifier.artifacts.checkpoint_envelope import selected_model_identity

        return selected_model_identity(self.result)

    def publish_report(self, project_root, *, force=False):
        from sequifier.artifacts.reports import report_paths
        from sequifier.planning.artifacts import ProjectFiles

        report = report_paths(self.result, ProjectFiles(project_root).name)
        report_path = Path(self.result["provenance"]["report_path"])
        try:
            if (
                not force
                and json.loads(report_path.read_text(encoding="utf-8")) == report
            ):
                return
        except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
            pass
        write_json_atomic(report_path, report)


class CommittedPhases(Sequence[PhaseCommit]):
    """The ordered prefix of a resolved plan made durable by a checkpoint."""

    def __init__(self, phases, offset=0):
        self._phases = phases
        self._offset = offset
        self._commits: list[PhaseCommit] = []

    def __len__(self):
        return len(self._commits)

    def __getitem__(self, index):
        return self._commits[index]

    def append(self, commit: PhaseCommit):
        position = len(self)
        if position >= len(self._phases):
            raise ValueError("Completed phases exceed the training plan")
        phase = self._phases[position]
        expected = (self._offset + position, phase.name, phase.algorithm, phase.handoff)
        actual = tuple(
            commit.result[key] for key in ("index", "name", "algorithm", "handoff")
        )
        if actual != expected:
            raise ValueError(
                f"Phase commit {actual!r} disagrees with training plan {expected!r}"
            )
        self._commits.append(commit)

    @classmethod
    def load(cls, phases, records, *, offset=0):
        completed = cls(phases, offset)
        for record in records:
            completed.append(PhaseCommit.load(record))
        return completed

    def records(self):
        return [commit.as_dict() for commit in self]

    @property
    def selected_model(self):
        return self[-1].model_identity if self else None


def publish_phase_reports(commits: Iterable[PhaseCommit], project_root) -> None:
    for commit in commits:
        commit.publish_report(project_root)


@dataclass(frozen=True)
class PhasePublication:
    """Publish once the checkpoint that owns a phase boundary is durable."""

    save_parent: Callable[[dict, PhaseCommit | None, Path | None], None] | None = None
    global_step_offset: int = 0
    native_resume: dict | None = None
    following_phase: object | None = None

    def successor(self, phases, index, outcome):
        if outcome.stop_scope == "end_plan" or outcome.completion_reason is not None:
            return None
        return phases[index + 1] if index + 1 < len(phases) else self.following_phase

    @property
    def standalone(self) -> bool:
        return self.save_parent is None

    def checkpoint(self, payload, latest, config, *, commit=None, retained=None):
        from sequifier.artifacts.run_checkpoint import write_checkpoint

        pin = Path(commit.model_path) if commit else retained
        if self.save_parent is None:
            write_checkpoint(payload, latest, config, pin=pin)
        else:
            self.save_parent(payload, commit, pin)

        if commit is not None:
            commit.publish_report(config.project_root)

    def replay_native(self, commits: Iterable[PhaseCommit], project_root):
        if self.standalone:
            publish_phase_reports(commits, project_root)
