"""Selected models and sidecar identities at committed phase boundaries."""

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from sequifier.artifacts.reports import PhaseResult
from sequifier.io.atomic import write_json_atomic


@dataclass(frozen=True)
class PhaseArtifacts:
    project_root: Path
    model: Path
    report: Path
    best_weights: Path

    @classmethod
    def for_phase(cls, config, name, *, model_name=None):
        from sequifier.logging_paths import artifact_directory

        owner = model_name or config.model_name

        def directory(category):
            return artifact_directory(
                config.project_root, category, config.study_name, owner
            ).resolve()

        checkpoints = directory("checkpoints")
        prefix = f"{owner}-{name}"
        return cls(
            Path(config.project_root),
            checkpoints / f"{prefix}-final.pt",
            directory("logs") / f"{name}-report.json",
            checkpoints / f"{name}-commits" / f"{prefix}-final-best.pt",
        )

    def describe(self):
        return {"actor_path": str(self.model), "report_path": str(self.report)}


@dataclass(frozen=True)
class PhaseCommit:
    """Selected model path and report data for a completed phase."""

    result: dict
    sidecars: dict

    @classmethod
    def save_model(
        cls, artifacts, result: PhaseResult, model, *, checkpoint_path, sidecars=None
    ):
        from sequifier.artifacts.model_artifact import save_model_artifact

        save_model_artifact(model, artifacts.model)
        report = result.report(artifacts.model, checkpoint_path)
        sidecars = {} if sidecars is None else sidecars
        return cls(report, sidecars)

    def with_result(self, result):
        return replace(self, result=result)

    def as_dict(self):
        return asdict(self)

    @classmethod
    def load(cls, values, *, checkpoint_path=None):
        commit = cls(**values)
        PhaseResult.model_validate(commit.result)
        provenance = commit.result.get("provenance", {})
        if snapshot := provenance.get("committed_sequence_manifest"):
            from sequifier.config.policy_train_config import SequenceSourceConfig
            from sequifier.trajectory.sources import resolve_source

            resolve_source(SequenceSourceConfig(manifest_path=snapshot))
        if checkpoint_path is not None and commit.result["checkpoint_path"] != str(
            checkpoint_path
        ):
            return commit.with_result(
                {**commit.result, "checkpoint_path": str(checkpoint_path)}
            )
        return commit

    @property
    def model_path(self):
        return self.result["model_path"]

    def verify_model(self):
        if not Path(self.model_path).is_file():
            raise FileNotFoundError(f"Missing selected phase model: {self.model_path}")

    @property
    def model_identity(self):
        return {
            "path": self.model_path,
            "phase": self.result["index"],
            "transaction": self.result["selected_transaction"],
        }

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
    def load(cls, phases, records, *, offset=0, checkpoint_path=None):
        completed = cls(phases, offset)
        for record in records:
            completed.append(PhaseCommit.load(record, checkpoint_path=checkpoint_path))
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

    save_parent: Callable[[Path, PhaseCommit | None, dict], None] | None = None
    global_step_offset: int = 0
    native_resume: dict | None = None

    @property
    def standalone(self) -> bool:
        return self.save_parent is None

    def checkpoint(
        self,
        payload,
        path: Path,
        latest: Path,
        commit: PhaseCommit | None,
        project_root,
    ):
        from sequifier.artifacts.run_checkpoint import write_checkpoint_files

        if self.save_parent is None:
            write_checkpoint_files(payload, path, latest, project_root)
        else:
            self.save_parent(path, commit, payload)

        if commit is not None:
            commit.publish_report(project_root)

    def replay_native(self, commits: Iterable[PhaseCommit], project_root):
        if self.standalone:
            publish_phase_reports(commits, project_root)
