"""Selected models and sidecar identities at committed phase boundaries."""

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from uuid import uuid4

from sequifier.artifacts.reports import PhaseResult
from sequifier.contract_versions import ContractVersions, require_contract_version
from sequifier.fingerprints import file_checksum, fingerprint
from sequifier.io.atomic import atomic_copy, write_json_atomic


@dataclass(frozen=True)
class PhaseArtifacts:
    model: Path
    report: Path
    telemetry: Path
    commits: Path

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
            checkpoints / f"{prefix}-final.pt",
            directory("outputs/training") / f"{prefix}-report.json",
            directory("logs") / f"{prefix}-telemetry.sqlite3",
            checkpoints / f"{name}-commits",
        )

    def commit_path(self, suffix=".pt"):
        return self.commits / f"{self.model.stem}-{uuid4().hex}{suffix}"

    def describe(self):
        return {"actor_path": str(self.model), "report_path": str(self.report)}


@dataclass(frozen=True)
class PhaseCommit:
    """An immutable model and report payload published by a run checkpoint."""

    model_path: str
    model_sha256: str
    result: dict
    result_fingerprint: str
    sidecars: dict
    format_version: int = ContractVersions.PHASE_COMMIT

    @classmethod
    def stage(
        cls, artifacts, result: PhaseResult, model, *, checkpoint_path, sidecars=None
    ):
        from sequifier.artifacts.model_artifact import save_model_artifact

        path = artifacts.commit_path()
        save_model_artifact(model, path)
        report = result.report(artifacts.model, checkpoint_path)
        sidecars = {} if sidecars is None else sidecars
        return cls(
            str(path),
            file_checksum(path),
            report,
            fingerprint({"result": report, "sidecars": sidecars}),
            sidecars,
        )

    def with_result(self, result):
        return replace(
            self,
            result=result,
            result_fingerprint=fingerprint(
                {"result": result, "sidecars": self.sidecars}
            ),
        )

    def as_dict(self):
        return asdict(self)

    @classmethod
    def load(cls, values, *, checkpoint_path=None):
        require_contract_version(
            "phase commit", values.get("format_version"), ContractVersions.PHASE_COMMIT
        )
        commit = cls(**values)
        if fingerprint({"result": commit.result, "sidecars": commit.sidecars}) != (
            commit.result_fingerprint
        ):
            raise ValueError("Committed phase result changed")
        commit.verify_model()
        provenance = commit.result.get("provenance", {})
        if snapshot := provenance.get("committed_sequence_manifest"):
            from sequifier.config.policy_train_config import SequenceSourceConfig
            from sequifier.trajectory.sources import resolve_source

            verify_artifact(
                snapshot,
                provenance["committed_sequence_manifest_sha256"],
                "Committed rollout manifest changed",
            )
            resolve_source(SequenceSourceConfig(manifest_path=snapshot))
        if checkpoint_path is not None and commit.result["checkpoint_path"] != str(
            checkpoint_path
        ):
            return commit.with_result(
                {**commit.result, "checkpoint_path": str(checkpoint_path)}
            )
        return commit

    def verify_model(self):
        verify_artifact(
            self.model_path, self.model_sha256, "Committed phase model changed"
        )

    @property
    def model_identity(self):
        return {"path": self.model_path, "sha256": self.model_sha256}

    def report_result(self):
        result = dict(self.result)
        if result["algorithm"] == "supervised":
            return result
        from sequifier.rl.telemetry import TelemetryJournal

        sidecar = self.sidecars.get("telemetry")
        history = (
            TelemetryJournal.read(Path(sidecar["path"]), sidecar["position"])
            if sidecar
            else {}
        )
        result["metrics"] = history.get("metrics", [])
        if result["algorithm"] in {"ppo", "grpo"}:
            result["provenance"] = {
                **result["provenance"],
                **{
                    key: history.get(key, [])
                    for key in ("evaluations", "continuations")
                },
            }
        return result

    def publish(self):
        report = self.report_result()
        path = Path(report["model_path"])
        report_path = Path(report["provenance"]["report_path"])
        if not path.is_file() or file_checksum(path) != self.model_sha256:
            atomic_copy(self.model_path, path)
        try:
            if json.loads(report_path.read_text(encoding="utf-8")) == report:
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


def publish_phase_commits(commits: Iterable[PhaseCommit]) -> None:
    for commit in commits:
        commit.publish()


@dataclass(frozen=True)
class PhasePublication:
    """Publish once the checkpoint that owns a phase boundary is durable."""

    save_parent: Callable[[Path, PhaseCommit | None, dict], None] | None = None
    global_step_offset: int = 0
    native_resume: dict | None = None

    @property
    def standalone(self) -> bool:
        return self.save_parent is None

    def checkpoint(self, payload, path: Path, latest: Path, commit: PhaseCommit | None):
        from sequifier.artifacts.run_checkpoint import write_checkpoint_files

        if self.save_parent is None:
            write_checkpoint_files(payload, path, latest)
        else:
            self.save_parent(path, commit, payload)
        self.after_checkpoint(path, commit)

    def after_checkpoint(self, path: Path, commit: PhaseCommit | None):
        if commit is not None:
            commit.publish()

    def replay_native(self, commits: Iterable[PhaseCommit]):
        if self.standalone:
            publish_phase_commits(commits)


def verify_artifact(path, checksum, message):
    if path and file_checksum(path) != checksum:
        raise ValueError(message)
