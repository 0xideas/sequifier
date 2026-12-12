"""Publish PPO and GRPO transitions and collection diagnostics in one decision table."""

import json
import re

import pyarrow as pa
import pyarrow.parquet as pq

from sequifier.artifacts.phase import PhaseArtifacts
from sequifier.config.naming import directory_name
from sequifier.io.output_paths import collection_directory
from sequifier.training.distributed_strategy import on_writer
from sequifier.trajectory.manifest import committed_member
from sequifier.trajectory.row_layout import TrajectoryRowLayout
from sequifier.trajectory.sequence_output import (
    action_record,
    publish_sequences,
    trajectory_coordinates,
    write_parts,
)


def _collection_type(algorithm, output):
    fields = {"policy_version": pa.int64(), "scaled_reward": pa.float64()}
    if algorithm == "ppo":
        fields["collection_end"] = pa.bool_()
        scores = (
            (
                "old_log_probability",
                "old_value",
                "entropy",
                "successor_value",
                "advantage",
                "value_target",
            )
            if output.include_scores
            else ()
        )
    else:
        fields.update(
            reference_identity=pa.string(),
            group_index=pa.int64(),
            sample_index=pa.int64(),
            start_token_json=pa.string(),
            cutoff_reason=pa.string(),
        )
        scores = (
            "old_log_probability",
            "reference_log_probability",
            "score",
            "advantage",
        )
    fields.update(dict.fromkeys(scores, pa.float64()))
    return pa.struct(fields)


def _checkpoint_parts(checkpoint, project_root):
    from sequifier.artifacts.run_checkpoint import load_checkpoint_for_plan

    envelope = load_checkpoint_for_plan(checkpoint, project_root)
    if envelope["recovery_type"] == "learning":
        envelope = envelope["recovery"]["native_checkpoint"]
    if envelope is None or envelope["recovery_type"] != "policy":
        return ()
    state = envelope["recovery"]["phase_state"] or {}
    return [part["path"] for part in state.get("sequence_parts", ())]


def prune_collection_batches(config, phase, *, committed_latest=True):
    """Sweep generated batches under the training lock, after the phase commit."""
    from sequifier.artifacts.run_checkpoint import checkpoint_path

    root = collection_directory(config, phase)
    batches = root / "batches"
    if not batches.exists():
        return
    if batches != batches.resolve():
        raise ValueError(f"Unexpected symlink in collection batch directory: {batches}")
    resume = checkpoint_path(config, for_read=True)
    latest = checkpoint_path(config)
    sources = {resume, latest}
    if committed_latest:
        sources.discard(latest)
    source_parts = {
        part
        for path in sources
        if path.is_file()
        for part in _checkpoint_parts(path, config.project_root)
    }
    for directory in batches.iterdir():
        if (
            not re.fullmatch(r"[a-f0-9]{32}", directory.name)
            or directory.is_symlink()
            or not directory.is_dir()
        ):
            continue
        history = PhaseArtifacts.for_phase(config, phase, directory.name).directory
        retained = source_parts.union(
            part
            for checkpoint in history.glob("iteration-*.pt")
            for part in _checkpoint_parts(checkpoint, config.project_root)
        )
        for path in directory.glob("*.parquet"):
            if (
                re.fullmatch(r"[a-f0-9]{32}", path.stem)
                and path.relative_to(root).as_posix() not in retained
            ):
                path.unlink()
        if not any(directory.iterdir()):
            directory.rmdir()


class CollectedSequences:
    def __init__(self, context, state):
        self.strategy = context.strategy
        self.policy = context.actor.config
        self.output = context.phase.collection.output
        self.phase = context.phase.name
        self.algorithm = context.phase.algorithm
        restoring = self.output is not None and bool(state)
        self.parts = list(state["sequence_parts"]) if restoring else []
        self.committed = dict(state["sequence_positions"]) if restoring else {}
        self.namespace = f"{context.run_id}/{context.index}"
        if self.output:
            root = collection_directory(context.run, self.phase)
            self.manifest = root / "manifest.json"
            self.batch_directory = root / "batches" / directory_name(context.run_id)
            self.layout = TrajectoryRowLayout(
                self.policy.observation_columns,
                self.policy.static_columns,
                self.policy.actions,
                mask_column=self.output.mask_column or self.policy.raw_mask_column,
                aliases=self.output.action_columns,
            )
            if "__collection" in (
                *self.policy.observation_columns,
                *self.policy.static_columns,
            ):
                raise ValueError("__collection is reserved for rollout diagnostics")

            on_writer(self.strategy, self._require_parts)

    def _require_parts(self):
        directory = self.manifest.parent
        for part in self.parts:
            path = committed_member(directory, part["path"])
            try:
                pq.read_metadata(path)
            except pa.ArrowInvalid as error:
                raise ValueError(f"Invalid committed Parquet file: {path}") from error

    def checkpoint(self):
        return (
            {
                "sequence_parts": self.parts,
                "sequence_positions": self.committed,
            }
            if self.output
            else {}
        )

    def row(self, frame, action, reward, terminated, truncated, group):
        record = action_record(action, self.policy)
        return self.layout.row(
            trajectory_coordinates(
                f"{self.namespace}/{frame.episode_id}", frame.step_id, group
            ),
            dict(frame.observation),
            dict(frame.static_inputs),
            action=record,
            masked=frame.masked,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
        )

    def initial(self, frame, group):
        row = self.row(frame, frame.previous_action, None, None, None, group)
        row["__collection"] = None
        return row

    def _write(self, rows):
        spans = {}

        def checked_rows():
            for row in rows:
                sequence, name, position = (
                    row["sequenceId"],
                    row["sequenceName"],
                    row["itemPosition"],
                )
                previous_name, first, stop = spans.get(
                    sequence, (name, position, position)
                )
                if previous_name != name or stop != position:
                    raise ValueError(
                        f"Discontinuous collection for {name} at {position}"
                    )
                spans[sequence] = (name, first, position + 1)
                yield row

        parts = list(
            write_parts(
                self.manifest,
                checked_rows(),
                batch_directory=self.batch_directory,
                policy=self.policy,
                layout=self.layout,
                collection_type=_collection_type(self.algorithm, self.output),
            )
        )
        return parts, spans

    def record(self, buffer):
        if not self.output:
            return
        try:
            parts, names = [], {}
            if buffer is not None:
                write = self.ppo if self.algorithm == "ppo" else self.grpo
                parts, names = write(buffer)
            packet = parts, names, None
        except Exception as error:
            if self.strategy.world_size == 1:
                raise
            packet = [], {}, str(error)
        gathered = self.strategy.gather_for_writer(packet)

        def commit():
            new_parts = []
            updates = {}
            for rank, (parts, spans, error) in enumerate(gathered):
                if error is not None:
                    raise RuntimeError(f"Rollout writer rank {rank} failed: {error}")
                new_parts.extend(parts)
                for sequence, (name, first, stop) in spans.items():
                    expected = updates.get(
                        sequence, self.committed.get(sequence, (name, 0))
                    )
                    if expected != (name, first):
                        raise ValueError(
                            f"Collection for {name} at {first} disagrees with checkpoint {expected}"
                        )
                    updates[sequence] = (name, stop)
            self.parts.extend(new_parts)
            self.committed.update(updates)

        on_writer(self.strategy, commit)

    def ppo(self, buffer):
        def rows():
            for i, step in enumerate(buffer.decisions):
                frame = buffer.frames[step.frame]
                if frame.step_id == 0:
                    yield self.initial(frame, None)
                row = self.row(
                    buffer.frames[step.successor],
                    step.action,
                    step.raw_reward,
                    step.terminated,
                    step.truncated,
                    None,
                )
                details = {
                    "policy_version": buffer.policy_version,
                    "scaled_reward": step.reward,
                    "collection_end": i == len(buffer.decisions) - 1
                    or i in buffer.collection_ends,
                }
                if self.output.include_scores:
                    details.update(
                        old_log_probability=step.old_log_probability,
                        old_value=step.old_value,
                        entropy=step.entropy,
                        successor_value=step.successor_value,
                        advantage=buffer.advantages[i],
                        value_target=buffer.targets[i],
                    )
                row["__collection"] = details
                yield row

        return self._write(rows())

    def grpo(self, buffer):
        def rows():
            for trajectory in buffer.trajectories:
                group = f"{self.namespace}/group-{trajectory.group_index}"
                yield self.initial(trajectory.frames[0], group)
                for i, frame in enumerate(trajectory.frames[1:]):
                    last = i + 1 == len(trajectory.actions)
                    row = self.row(
                        frame,
                        trajectory.actions[i],
                        trajectory.raw_rewards[i],
                        last and trajectory.terminated,
                        last and trajectory.truncated,
                        group,
                    )
                    row["__collection"] = {
                        "policy_version": trajectory.generation,
                        "reference_identity": (
                            json.dumps(buffer.reference_identity, sort_keys=True)
                            if buffer.reference_identity is not None
                            else None
                        ),
                        "group_index": trajectory.group_index,
                        "sample_index": trajectory.sample_index,
                        "start_token_json": json.dumps(
                            trajectory.start_token, allow_nan=False, sort_keys=True
                        ),
                        "scaled_reward": trajectory.rewards[i],
                        "old_log_probability": trajectory.old_log_probabilities[i],
                        "reference_log_probability": trajectory.reference_log_probabilities[
                            i
                        ],
                        "score": trajectory.score,
                        "advantage": trajectory.advantage,
                        "cutoff_reason": trajectory.cutoff_reason if last else None,
                    }
                    yield row

        return self._write(rows())

    def publish(self):
        if not self.output or self.strategy.rank != 0:
            return {}
        return publish_sequences(
            self.manifest,
            self.parts,
            self.policy.observation_columns,
            {
                "task": "policy",
                "phase": self.phase,
                "algorithm": self.algorithm,
                "policy_binding": self.policy.task_binding.model_dump(mode="json"),
            },
            static=self.policy.static_columns,
            layout=self.layout,
            pin=True,
        )
