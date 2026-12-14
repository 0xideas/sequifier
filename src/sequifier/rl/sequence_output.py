"""Capture training rollouts in immutable, ordered sequence shards."""

import json
from contextlib import contextmanager
from uuid import uuid4

import pyarrow as pa

from sequifier.config.naming import directory_name
from sequifier.io.atomic import atomic_path
from sequifier.io.output_paths import collection_directory
from sequifier.training.distributed_strategy import on_writer
from sequifier.trajectory.row_layout import TrajectoryRowLayout
from sequifier.trajectory.sequence_output import (
    action_record,
    arrival_tables,
    collection_schema,
    decision_table,
    trajectory_coordinates,
    write_sequence_manifest,
    write_sequence_shard,
)
from sequifier.trajectory.table_schema import cast_episode_table

# Accumulate small updates in memory. An oversized batch is written immediately.
PART_BYTES = 16 * 1024**2
PART_BATCHES = 1024


def _collection_type(algorithm, output):
    if not output.include_scores:
        return None
    fields = {"policy_version": pa.int64(), "scaled_reward": pa.float64()}
    if algorithm == "ppo":
        fields["collection_end"] = pa.bool_()
        scores = (
            "old_log_probability",
            "old_value",
            "entropy",
            "successor_value",
            "advantage",
            "value_target",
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


class CollectedSequences:
    def __init__(self, context, state):
        self.strategy = context.strategy
        self.policy = context.actor.config
        collection = context.phase.collection
        self.output = collection.capture
        self.pending = []
        self.pending_bytes = 0
        self.phase = context.phase.name
        self.algorithm = context.phase.algorithm
        self.parts = list(state["sequence_parts"]) if state else []
        self.committed = dict(state["sequence_positions"]) if state else {}
        self.static_rows = dict(state.get("sequence_static", {})) if state else {}
        self.namespace = f"{context.run_id}/{context.index}"

        root = collection_directory(
            context.run, self.phase, private=collection.output is None
        )
        run = directory_name(context.run_id)
        self.manifest = root / run / "manifest.json"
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

        def restore():
            for part in self.parts:
                collection_schema(self.manifest.parent, part)
            if collection.reused:
                return self.manifest.with_name(f"manifest-{uuid4().hex}.json")

        self.snapshot = on_writer(self.strategy, restore)

    def _clear_pending(self):
        """Discard any uncommitted in-memory tail."""
        self.pending.clear()
        self.pending_bytes = 0

    def _flush(self):
        # Resolve widths in memory before writing any bytes to this immutable part.
        schema = pa.unify_schemas(
            [batch.schema for batch in self.pending], promote_options="permissive"
        )
        # Concatenate the bounded Arrow chunks before encoding so each small
        # environment update does not carry its own Parquet row-group footer.
        table = pa.concat_tables(
            [cast_episode_table(batch, schema) for batch in self.pending]
        )
        path = self.manifest.with_name(f"part-{uuid4().hex}.parquet")
        part, _ = write_sequence_shard(
            path, [table], destination_scope=self._destination
        )
        part["rows"] = len(table)
        self._clear_pending()
        return part

    def seal(self):
        """Close the single-rank tail before exposing a recovery point."""
        if self.pending:
            self.parts.append(self._flush())

    def checkpoint(self):
        self.seal()
        state = {
            "sequence_parts": list(self.parts),
            "sequence_positions": dict(self.committed),
        }
        if self.static_rows:
            state["sequence_static"] = dict(self.static_rows)
        return state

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
        if self.output.include_scores:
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

        tables = arrival_tables(
            checked_rows(),
            self.layout,
            self.policy,
            _collection_type(self.algorithm, self.output),
        )
        static = {}
        parts = []
        try:
            for table in tables:
                batch = decision_table(table, self.policy.static_columns, static)
                self.pending.append(batch)
                self.pending_bytes += batch.nbytes
                if (
                    self.pending_bytes >= PART_BYTES
                    or len(self.pending) >= PART_BATCHES
                ):
                    parts.append(self._flush())
            # Rank-local tails cannot span updates without changing the order.
            if self.strategy.world_size > 1 and self.pending:
                parts.append(self._flush())
        except Exception:
            self._abort(parts)
            raise
        return parts, spans, static

    def _abort(self, parts):
        self._clear_pending()
        for part in parts:
            (self.manifest.parent / part["path"]).unlink(missing_ok=True)

    def record(self, buffer):
        try:
            write = self.ppo if self.algorithm == "ppo" else self.grpo
            packet = write(buffer) if buffer is not None else ([], {}, {})
            packet = (*packet, None)
        except Exception as error:
            if self.strategy.world_size == 1:
                raise
            packet = [], {}, {}, str(error)
        gathered = self.strategy.gather_for_writer(packet)

        def commit():
            new_parts, updates, static = [], {}, {}
            for rank, (parts, spans, metadata, error) in enumerate(gathered):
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
                for sequence, row in metadata.items():
                    if static.get(sequence, self.static_rows.get(sequence, row)) != row:
                        raise ValueError(
                            f"Static inputs changed within sequence {sequence}"
                        )
                    static[sequence] = row
            self.parts.extend(new_parts)
            self.committed.update(updates)
            self.static_rows.update(static)

        try:
            on_writer(self.strategy, commit)
        except Exception:
            self._abort(packet[0])
            raise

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
                if not self.output.include_scores:
                    yield row
                    continue
                details = {
                    "policy_version": buffer.policy_version,
                    "scaled_reward": step.reward,
                    "collection_end": i == len(buffer.decisions) - 1
                    or i in buffer.collection_ends,
                }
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
                    if not self.output.include_scores:
                        yield row
                        continue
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

    @contextmanager
    def _destination(self, path):
        with atomic_path(path, durable=True) as staged:
            yield staged
            if path == self.manifest and self.snapshot is not None:
                # A deferred consumer must continue to see these exact members
                # even after a later replay replaces the public manifest.
                with atomic_path(self.snapshot, durable=True) as link:
                    link.hardlink_to(staged)

    def publish(self):
        self.seal()
        write_sequence_manifest(
            self.manifest,
            self.layout,
            self.policy.observation_columns,
            self.policy.static_columns,
            self.parts,
            self.static_rows,
            {
                "task": "policy",
                "phase": self.phase,
                "algorithm": self.algorithm,
                "policy_binding": self.policy.task_binding.model_dump(mode="json"),
            },
            immutable=True,
            destination_scope=self._destination,
        )
        return self.manifest
