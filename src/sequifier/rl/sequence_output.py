"""Publish PPO and GRPO transitions and collection diagnostics in one decision table."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from sequifier.config.naming import directory_name
from sequifier.io.atomic import atomic_path, publish_directory
from sequifier.io.output_paths import collection_directory
from sequifier.planning.ownership import output_directory
from sequifier.training.distributed_strategy import on_writer
from sequifier.trajectory.row_layout import TrajectoryRowLayout
from sequifier.trajectory.sequence_output import (
    BATCH_ROWS,
    _copy_row_groups,
    action_record,
    arrival_tables,
    trajectory_coordinates,
    write_sequence_manifest,
    write_sequence_shard,
)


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
        self.output = context.phase.collection.output
        self.phase = context.phase.name
        self.algorithm = context.phase.algorithm
        restoring = self.output is not None and bool(state)
        self.parts = list(state["sequence_parts"]) if restoring else []
        self.committed = dict(state["sequence_positions"]) if restoring else {}
        self.static_rows = dict(state.get("sequence_static", {})) if restoring else {}
        self.part_index = len(self.parts)
        self.namespace = f"{context.run_id}/{context.index}"
        if self.output:
            root = collection_directory(context.run, self.phase)
            run = directory_name(context.run_id)
            self.manifest = root / run / "manifest.json"
            self.stage = root / f".building-{run}"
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

            on_writer(self.strategy, self._restore_parts)

    def _restore_parts(self):
        output_directory(self.stage)
        prefix = {part["path"] for part in self.parts}
        for path in self.stage.iterdir():
            if path.name not in prefix:
                path.unlink()
        if not any(not (self.stage / name).exists() for name in prefix):
            return
        # A completed collection is packed in update/rank order. A checkpoint
        # addresses an exact row prefix, independent of physical row groups.
        with pq.ParquetFile(self.manifest.parent / "decisions.parquet") as source:
            batches = iter(source.iter_batches(batch_size=BATCH_ROWS))
            batch = None
            for part in self.parts:
                remaining = part["rows"]
                with atomic_path(self.stage / part["path"]) as target:
                    with pq.ParquetWriter(
                        target, source.schema_arrow, compression="zstd"
                    ) as writer:
                        while remaining:
                            if batch is None or not len(batch):
                                batch = next(batches, None)
                                if batch is None:
                                    raise ValueError(
                                        "Collection is shorter than its checkpoint prefix"
                                    )
                            count = min(remaining, len(batch))
                            writer.write_batch(batch.slice(0, count))
                            batch = batch.slice(count)
                            remaining -= count

    def checkpoint(self):
        return (
            {
                "sequence_parts": list(self.parts),
                "sequence_positions": dict(self.committed),
                **(
                    {"sequence_static": dict(self.static_rows)}
                    if self.static_rows
                    else {}
                ),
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

        destination = (
            self.stage / f"part-{self.part_index:08d}-{self.strategy.rank:04d}.parquet"
        )
        tables = arrival_tables(
            checked_rows(),
            self.layout,
            self.policy,
            _collection_type(self.algorithm, self.output),
        )
        shard, metadata = write_sequence_shard(
            destination, tables, self.policy.static_columns
        )
        shard["rows"] = sum(stop - first for _, first, stop in spans.values())
        return shard, spans, metadata

    def record(self, buffer):
        if not self.output:
            return
        try:
            write = self.ppo if self.algorithm == "ppo" else self.grpo
            packet = write(buffer) if buffer is not None else (None, {}, {})
            packet = (*packet, None)
        except Exception as error:
            if self.strategy.world_size == 1:
                raise
            packet = None, {}, {}, str(error)
        gathered = self.strategy.gather_for_writer(packet)

        def commit():
            new_parts, updates, static = [], {}, {}
            for rank, (shard, spans, metadata, error) in enumerate(gathered):
                if error is not None:
                    raise RuntimeError(f"Rollout writer rank {rank} failed: {error}")
                if shard is not None:
                    new_parts.append(shard)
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
            return len(self.parts)

        try:
            self.part_index = on_writer(self.strategy, commit)
        except Exception:
            if packet[0] is not None:
                (self.stage / packet[0]["path"]).unlink(missing_ok=True)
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

    def publish(self):
        with TemporaryDirectory(dir=self.stage.parent, prefix=".collection-") as work:
            packed = Path(work) / "result"
            packed.mkdir()
            destination = packed / "decisions.parquet"
            paths = [self.stage / part["path"] for part in self.parts]
            if not paths:
                raise ValueError("A rollout dataset requires at least one decision")
            if len(paths) == 1:
                destination.hardlink_to(paths[0])
            else:
                schema = pa.unify_schemas(
                    [pq.read_schema(path) for path in paths],
                    promote_options="permissive",
                )
                _copy_row_groups(paths, destination, schema)
            shard = {
                "path": destination.name,
                "sequences": sorted(self.committed),
                "decisions": sum(part["decisions"] for part in self.parts),
            }
            write_sequence_manifest(
                packed / "manifest.json",
                self.layout,
                self.policy.observation_columns,
                self.policy.static_columns,
                [shard],
                self.static_rows,
                {
                    "task": "policy",
                    "phase": self.phase,
                    "algorithm": self.algorithm,
                    "policy_binding": self.policy.task_binding.model_dump(mode="json"),
                },
            )
            publish_directory(packed, self.manifest.parent)
        shutil.rmtree(self.stage)
        return self.manifest
