"""Publish domain-valued rollout decisions for sequence preprocessing."""

import hashlib
import json
from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from sequifier.config.column_names import INCOMING_ACTION_PRESENT
from sequifier.contract_versions import ContractVersions
from sequifier.io.action_record import action_record_layout
from sequifier.io.actions import decode_action
from sequifier.io.atomic import atomic_path
from sequifier.trajectory.row_layout import ACTION_METADATA, TrajectoryRowLayout
from sequifier.trajectory.table_schema import cast_episode_table, sequence_table

BATCH_ROWS = 1024
DestinationScope = Callable[[Path], AbstractContextManager[str | Path]]


def sequence_coordinate(identity):
    # Signed int64 is the coordinate type used by both dataset loaders.
    encoded = json.dumps(identity, sort_keys=True, allow_nan=False).encode()
    return int(hashlib.sha256(encoded).hexdigest()[:15], 16)


def action_record(encoded, policy):
    if encoded is None:
        return None
    layout = action_record_layout(policy)
    return layout.pack(
        decode_action(encoded, policy), *layout.unpack_auxiliary(encoded)
    )


def trajectory_coordinates(identity, position, group):
    return {
        "sequenceId": sequence_coordinate(identity),
        "sequenceName": identity,
        "itemPosition": position,
        "groupId": group,
    }


def trajectory_policy(trajectory):
    from sequifier.config.policy_config import ResolvedPolicyBinding

    binding = trajectory.metadata.get("policy_execution", {}).get("config")
    return ResolvedPolicyBinding.model_validate(binding) if binding else None


def trajectory_layout(trajectory, output=None, mask_column=None):
    return TrajectoryRowLayout(
        trajectory.observation_columns,
        trajectory.seed.static_inputs,
        trajectory.prediction_columns,
        mask_column=mask_column or (output.mask_column if output else None),
        aliases=output.action_columns if output else None,
    )


def trajectory_rows(trajectory, layout, policy=None, previous=None, *, scores=False):
    metadata = action_record_layout(policy) if policy else None
    seed = trajectory.seed
    coordinates = trajectory_coordinates(
        trajectory.episode_id, 0, trajectory.seed_group
    )
    initial = layout.row(
        coordinates,
        {name: seed.observations[name][-1] for name in trajectory.observation_columns},
        seed.static_inputs,
        action=previous,
        masked=seed.observation_mask[-1],
    )
    if scores:
        initial["__collection"] = None
    yield initial
    for position, arrival in enumerate(trajectory.arrivals, 1):
        action = (
            metadata.pack(
                arrival.action, arrival.action_latents, arrival.action_components
            )
            if metadata
            else arrival.action
        )
        row = layout.row(
            {**coordinates, "itemPosition": position},
            {
                name: arrival.observation[name]
                for name in trajectory.observation_columns
            },
            seed.static_inputs,
            action=action,
            reward=arrival.reward,
            terminated=arrival.terminated,
            truncated=arrival.truncated,
        )
        if scores:
            row["__collection"] = arrival.diagnostics or None
        yield row


def arrival_table(batch, layout, policy, collection_type=None):
    columns = {key: [row[key] for row in batch] for key in batch[0]}
    if not any(columns[ACTION_METADATA]) and not (
        policy
        and any(
            field.kind in {"latent", "component"}
            for field in action_record_layout(policy).fields
        )
    ):
        del columns[ACTION_METADATA]
    return sequence_table(
        columns, layout, policy=policy, collection_type=collection_type
    )


def arrival_tables(rows, layout, policy=None, collection_type=None):
    rows = iter(rows)
    while batch := list(islice(rows, BATCH_ROWS)):
        yield arrival_table(batch, layout, policy, collection_type)


def _copy_row_groups(paths, destination, schema, *, first_rows=None):
    with pq.ParquetWriter(destination, schema, compression="zstd") as writer:
        for index, path in enumerate(paths):
            with pq.ParquetFile(path) as source:
                remaining = (
                    first_rows
                    if index == 0 and first_rows is not None
                    else source.metadata.num_rows
                )
                if remaining > source.metadata.num_rows:
                    raise ValueError("Collection is shorter than its checkpoint prefix")
                for batch in source.iter_batches(batch_size=BATCH_ROWS):
                    if len(batch) > remaining:
                        batch = batch.slice(0, remaining)
                    writer.write_table(
                        cast_episode_table(pa.Table.from_batches([batch]), schema)
                    )
                    remaining -= len(batch)
                    if not remaining:
                        break


def _write_tables(staged, tables):
    """Stream ordered tables; only spool when the inferred schema actually widens."""
    with ExitStack() as stack:
        paths = [Path(staged)]
        schema = writer = scratch = None
        for table in tables:
            if writer is not None and table.schema != schema:
                unified = pa.unify_schemas(
                    [schema, table.schema], promote_options="permissive"
                )
                if unified != schema:
                    writer.close()
                    if scratch is None:
                        scratch = Path(
                            stack.enter_context(
                                TemporaryDirectory(dir=Path(staged).parent)
                            )
                        )
                        paths[0] = scratch / "0.parquet"
                        Path(staged).rename(paths[0])
                    paths.append(scratch / f"{len(paths)}.parquet")
                    schema, writer = unified, None
            if writer is None:
                if schema is None:
                    schema = table.schema
                writer = stack.enter_context(
                    pq.ParquetWriter(paths[-1], schema, compression="zstd")
                )
            writer.write_table(cast_episode_table(table, schema))
        if writer is None:
            raise ValueError("A sequence shard requires at least one observation")
        writer.close()
        if len(paths) > 1:
            _copy_row_groups(paths, staged, schema)


def write_sequence_shard(
    destination,
    tables,
    static=(),
    *,
    destination_scope: DestinationScope = atomic_path,
):
    """Write bounded batches directly to their shard and collect sequence-level fields."""
    destination = Path(destination)
    sequences = set()
    metadata = {}
    decisions = 0
    fields = ["sequenceName", "groupId", *static]

    def item_tables():
        nonlocal decisions
        for table in tables:
            positions = table["itemPosition"]
            sequences.update(table["sequenceId"].unique().to_pylist())
            decisions += sum(position > 0 for position in positions.to_pylist())
            if static:
                records = table.select(["sequenceId", *fields]).to_pylist()
                for row in records:
                    if metadata.setdefault(row["sequenceId"], row) != row:
                        raise ValueError(
                            "Sequence identity, group and static inputs must be constant"
                        )
                table = table.drop(fields)
            yield table

    with destination_scope(destination) as staged:
        _write_tables(staged, item_tables())
    return {
        "path": destination.name,
        "decisions": decisions,
        "sequences": sorted(sequences),
    }, metadata


def write_sequence_manifest(
    path,
    layout,
    observations,
    static,
    shards,
    static_rows,
    provenance,
    *,
    members_directory=None,
    destination_scope: DestinationScope = atomic_path,
):
    """Publish the manifest after all its final members have been written."""
    path = Path(path)
    directory = Path(members_directory) if members_directory else path.parent
    if not shards or not any(shard["decisions"] for shard in shards):
        raise ValueError("A rollout dataset requires at least one decision")
    if len(shards) > 1:
        paths = [directory / shard["path"] for shard in shards]
        schemas = [pq.read_schema(member) for member in paths]
        unified = pa.unify_schemas(schemas, promote_options="permissive")
        for member, schema in zip(paths, schemas, strict=True):
            if schema != unified:
                with atomic_path(member) as staged:
                    _copy_row_groups([member], staged, unified)
    members = {}
    if static and len(static_rows) == 1:
        row = next(iter(static_rows.values()))
        if (
            all(
                isinstance(value, (int, float, str, bool, type(None)))
                for value in row.values()
            )
            and len(json.dumps(row)) <= 4096
        ):
            members["static_record"] = row
    if static and "static_record" not in members:
        metadata = directory / "sequence-metadata.parquet"
        with destination_scope(metadata) as staged:
            metadata_rows = (static_rows[seq] for seq in sorted(static_rows))
            # Arrow infers a schema per batch for domain-valued static fields.
            batches = iter(lambda: list(islice(metadata_rows, BATCH_ROWS)), [])
            _write_tables(
                staged,
                (
                    sequence_table(
                        {name: [row[name] for row in batch] for name in batch[0]},
                        layout,
                    )
                    for batch in batches
                ),
            )
        members["sequence_metadata"] = {
            "path": metadata.relative_to(path.parent).as_posix()
        }
    values = {
        "format": "sequifier.sequence-data",
        "version": ContractVersions.SEQUENCE_DATA_MANIFEST,
        **layout.manifest_fields(),
        "observation_columns": list(observations),
        "static_columns": list(static),
        "episodes": len({seq for shard in shards for seq in shard["sequences"]}),
        "decisions": sum(shard["decisions"] for shard in shards),
        "provenance": provenance,
        "shards": [
            {
                **shard,
                "path": (directory / shard["path"]).relative_to(path.parent).as_posix(),
            }
            for shard in shards
        ],
        **members,
    }
    with destination_scope(path) as staged:
        Path(staged).write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


def validate_arrivals(scan, actions, observations=(), *, mask_column=None):
    """Check a complete dataset, including sequences spanning multiple parts."""
    pos = pl.col("itemPosition")
    schema = scan.collect_schema()
    for name in ("itemPosition", "sequenceId"):
        if not schema[name].is_integer():
            raise ValueError(f"{name} must contain integers")
    present = pl.col(list(actions)).is_not_null()
    complete = pl.all_horizontal(present)
    outcomes = [
        name for name in ("reward", "terminated", "truncated") if name in schema
    ]
    boundaries = [name for name in ("terminated", "truncated") if name in schema]
    invalid = ((pos > 0) | pl.any_horizontal(present)) & ~complete
    if observations:
        missing = pl.any_horizontal(pl.col(list(observations)).is_null())
        invalid |= (missing & ~pl.col(mask_column)) if mask_column else missing
    if outcomes:
        invalid |= (pos == 0) & pl.any_horizontal(pl.col(outcomes).is_not_null())
    bounds = (
        scan.group_by("sequenceId")
        .agg(
            pl.len().alias("rows"),
            pos.n_unique().alias("unique"),
            pos.min().alias("first"),
            pos.max().alias("last"),
            (invalid | pos.is_null()).any().alias("invalid"),
            *(pl.col(name).is_not_null().any().alias(name) for name in outcomes),
            (
                pos.filter(pl.any_horizontal(pl.col(boundaries).fill_null(False))).min()
                if boundaries
                else pl.lit(None)
            ).alias("boundary"),
        )
        .collect()
    )
    if (
        bounds.is_empty()
        or bounds.filter(
            pl.col("sequenceId").is_null()
            | pl.col("invalid")
            | (pl.col("rows") < 2)
            | (pl.col("unique") != pl.col("rows"))
            | (pl.col("first") != 0)
            | (pl.col("last") + 1 != pl.col("rows"))
            | (pl.col("boundary") < pl.col("last"))
        ).height
    ):
        raise ValueError(
            "Expected contiguous observation rows from zero, with complete incoming actions and a final observation"
        )
    return bounds


def publish_inference_rollout(trajectory, config):
    from sequifier.helpers import normalize_path
    from sequifier.io.inference_workspace import inference_output
    from sequifier.io.sequence import seed_metadata
    from sequifier.trajectory.importers import trajectory_seed_context

    rollout = config.rollout
    manifest = Path(normalize_path(rollout.output.manifest_path, config.project_root))
    config.validate_output_destination(str(manifest), label="sequence manifest")
    parts = manifest.with_name(manifest.name + ".parts")
    config.validate_output_destination(str(parts), label="sequence shards")
    directory = parts / uuid4().hex
    policy = trajectory_policy(trajectory)
    layout = trajectory_layout(
        trajectory,
        rollout.output,
        policy.raw_mask_column if policy and not rollout.output.mask_column else None,
    )
    context, previous = trajectory_seed_context(
        trajectory.seed, trajectory.metadata.get("policy_execution", {})
    )
    static = trajectory.seed.static_inputs
    scores = policy is not None and getattr(rollout.output, "include_scores", False)
    shard, metadata = write_sequence_shard(
        directory / "decisions.parquet",
        arrival_tables(
            trajectory_rows(trajectory, layout, policy, previous, scores=scores),
            layout,
            policy,
            pa.struct({"old_log_probability": pa.float64()}) if scores else None,
        ),
        static,
        destination_scope=inference_output,
    )
    write_sequence_manifest(
        manifest,
        layout,
        trajectory.observation_columns,
        static,
        [shard],
        metadata,
        {
            "task": config.task,
            **(
                {"policy_binding": policy.task_binding.model_dump(mode="json")}
                if policy
                else {}
            ),
            "bindings": [b.model_dump() for b in trajectory.bindings],
            "seed_origin": trajectory.metadata["seed_origin"],
            "model_path": config.model_paths[0],
            "collection_cutoff": trajectory.collection_cutoff,
            "sequence_seeds": {
                str(sequence_coordinate(trajectory.episode_id)): seed_metadata(context)
            }
            if context
            else {},
        },
        members_directory=directory,
        destination_scope=inference_output,
    )


@dataclass(frozen=True)
class ArrivalProjection:
    """Apply the same arrival fields to a complete scan or individual episodes."""

    paths: tuple[Path, ...]
    expressions: dict[str, pl.Expr]
    drop_mask: str | None

    def apply(self, rows):
        rows = rows.with_columns(**self.expressions)
        return rows.drop(self.drop_mask, strict=False) if self.drop_mask else rows

    def physical_columns(self, requested):
        columns = set(requested).difference(self.expressions)
        for expression in self.expressions.values():
            columns.update(expression.meta.root_names())
        return sorted(columns)


@contextmanager
def supervised_manifest_input(
    path,
    *,
    dependencies=None,
    mask_column=None,
    split_column=None,
    curriculum_columns=(),
    static_fields=None,
    direct=False,
    lazy=False,
):
    """Feed the verified shards to ordinary file preprocessing, including split fitting."""
    from sequifier.config.policy_train_config import SequenceSourceConfig
    from sequifier.io.preprocessing_workspace import window_data_name
    from sequifier.trajectory.sources import resolve_source
    from sequifier.trajectory.tables import observation_mask, scan_static, scan_tables

    path = Path(path).absolute()
    if dependencies is not None:
        dependencies.add(path)
    with TemporaryDirectory() as work:
        table = Path(work) / (window_data_name(path) + ".parquet")
        resolved = resolve_source(
            SequenceSourceConfig(manifest_path=str(path)),
            dependencies.project.root if dependencies is not None else path.parent,
            include_static=static_fields is None or bool(static_fields),
        )
        manifest = resolved.manifest
        assert manifest is not None
        if dependencies is not None:
            dependencies.merge(resolved.dependencies)
        scan = scan_tables(resolved.paths)
        action_fields = list(manifest["action_columns"].values())
        bounds = validate_arrivals(
            scan,
            action_fields,
            manifest["observation_columns"],
            mask_column=manifest["mask_column"],
        )
        manifest = {
            **manifest,
            "empty_outcomes": {
                name
                for name in ("reward", "terminated", "truncated")
                if name in bounds.columns and not bounds[name].any()
            },
        }
        expressions = {
            INCOMING_ACTION_PRESENT: pl.col(action_fields[0])
            .is_not_null()
            .cast(pl.Float32)
        }
        static = manifest["static_columns"]
        static_path = resolved.static_path
        if static_path is not None and static_fields is None:
            metadata = scan_static((static_path,), manifest)
            auxiliary = set(curriculum_columns) | {split_column}
            selected = [
                "sequenceName",
                "groupId",
                *(s for s in static if s in auxiliary),
            ]
            scan = scan.join(
                metadata.select("sequenceId", *selected),
                on="sequenceId",
                validate="m:1",
                maintain_order="left",
            )
        stored_mask = manifest["mask_column"]
        mask = observation_mask(scan, mask_column, recorded_column=stored_mask)
        target_mask = mask_column
        if target_mask is None and scan.select(mask.any()).collect().item():
            target_mask = stored_mask
        if target_mask:
            expressions[target_mask] = mask
        projection = ArrivalProjection(
            tuple(resolved.paths),
            expressions,
            stored_mask if target_mask != stored_mask else None,
        )
        manifest = {**manifest, "mask_column": target_mask}
        if direct:
            yield projection, manifest, static_path
            return
        projected = projection.apply(scan)
        if lazy:
            yield projected, manifest, static_path
            resolved.dependencies.revalidate()
            return
        projected.sink_parquet(table)
        resolved.dependencies.revalidate()
        yield table, manifest, static_path
