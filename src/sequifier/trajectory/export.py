"""Atomically export canonical episodes as raw Parquet shards."""

from contextlib import nullcontext
from itertools import islice
from pathlib import Path

from sequifier.diagnostics import InputError, brief
from sequifier.io.actions import validate_episode_actions
from sequifier.io.sequence import register_sequence_name, seed_metadata
from sequifier.trajectory.importers import source_episodes
from sequifier.trajectory.row_layout import ACTION_METADATA, TrajectoryRowLayout
from sequifier.trajectory.sequence_output import (
    arrival_table,
    arrival_tables,
    write_sequence_manifest,
    write_sequence_shard,
)


def episode_rows(sequence, episode, layout, first_position):
    for offset in range(len(episode.actions) + 1):
        decision = episode.decision(offset - 1) if offset else None
        row = layout.row(
            {
                "sequenceId": sequence,
                "itemPosition": first_position + offset,
                "sequenceName": episode.episode_id,
                "groupId": episode.group_id,
            },
            episode.observation(offset),
            episode.static_inputs,
            action=decision.action if decision else episode.previous_action,
            reward=decision.reward if decision else None,
            terminated=decision.terminated if decision else None,
            truncated=decision.truncated if decision else None,
            masked=episode.observation_masks[offset],
        )
        if episode.collection is not None:
            row["__collection"] = episode.collection[offset - 1] if offset else None
        yield row


def episode_table(sequence, episode, layout, policy):
    rows = episode_rows(sequence, episode, layout, episode.first_position)
    return arrival_table(list(rows), layout, policy)


def import_sequences(config) -> Path:
    from sequifier.planning.preprocessing import reconcile

    reconcile(config, build_import, preview=False)
    return Path(config.project_root) / config.output_path / "manifest.json"


def build_import(config):
    """Commit canonical columnar episodes as raw Parquet shards."""
    destination = (Path(config.project_root) / config.output_path).absolute()
    destination.mkdir(parents=True)
    resolved_source = config.resolved_source()
    policy = config.resolved_policy(resolved_source)
    if (
        config.mask_column
        and not resolved_source.declaration.mask_column
        and not (resolved_source.manifest or {}).get("mask_column")
        and resolved_source.view is None
    ):
        from dataclasses import replace

        resolved_source = replace(
            resolved_source,
            declaration=resolved_source.declaration.model_copy(
                update={"mask_column": config.mask_column}
            ),
        )
    metadata = resolved_source.metadata
    if config.initialize_from is None and metadata is not None:
        policy = policy.model_copy(
            update={
                "context_length": max(
                    metadata.window_lengths or [metadata.window_length]
                )
            }
        )
    references = source_episodes(
        resolved_source, policy, auxiliary=config.passthrough_columns
    )
    if not references:
        raise ValueError("sequence import requires at least one episode")
    layout = TrajectoryRowLayout(
        policy.observation_columns,
        policy.static_columns,
        policy.actions,
        mask_column=config.mask_column
        or policy.raw_mask_column
        or resolved_source.declaration.mask_column
        or (resolved_source.manifest or {}).get("mask_column"),
        aliases=resolved_source.declaration.action_columns
        or (resolved_source.manifest or {}).get("action_columns"),
    )
    names = {}
    seeds = {}
    metadata = {}
    shards = []

    def tables(entries):
        for index, reference in entries:
            episode = reference.load()
            validate_episode_actions(episode, policy)
            seq = episode.sequence_id if episode.sequence_id is not None else index
            register_sequence_name(names, seq, episode.episode_id)
            # Canonical tables start at zero even when importing a later split.
            seed = seed_metadata(
                episode.context, episode_offset=episode.episode_position
            )
            if seed:
                seeds[str(seq)] = seed
            extra = [
                name
                for name in config.passthrough_columns
                if name != "__collection" or episode.collection is None
            ]
            position = 0
            auxiliary = None
            rows = episode_rows(seq, episode, layout, 0)
            for table in arrival_tables(rows, layout, policy):
                if extra:
                    if auxiliary is None:
                        reserved = (
                            set(table.column_names)
                            | {ACTION_METADATA}
                            | set(policy.actions)
                            | set(policy.feedback)
                        )
                        if overlap := reserved.intersection(extra):
                            raise InputError(
                                f"Passthrough columns overlap sequence fields: {brief(sorted(overlap))}"
                            )
                        positions = range(
                            episode.first_position,
                            episode.first_position + len(episode.actions) + 1,
                        )
                        auxiliary = reference.source_columns(
                            positions, extra
                        ).to_arrow()
                    for name in extra:
                        table = table.append_column(
                            name, auxiliary[name].slice(position, len(table))
                        )
                position += len(table)
                yield table

    entries = iter(enumerate(references))
    while group := list(islice(entries, config.episodes_per_shard or len(references))):
        shard, static_rows = write_sequence_shard(
            destination / f"part-{len(shards):05d}.parquet",
            tables(group),
            policy.static_columns,
            destination_scope=nullcontext,
        )
        shards.append(shard)
        metadata.update(static_rows)
    manifest = destination / "manifest.json"
    write_sequence_manifest(
        manifest,
        layout,
        policy.observation_columns,
        policy.static_columns,
        shards,
        metadata,
        {
            **resolved_source.provenance(),
            "policy_binding": policy.task_binding.model_dump(mode="json"),
            **({"sequence_seeds": seeds} if seeds else {}),
        },
        destination_scope=nullcontext,
    )
    return manifest
