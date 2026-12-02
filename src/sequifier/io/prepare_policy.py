"""Prepare indexed training views from canonical policy demonstrations."""

import json
from dataclasses import asdict, replace
from functools import partial
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import polars as pl
import pyarrow as pa

from sequifier.config.column_names import INCOMING_ACTION_PRESENT
from sequifier.config.depth_layout import (
    DepthLayoutRegistryModel,
    depth_mask_metadata_key,
)
from sequifier.config.metadata import RawInputMetadata, load_dataset_metadata
from sequifier.config.policy_config import ResolvedPolicyBinding
from sequifier.config.splits import validate_disjoint_roles
from sequifier.io.atomic import atomic_path, write_json_atomic
from sequifier.io.feature_fitting import FeatureStatistics, FittedColumns, FittingRules
from sequifier.io.indexed_sequences import (
    PREFIX_IMAGE,
    EncodedItems,
    IndexedSequenceWriter,
)
from sequifier.io.policy_dataset import assign_policy_splits
from sequifier.io.policy_preprocessing import (
    AuditEpisode,
    EncodeEpisode,
    EpisodeAudit,
    PolicyFit,
    _action_features,
    episode_results,
)
from sequifier.io.preprocessing_workspace import (
    indexed_preparation,
    preprocessing_workspace,
)
from sequifier.io.sample_order import curriculum_columns, curriculum_storage_column
from sequifier.io.sequence import (
    DOMAIN_OBSERVATIONS,
    DOMAIN_STATIC,
    register_sequence_name,
)
from sequifier.io.window_placement import SplitWindowPlan
from sequifier.trajectory.importers import source_episodes
from sequifier.trajectory.row_layout import ACTION_METADATA, TrajectoryRowLayout
from sequifier.trajectory.tables import REWARD_COLUMN, TRANSITION_FLAGS, scan_tables


def _preparation_inputs(config):
    original = (
        Path(config.project_root) / config.metadata_config_path
        if config.metadata_config_path
        else None
    )
    resolved = config.resolved_source()
    if (
        config.read_format == "sequence"
        and (resolved.manifest or {}).get("format") != "sequifier.sequence-data"
    ):
        raise ValueError("read_format: sequence requires a sequence manifest")
    if config.read_format in {"csv", "parquet"} and (
        resolved.kind != "table"
        or any(
            path.suffix.lower() != f".{config.read_format}" for path in resolved.paths
        )
    ):
        raise ValueError(
            f"read_format: {config.read_format} requires matching table files"
        )
    if original is not None:
        resolved.dependencies.add(original)
    if config.initialize_from:
        resolved.dependencies.add(Path(config.project_root) / config.initialize_from)
    if config.use_precomputed_maps is not None:
        directory = Path(config.project_root) / "configs" / "id_maps"
        for path in directory.glob("*.json"):
            resolved.dependencies.add(path)
    if config.image_sources or config.preconditioning_image:
        from sequifier.io.images import media_files

        locations = [
            source.path for source in config.image_sources.values() if source.path
        ]
        if config.preconditioning_image and config.preconditioning_image.paths:
            locations.extend(config.preconditioning_image.paths.values())
        for location in locations:
            for path in media_files(location, config.project_root):
                resolved.dependencies.add(path)
    return resolved, original


def prepare_policy(config):
    destination = Path(config.project_root) / config.indexed_output_path
    with preprocessing_workspace(
        destination, indexed=True, resume=not config.reprocess
    ) as work:
        resolved, original = _preparation_inputs(config)
        config, identity = indexed_preparation(
            config,
            destination,
            work,
            resolved.dependencies.identity,
            exclude_settings=config.execution_exclusion(),
            action_order=list(config.policy_binding.actions),
            feedback_order=list(config.policy_binding.feedback),
        )
        if work is None:
            return
        with IndexedSequenceWriter(destination, workspace=work) as writer:
            _prepare_policy(config, writer, resolved, original, identity)


def _prepare_policy(config, writer, resolved, original, identity):
    from sequifier.preprocess import (
        _normalize_cardinality_config,
        _validate_cardinality_columns,
        _validate_declared_column_roles,
        load_precomputed_id_maps,
    )

    frozen = load_dataset_metadata(str(original)) if original is not None else None
    authored_cardinality = _normalize_cardinality_config(config.cardinality_config)
    cardinality = authored_cardinality
    if frozen is not None:
        persisted = _normalize_cardinality_config(frozen.cardinality_config)
        if cardinality and cardinality != persisted:
            raise ValueError("cardinality_config must match metadata_config_path")
        cardinality = persisted
    normalize = (
        frozen.normalize_real_columns
        if frozen is not None
        else config.normalize_real_columns
    )
    images = config.image_sources or (
        frozen.image_sources if frozen is not None else {}
    )
    prefix = config.preconditioning_image or (
        frozen.preconditioning_image if frozen is not None else None
    )
    time_column = config.time_alignment_column or (
        frozen.time_alignment_column if frozen is not None else None
    )
    if (
        config.time_alignment_column
        and frozen is not None
        and config.time_alignment_column != frozen.time_alignment_column
    ):
        raise ValueError(
            "time_alignment_column differs from the original preprocessing metadata"
        )
    policy = config.resolved_policy(resolved)
    media_inputs = {
        key for name in images for key in (f"__image:{name}", f"__image_mask:{name}")
    }
    if config.initialize_from is None and (images or prefix):
        policy = policy.model_copy(
            update={
                "observation_columns": list(
                    dict.fromkeys([*policy.observation_columns, *sorted(media_inputs)])
                ),
                "static_columns": list(
                    dict.fromkeys(
                        [*policy.static_columns, *([PREFIX_IMAGE] if prefix else [])]
                    )
                ),
            }
        )
    layouts = (
        frozen.depth_layouts.relevant_layouts(policy.observation_columns)
        if frozen is not None
        else DepthLayoutRegistryModel()
    )
    if config.depth_layouts:
        if frozen is not None and config.depth_layouts != layouts:
            raise ValueError(
                "depth_layouts differs from the original preprocessing metadata"
            )
        layouts = config.depth_layouts
    if layouts and config.initialize_from is None:
        masks = [depth_mask_metadata_key(name) for name in layouts.root]
        policy = policy.model_copy(
            update={
                "observation_columns": list(
                    dict.fromkeys([*policy.observation_columns, *masks])
                )
            }
        )
    if (
        config.selected_columns is not None
        or config.static_categorical_columns
        or config.static_real_columns
    ):
        declaration = resolved.declaration
        resolved = replace(
            resolved,
            declaration=declaration.model_copy(
                update={
                    "columns": declaration.columns.model_copy(
                        update={
                            "observations": policy.observation_columns,
                            "static_inputs": policy.static_columns,
                        }
                    )
                }
            ),
        )
    if layouts and resolved.kind == "table":
        resolved = _prepare_depth_source(
            resolved, layouts, writer.workspace, policy, config, time_column
        )
    external_media = any(
        source.path for source in config.image_sources.values()
    ) or bool(config.preconditioning_image and config.preconditioning_image.paths)
    if external_media:
        if any(
            name not in config.image_sources or not config.image_sources[name].path
            for name in images
        ) or (
            prefix
            and not (
                config.preconditioning_image and config.preconditioning_image.paths
            )
        ):
            raise ValueError(
                "Use inline or external media consistently in policy preparation"
            )
        if resolved.kind != "table":
            raise ValueError("External policy media requires a table source")
        store = _prepare_media(resolved, images, prefix, time_column, writer.workspace)
        images, prefix = store.sources, store.preconditioning
        resolved = replace(resolved, image_store=store)
    raw_inputs = frozen or policy.raw_inputs or resolved.metadata
    if config.mask_column:
        if raw_inputs and raw_inputs.raw_mask_column not in (None, config.mask_column):
            raise ValueError(
                "mask_column differs from the original preprocessing metadata"
            )
        raw_inputs = (raw_inputs or RawInputMetadata()).model_copy(
            update={"raw_mask_column": config.mask_column}
        )
    policy = policy.model_copy(update={"raw_inputs": raw_inputs})
    if config.initialize_from is None:
        policy = policy.model_copy(
            update={"context_length": max(config.window_lengths)}
        )
    plan = SplitWindowPlan.from_settings(config, arrivals=True)
    split_count = len(config.splits)
    observations, static = policy.observation_columns, policy.static_columns
    static = [name for name in static if name != PREFIX_IMAGE]
    if missing := media_inputs - set(observations):
        raise ValueError(f"Policy preparation lacks image inputs: {sorted(missing)}")
    if (prefix is not None) != (PREFIX_IMAGE in policy.static_columns):
        raise ValueError(
            "Policy preparation requires matching preconditioning image metadata and input"
        )
    depth_masks = {depth_mask_metadata_key(name) for name in layouts.root}
    if missing := depth_masks - set(observations):
        raise ValueError(f"Policy preparation lacks depth masks: {sorted(missing)}")
    features = [name for name in observations if name not in media_inputs | depth_masks]
    layout = TrajectoryRowLayout(
        policy.observation_columns,
        policy.static_columns,
        policy.actions,
        mask_column=policy.raw_mask_column
        or resolved.declaration.mask_column
        or (resolved.manifest or {}).get("mask_column"),
        aliases=resolved.declaration.action_columns
        or (resolved.manifest or {}).get("action_columns"),
    )
    action_columns = layout.actions
    actions = list(action_columns.values())
    # Dedicated feedback names alias the action on the same observation row.
    feedback = [
        name
        for name, action in policy.previous_action_inputs.items()
        if name != action_columns[action]
    ]
    temporal = features + actions + feedback + [INCOMING_ACTION_PRESENT]
    columns = temporal + static
    if config.selected_columns is not None:
        missing = (
            set(config.selected_columns)
            - set(temporal)
            - media_inputs
            - depth_masks
            - {config.split_column}
        )
        if missing:
            raise ValueError(f"Unknown policy selected_columns: {sorted(missing)}")
    types = {
        name: dtype
        for name, dtype in (config.column_data_types or {}).items()
        if name not in {config.split_column, time_column}
        or not dtype.startswith(("Date", "Datetime"))
    }
    if unknown := set(types) - set(columns):
        raise ValueError(
            f"column_data_types names unknown policy columns: {sorted(unknown)}"
        )
    if frozen is not None and types:
        for name, dtype in types.items():
            stored_dtype = frozen.column_data_types.get(name)
            if stored_dtype is not None and stored_dtype != dtype:
                raise ValueError(
                    f"column_data_types.{name}: {dtype} differs from frozen dtype {stored_dtype}"
                )
    curriculum = curriculum_columns(config.curriculum_column)
    stored_curriculum = [curriculum_storage_column(name) for name in curriculum]
    derived = ["__policy_return"] if policy.return_conditioned else []
    if len(columns) != len(set(columns)):
        raise ValueError(
            "Policy inputs, derived histories, and targets must have distinct names"
        )
    categorical: list[str] = [
        *(config.categorical_columns or ()),
        *config.static_categorical_columns,
    ]
    real: list[str] = [*(config.real_columns or ()), *config.static_real_columns]
    if types:
        categorical.extend(name for name, dtype in types.items() if dtype != "Float32")
        real.extend(name for name, dtype in types.items() if dtype == "Float32")
    for name, source_action in (
        *((name, action) for action, name in action_columns.items()),
        *policy.previous_action_inputs.items(),
    ):
        action = policy.actions[source_action]
        (categorical if action.type == "categorical" else real).append(name)
    categorical, real = list(dict.fromkeys(categorical)), list(dict.fromkeys(real))
    validate_disjoint_roles(categorical, real)
    _validate_declared_column_roles(columns, categorical, real)

    precomputed = (
        load_precomputed_id_maps(
            config.project_root, features + static, config.use_precomputed_maps
        )
        if config.use_precomputed_maps is not None
        else {}
    )
    _validate_cardinality_columns(authored_cardinality, features + static, precomputed)
    if frozen is not None and any(
        frozen.id_maps.get(name) != mapping for name, mapping in precomputed.items()
    ):
        raise ValueError(
            "use_precomputed_maps differs from the original preprocessing metadata"
        )

    fit_columns = (
        columns
        if frozen is None
        else [
            name
            for name in [*actions, *feedback, INCOMING_ACTION_PRESENT]
            if name not in frozen.column_data_types
        ]
    )
    declared_maps = policy.categorical_id_maps()
    mappings = {
        name: declared_maps[action]
        for action, name in action_columns.items()
        if action in declared_maps
    }
    mappings.update(
        {name: declared_maps[name] for name in feedback if name in declared_maps}
    )
    mappings.update(precomputed)
    rules = FittingRules(
        precomputed={name: mappings[name] for name in fit_columns if name in mappings},
        cardinality=cardinality if frozen is None else {},
        categorical=categorical,
        real=real,
    )
    with TemporaryDirectory(dir=writer.workspace) as directory:
        sources = source_episodes(
            resolved,
            policy,
            directory=Path(directory),
            consistent=(set(features + static) - types.keys()),
        )
        if not sources:
            raise ValueError("Policy preparation requires eligible episodes")
        source_types = _source_types(sources[0], features, static)
        fit = PolicyFit(
            policy,
            layout,
            layouts,
            features,
            actions,
            feedback,
            static,
            fit_columns,
            types,
            rules,
            plan,
            config.normalize_on_all_data,
            source_types,
        )
        audits, schema, fitted_values = _audit_and_fit(
            config, writer.workspace, sources, fit
        )
        metadata = dict(frozen) if frozen is not None else {}
        for field, values in fitted_values.items():
            metadata[field] = {**metadata.get(field, {}), **values}
        raw_schema = _action_features(
            pl.from_arrow(schema.empty_table()), policy, action_columns
        ).schema
        # Transition scalars already have domain values in the canonical table.
        auxiliary = [
            name
            for name in config.indexed_passthrough
            if name not in (REWARD_COLUMN, *TRANSITION_FLAGS)
            and not (name == "__collection" and name in schema.names)
        ]
        reserved = {
            *columns,
            *derived,
            *schema.names,
            policy.raw_mask_column,
            DOMAIN_STATIC,
            DOMAIN_OBSERVATIONS,
        }
        if collisions := reserved.intersection(auxiliary):
            raise ValueError(
                f"Indexed passthrough overlaps policy fields: {sorted(collisions)}"
            )
        if collisions := set(feedback) & set(schema.names):
            raise ValueError(
                f"Action columns collide with recorded fields: {sorted(collisions)}"
            )
        stored = columns + [
            name
            for name in derived
            if name in metadata["column_data_types"] and name not in columns
        ]
        fitted = FittedColumns.from_metadata(
            stored, metadata, categorical=categorical, real=real
        )

        transforms = {}
        for name in columns:
            dtype = raw_schema[name]
            if layouts.is_deep_column(name):
                if not isinstance(dtype, (pl.List, pl.Array)):
                    raise ValueError(f"{name}: depth values require a list or array")
                dtype = dtype.inner
            transforms[name] = fitted.column_transform(
                name, dtype, normalize, cardinality
            )
        static_payload = [*static, *([PREFIX_IMAGE] if prefix else [])]
        encoder = EncodeEpisode(
            fit,
            schema,
            fitted,
            transforms,
            auxiliary,
            curriculum,
            stored_curriculum,
            static_payload,
            writer.workspace,
        )
        has_mask = _encode_and_register(config, writer, sources, audits, encoder)
    mask_column = layout.mask_column
    has_mask = has_mask or bool(
        policy.raw_mask_column or resolved.declaration.mask_column
    )
    for name in derived:
        fitted.col_types.setdefault(name, "Float32")
        fitted.statistics.setdefault(name, {"mean": 0.0, "std": 1.0})
    metadata = dict(
        split_paths=[f"{i}.split.json" for i in range(split_count)],
        indexed_views=list(map(str, range(split_count))),
        **config.split_metadata(),
        fit_split_indices=(
            list(range(split_count)) if config.normalize_on_all_data else [0]
        )
        if fit_columns
        else [],
        depth_layouts=layouts,
        **config.window_metadata(),
        image_sources={
            name: image.compatibility_signature() for name, image in images.items()
        },
        preconditioning_image=(
            prefix.model_copy(
                update={
                    "view_names": sorted(prefix.views),
                    "paths": None,
                    "signature": None,
                }
            )
            if prefix
            else None
        ),
        indexed_inline_media=bool(images or prefix),
        time_alignment_column=time_column,
        **fitted.metadata(),
        normalize_real_columns=normalize,
        normalize_on_all_data=frozen.normalize_on_all_data
        if frozen
        else config.normalize_on_all_data,
        cardinality_config=cardinality,
        raw_mask_column=mask_column if has_mask else None,
        static_columns=static,
        static_features_path="static.parquet" if static_payload else None,
        indexed_derived_features=derived,
        indexed_passthrough=config.indexed_passthrough,
        indexed_curriculum_columns=stored_curriculum,
    )
    writer.publish(
        metadata,
        feature_columns=columns + derived,
        original_metadata=original,
        index_split=partial(
            index_policy_split,
            policy=policy,
            workers=config.run.execution.data_loading.num_workers,
        ),
        provenance={
            **resolved.provenance(),
            "preparation": identity,
            "policy_binding": policy.task_binding.model_dump(mode="json"),
            "action_columns": action_columns,
        },
    )


def _index_encodings(reader, _):
    from sequifier.io.episode_corpus import episode_metadata

    rows = reader.read_rows()
    records = {}
    for encoding in ("raw", "model"):
        policy = reader.policy.model_copy(update={"input_encoding": encoding})
        source = replace(reader, policy=policy)
        records[encoding] = asdict(episode_metadata(source.load(rows), source, policy))
    return records


def index_policy_split(path, *, policy: ResolvedPolicyBinding, workers):
    """Index the published rows, including split clipping and fitted encodings."""
    from sequifier.artifacts.dependencies import DependencyManifest
    from sequifier.config.policy_train_config import SequenceSourceConfig
    from sequifier.io.episode_corpus import episode_projection
    from sequifier.io.indexed_sequences import IndexedView, write_json
    from sequifier.trajectory.sources import ResolvedSequenceSource

    view = IndexedView.load(path)
    if view.view["view"] == "predict" or not any(
        high > max(low, view.dataset["sequences"][str(seq)]["position"] + 1)
        for seq, (low, high) in view.split_bounds().items()
    ):
        return False
    metadata = view.metadata()
    source = SequenceSourceConfig(
        paths=[str(path)], metadata_config_path=str(view.metadata_path)
    )
    resolved = ResolvedSequenceSource(
        declaration=source,
        project_root=path.parent,
        paths=(path,),
        kind="prepared",
        metadata_path=view.metadata_path,
        metadata=metadata,
        static_path=Path(view.static_path) if view.static_path is not None else None,
        dependencies=DependencyManifest(),
    )
    context = max(1, metadata.width_for_split(int(view.view["view"])) - 1)
    split_policy = policy.model_copy(update={"context_length": context})
    with TemporaryDirectory() as directory:
        readers = source_episodes(
            resolved,
            split_policy,
            directory=Path(directory),
        )
        keys = {
            encoding: episode_projection(
                readers[0],
                split_policy.model_copy(update={"input_encoding": encoding}),
            )
            for encoding in ("raw", "model")
        }
        records = {key: [] for key in keys.values()}
        jobs = [(i, None) for i in range(len(readers))]
        for episode in episode_results(_index_encodings, readers, jobs, workers):
            for encoding, record in episode.items():
                records[keys[encoding]].append(record)
    view.view["policy_episodes"] = records
    write_json(path, view.view)
    return True


def _prepare_depth_source(resolved, layouts, workspace, policy, config, time_column):
    from sequifier.io.depth_preprocess import collapse_depth_table
    from sequifier.trajectory.tables import GROUP_COLUMN, SEQUENCE_NAME_COLUMN

    data = scan_tables(resolved.paths)
    schema = data.collect_schema()
    raw = [
        (name, layout)
        for name, layout in layouts.items()
        if layout.position_column in schema
    ]
    if not raw:
        return resolved
    if len(raw) != 1 or len(layouts.root) != 1:
        raise ValueError("Raw policy preparation accepts one repeated-row depth layout")
    name, layout = raw[0]
    coordinates = ["sequenceId", "itemPosition", layout.position_column]
    manifest = resolved.manifest or {}
    required = {
        *manifest.get("action_columns", {}).values(),
        *resolved.declaration.action_columns.values(),
        manifest.get("mask_column"),
        resolved.declaration.mask_column,
        ACTION_METADATA,
        *policy.observation_columns,
        *policy.static_columns,
        *policy.actions,
        *config.indexed_passthrough,
        *curriculum_columns(config.curriculum_column),
        config.split_column,
        config.mask_column,
        time_column,
        GROUP_COLUMN,
        SEQUENCE_NAME_COLUMN,
        REWARD_COLUMN,
        *TRANSITION_FLAGS,
    }
    columns = coordinates + [
        field for field in schema if field in required and field not in coordinates
    ]
    ordered = workspace / "raw-depth.parquet"
    destination = workspace / "decision-depth.parquet"
    with atomic_path(ordered) as temporary:
        data.select(columns).sort(coordinates).sink_parquet(temporary)
    with atomic_path(destination) as temporary:
        collapse_depth_table(ordered, temporary, name, layout)
    return replace(resolved, paths=(destination,))


def _prepare_media(resolved, images, prefix, time_column, workspace):
    from sequifier.config.image_config import ImageSourceConfig
    from sequifier.io.images import (
        ImageStore,
        _time_ms,
        item_time_mode,
        validate_sources,
    )

    fields = ["sequenceId", "itemPosition"]
    if time_column:
        fields.append(time_column)
    rows = scan_tables(resolved.paths).select(fields).sort(fields[:2]).collect()
    lengths, item_times, time_index = {}, {}, []
    mode = None
    for sequence_rows in rows.partition_by("sequenceId"):
        sequence = sequence_rows["sequenceId"][0]
        length = len(sequence_rows)
        if sequence_rows["itemPosition"].to_list() != list(range(length)):
            raise ValueError(
                "Image sequences require contiguous itemPosition starting at zero"
            )
        lengths[sequence] = length
        if not time_column:
            continue
        times = []
        for value in sequence_rows[time_column]:
            current = item_time_mode(value)
            if mode not in (None, current):
                raise ValueError(
                    "time_alignment_column must use one time representation"
                )
            mode = current
            times.append(_time_ms(value, absolute=mode == "absolute"))
        if (mode == "relative" and times[0] != 0) or any(
            b <= a for a, b in pairwise(times)
        ):
            raise ValueError(
                "Item times must increase and relative item time must start at zero"
            )
        item_times[sequence] = times
        time_index.extend((sequence, index, stamp) for index, stamp in enumerate(times))
    time_path = str(workspace / "item-times.parquet") if time_column else None
    manifest = validate_sources(
        images,
        prefix,
        lengths,
        str(resolved.project_root),
        item_times=item_times if time_column else None,
        time_mode=mode,
        time_index_path=time_path,
        video_index_dir=str(workspace / "video-indexes"),
    )
    if time_path:
        pl.DataFrame(
            time_index, schema=["sequenceId", "itemPosition", "timeMs"], orient="row"
        ).write_parquet(time_path)
    return ImageStore(
        {
            name: ImageSourceConfig.model_validate(
                {**values, "path": images[name].path}
            )
            for name, values in manifest["image_sources"].items()
        },
        prefix.model_copy(
            update={"signature": manifest["preconditioning_image"]["signature"]}
        )
        if prefix
        else None,
        str(resolved.project_root),
    )


def _source_types(reference, features, static):
    """Domain-valued raw tables retain their physical types even in all-null episodes."""
    import pyarrow.parquet as pq

    if reference.prepared or reference.source.encoding == "model":
        return {}
    schema = pq.read_schema(reference.table.path)
    static_schema = (
        pq.read_schema(reference.static_table.path)
        if reference.static_table
        else schema
    )
    return {
        name: source.field(name).type
        for names, source in ((features, schema), (static, static_schema))
        for name in names
        if name in source.names
    }


def _assign_splits(config, fit, audits):
    plan = fit.plan
    if config.split_method == "within_sequence":
        plan.validate_training_share(plan.ratios)
        return
    counts = [0] * len(config.splits)
    if config.split_method == "between_sequence":
        sequences = [audit.record.sequence_id for audit in audits]
        content = (
            {
                audit.record.sequence_id: audit.split_key or audit.demonstration
                for audit in audits
            }
            if len(counts) > 1
            else {}
        )
        assignments = assign_policy_splits(
            sequences,
            [audit.record.group_id for audit in audits],
            [audit.demonstration for audit in audits],
            content,
            list(plan.ratios),
            config.run.reproducibility.seed,
            group_identical=True,
        )
        for audit, split in zip(audits, assignments, strict=True):
            audit.assigned = split
            counts[split] += audit.record.length
    else:
        for audit in audits:
            for split, (low, high) in enumerate(audit.bounds):
                counts[split] += high - low
    plan.validate_training_share(counts)


def _audit_and_fit(config, workspace, sources, fit):
    schema_path = workspace / "episode-schema.arrow"
    audit_path = workspace / "episode-audit.json"
    fit_path = workspace / "feature-fit.json"
    workers = config.run.execution.data_loading.num_workers
    combined = bool(fit.columns) and (
        fit.all_data or config.split_method == "within_sequence"
    )
    saved: dict[str, Any]
    if audit_path.is_file():
        saved = json.loads(audit_path.read_text())
        audits = [EpisodeAudit.from_json(entry) for entry in saved["episodes"]]
        schema = pa.ipc.read_schema(pa.BufferReader(schema_path.read_bytes()))
    else:
        audits, schema, statistics = _audit_episodes(
            config, sources, fit, workers, combined
        )
        with atomic_path(schema_path) as temporary:
            temporary.write_bytes(schema.serialize().to_pybytes())
        saved = {"episodes": [asdict(audit) for audit in audits]}
        if combined:
            saved["fit"] = _finish_fit(fit, schema, statistics)
        write_json_atomic(audit_path, saved)

    if combined:
        values = saved["fit"]
    elif not fit.columns:
        values = {}
    elif fit_path.is_file():
        values = json.loads(fit_path.read_text())
    else:
        jobs = [
            (audit.ordinal, audit)
            for audit in audits
            if audit.assigned in (None, 0)
            and (not audit.bounds or audit.bounds[0][1] > 0)
        ]
        statistics = FeatureStatistics()
        for summary in episode_results(fit, sources, jobs, workers):
            statistics.merge(summary)
        values = _finish_fit(fit, schema, statistics)
        write_json_atomic(fit_path, values)
    if values:
        values["id_maps"] = {
            name: dict(pairs) for name, pairs in values["id_maps"].items()
        }
    return audits, schema, values


def _finish_fit(fit, schema, statistics):
    maps, stats = statistics.finish(fit.rules)
    fitted = FittedColumns.resolve(
        fit.columns,
        maps,
        stats,
        schema,
        types={
            name: fit.types.get(name, "Int64" if name in maps else "Float32")
            for name in fit.columns
        },
    )
    # Preserve numeric categorical keys through a JSON round trip.
    return {
        **fitted.metadata(for_resume=True),
        "id_maps": {name: list(mapping.items()) for name, mapping in maps.items()},
    }


def _audit_episodes(config, sources, fit, workers, combined):
    statistics = FeatureStatistics()
    schema = None
    audits, names, seen = [], {}, set()
    jobs = [(index, index) for index in range(len(sources))]
    for audit, current, summary in episode_results(
        AuditEpisode(fit, config, combined), sources, jobs, workers
    ):
        record = audit.record
        if record.episode_id in seen:
            raise ValueError(f"duplicate episode ID {record.episode_id!r}")
        seen.add(record.episode_id)
        register_sequence_name(names, record.sequence_id, record.episode_id)
        try:
            schema = (
                pa.unify_schemas([schema, current]) if schema is not None else current
            )
        except (pa.ArrowInvalid, pa.ArrowTypeError) as error:
            raise ValueError(
                f"Inconsistent policy schema in episode {record.episode_id}: {error}"
            ) from error
        if audit.usable is not None:
            audits.append(audit)
        if summary is not None:
            statistics.merge(summary)
    if schema is None or not audits:
        raise ValueError("Policy preparation requires eligible episodes")
    _assign_splits(config, fit, audits)
    for audit in audits:
        audit.split_key = None
    return audits, schema, statistics


def _encode_and_register(config, writer, sources, audits, encoder):
    workspace = writer.workspace
    jobs = [
        (audit.ordinal, audit)
        for audit in audits
        if not (workspace / f"encoded-{audit.record.sequence_id}.json").exists()
    ]
    for _ in episode_results(
        encoder, sources, jobs, config.run.execution.data_loading.num_workers
    ):
        pass
    has_mask = False
    static_paths = []
    for audit in audits:
        record = audit.record
        sequence = record.sequence_id
        saved = json.loads((workspace / f"encoded-{sequence}.json").read_text())
        writer.add(
            EncodedItems(
                sequence,
                workspace / f"encoded-{sequence}.parquet",
                saved["first"],
                saved["length"],
            ),
            {},
            episode_id=record.episode_id,
            group_id=record.group_id,
            content_key=record.content_key,
            trajectory=saved["seed"],
        )
        for split, bounds in saved["views"].items():
            writer.split_writer(split).extend_file(
                workspace / f"view-{sequence}-{split}.parquet", sequence, bounds
            )
        if encoder.static_payload:
            static_paths.append(workspace / f"static-{sequence}.parquet")
        has_mask |= saved["mask"]
    if static_paths:
        writer.write_static(pl.read_parquet(static_paths))
    return has_mask
