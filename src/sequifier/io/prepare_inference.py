"""Apply an existing preprocessing contract to fresh raw data."""

import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import polars as pl

from sequifier.config.column_names import INCOMING_ACTION_PRESENT
from sequifier.config.image_config import bind_image_paths, image_columns
from sequifier.config.metadata import (
    dataset_tensor_kind,
    dataset_tensor_version,
    load_dataset_metadata,
)
from sequifier.config.preprocess_config import PreprocessorModel
from sequifier.diagnostics import InputError, brief
from sequifier.io.action_record import RecordedActions
from sequifier.io.feature_fitting import (
    action_label_types,
    csv_label_schema,
    encoded_real_actions,
    preserve_executed_actions,
    retain_raw_columns,
)
from sequifier.io.indexed_sequences import (
    IndexedSequenceWriter,
    IndexedView,
    is_indexed_view,
)
from sequifier.io.media_preparation import MediaBinding
from sequifier.trajectory.row_layout import ACTION_METADATA


def raw_file_format(path: Path) -> Literal["csv", "parquet", "sequence"]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return "sequence"
    if suffix == ".csv":
        return "csv"
    if suffix == ".parquet":
        return "parquet"
    raise ValueError(f"Cannot infer the format of {path}. Specify read_format.")


def is_sequence_input(path, read_format):
    return path.is_file() and (read_format or raw_file_format(path)) == "sequence"


def prediction_static_fields(config, metadata, *, recorded=False):
    """Select numeric or categorical static inputs and an inline rollout prefix."""
    from sequifier.io.indexed_sequences import PREFIX_IMAGE

    selected = getattr(config, "static_columns", None)
    if selected is None:
        selected = metadata.static_columns
    columns = [name for name in selected if name != PREFIX_IMAGE]
    if (
        recorded
        and metadata.preconditioning_image
        and not (config.image_paths or config.preconditioning_image_paths)
    ):
        columns.append(PREFIX_IMAGE)
    return columns


def prepare_inference(config):
    from sequifier.planning.preprocessing import reconcile

    reconcile(config, build_inference_dataset, preview=False)
    return IndexedView.load(
        Path(config.run.project_root) / config.output_path / "dataset.json#predict"
    )


def preparation_metadata(config):
    """Use exactly the frozen transforms used by raw inference."""
    from sequifier.config.inference_common import ResolvedInferenceModel

    root = Path(config.run.project_root).resolve()
    if getattr(config, "metadata_config_path", None):
        return load_dataset_metadata(str(root / config.metadata_config_path)), (), None
    path = root / config.model_path
    model = ResolvedInferenceModel.load(
        str(path), interface_name=config.model_interface, task=None
    )
    interface = model.execution.interface(model.interface_name)
    if config.operation == "export_metadata" and interface.policy is None:
        raise ValueError("Expected a policy-bound model interface")
    metadata = interface.preprocessing_metadata(
        model.execution.interface_storage[model.interface_name], raw=True
    )
    if config.operation == "prepare_inference" and (
        labels := set(interface.static_target_columns)
    ):
        # Exclude readout labels from both the static table and the pool of
        # temporal features. Inference decodes them with the model's vocabulary.
        columns = [name for name in metadata.column_data_types if name not in labels]
        features = metadata.select_features(
            columns, metadata.image_sources, metadata.preconditioning_image is not None
        )
        metadata = metadata.model_copy(
            update={
                **features.feature_values(),
                **metadata.raw_input_contract(columns),
                "static_columns": [
                    name for name in metadata.static_columns if name not in labels
                ],
            }
        )
    actions = interface.policy.actions if interface.policy is not None else None
    return metadata, (path, *model.external_files), actions


def build_inference_dataset(config):
    root = Path(config.run.project_root).resolve()
    metadata, _, actions = preparation_metadata(config)
    if actions and not config.action_columns:
        # Without a policy mapping the view may serve forecasts. Only explicit
        # passthrough columns should bypass the ordinary feature transforms.
        actions = {
            name: action
            for name, action in actions.items()
            if name in config.passthrough_columns
            or name not in metadata.column_data_types
        }
    return _prepare_inference(
        config,
        metadata=metadata,
        root=root,
        raw_path=root / config.preprocessing_data_path,
        destination=root / config.output_path,
        read_format=config.read_format,
        num_workers=config.run.execution.data_loading.num_workers,
        required_columns=(),
        passthrough_columns=config.passthrough_columns,
        actions=actions,
    )


def _prepare_inference(
    config,
    *,
    root,
    metadata,
    raw_path,
    destination,
    read_format,
    required_columns,
    passthrough_columns,
    actions=None,
    num_workers=1,
    sequence_table=None,
    transient=False,
    raw_seed=False,
):
    from sequifier.preprocess import Preprocessor, _folder_input_files
    from sequifier.trajectory.tables import scan_static, scan_tables

    mask_column = metadata.resolve_mask_column(config.mask_column)
    if read_format is None and raw_path.is_file():
        read_format = raw_file_format(raw_path)
    if sequence_table is None and is_sequence_input(raw_path, read_format):
        from sequifier.trajectory.sequence_output import supervised_manifest_input

        with supervised_manifest_input(
            raw_path,
            mask_column=mask_column,
            direct=True,
            static_fields=(
                []
                if config.static_data_path
                else prediction_static_fields(config, metadata, recorded=True)
            ),
        ) as table:
            return _prepare_inference(
                config,
                root=root,
                raw_path=raw_path,
                destination=destination,
                read_format="parquet",
                required_columns=required_columns,
                passthrough_columns=passthrough_columns,
                actions=actions,
                num_workers=num_workers,
                sequence_table=table,
                transient=transient,
                raw_seed=raw_seed,
                metadata=metadata,
            )
    if read_format not in {"csv", "parquet"}:
        raise ValueError("Fresh raw tables require read_format: csv or parquet")
    configured_static = (
        root / config.static_data_path if config.static_data_path else None
    )
    static_columns = prediction_static_fields(config, metadata)
    static_fields = prediction_static_fields(
        config, metadata, recorded=sequence_table is not None
    )
    static_path = configured_static if static_fields else None
    manifest = None
    arrivals = None
    if sequence_table is not None:
        projection, manifest, recorded_static = sequence_table
        arrivals = projection.apply(scan_tables(projection.paths))
        static_path = static_path or recorded_static
    recorded_manifest = None if configured_static else manifest
    if static_columns and getattr(config, "metadata_config_path", None):
        # Dataset metadata alone has no input/target roles. As for temporal
        # features, retain the supplied fields and validate inputs at model binding.
        available_static = (
            scan_static((Path(static_path),), recorded_manifest).collect_schema()
            if static_path is not None
            else {}
        )
        static_columns = [name for name in static_columns if name in available_static]
    if static_columns and static_path is None:
        raise ValueError(
            "Raw inference with static model inputs requires a static data table"
        )
    if arrivals is not None:
        files = [str(raw_path)]
        schemas = [arrivals.collect_schema()]
    else:
        files = (
            [str(raw_path)]
            if raw_path.is_file()
            else _folder_input_files(
                str(raw_path),
                read_format,
                (
                    configured_static,
                    getattr(config, "_published_directory", None) or destination,
                ),
            )
        )
        if not files:
            raise ValueError("Fresh data requires at least one input file")
        scan = pl.scan_csv if read_format == "csv" else pl.scan_parquet
        schemas = [scan(file).collect_schema() for file in files]
    available = set.intersection(*(set(schema.names()) for schema in schemas))
    required_columns = set(required_columns)
    raw_columns = (
        frozenset(required_columns.union(static_columns)) if raw_seed else frozenset()
    )
    missing = required_columns - available
    missing |= {"sequenceId", "itemPosition"} - available
    if missing:
        raise InputError(
            f"Fresh data is missing model columns: {brief(sorted(missing))}"
        )
    # Recorded actions are nullable at reset even for actors without feedback.
    aliases = getattr(config, "action_columns", {})
    recorded = (manifest or {}).get("action_columns", {})
    if aliases:
        if not actions and not recorded:
            if unknown := aliases.keys() - metadata.column_data_types.keys():
                raise InputError(f"Unknown policy actions: {brief(sorted(unknown))}")
        columns = RecordedActions.resolve_columns(
            (actions or recorded or aliases).keys(),
            aliases,
            recorded,
            mask_column=mask_column,
        )
        optional = set(columns.values())
    else:
        optional = {recorded.get(name, name) for name in actions or ()}
    # A manifest can put a known action in a different physical column. Keep
    # commands without a model transform in their original representation.
    optional.update(set(recorded.values()) - metadata.column_data_types.keys())
    # Bind arrival roles once, even when values use the ordinary feature transform.
    bound = recorded or RecordedActions.fitted_columns(
        metadata.arrival_action_columns, aliases
    )
    arrival_columns = set(bound.values()) | (optional - required_columns)
    flag = INCOMING_ACTION_PRESENT
    if flag not in metadata.column_data_types and (
        arrival_columns or metadata.feedback_initial_values or passthrough_columns
    ):
        optional.add(flag)
    for schema in schemas:
        if partial := ({*optional, flag} & set(schema.names())) - available:
            raise InputError(
                f"Auxiliary columns must occur in every input file: {brief(sorted(partial))}"
            )
    passthrough = set(passthrough_columns)
    fitted_columns = [
        column
        for column, dtype in metadata.column_data_types.items()
        if column in available
        and column not in passthrough
        and column not in metadata.static_columns
        and not dtype.lower().startswith(("date", "datetime"))
    ]
    # Keep fitted real features in model units. Their executed values travel
    # separately under the producer's action names, including explicit aliases.
    executed_actions = encoded_real_actions(
        bound, fitted_columns, metadata.column_data_types
    )
    auxiliary = ((optional & available) - required_columns) | set(aliases.values())
    passthrough.update(auxiliary - set(executed_actions.values()))
    if recorded and ACTION_METADATA in available:
        passthrough.add(ACTION_METADATA)
    if conflicts := passthrough & required_columns:
        raise InputError(
            f"Raw auxiliary columns also used as model inputs: {brief(sorted(conflicts))}"
        )
    if missing := passthrough - available:
        raise InputError(
            f"Fresh data is missing auxiliary columns: {brief(sorted(missing))}"
        )
    temporal_columns = [name for name in fitted_columns if name not in passthrough]
    if manifest is not None:
        mask_column = manifest.get("mask_column") or mask_column
    if mask_column and mask_column not in available:
        raise ValueError(
            f"Fresh data is missing the original mask column {mask_column!r}"
        )
    if any(not schema["sequenceId"].is_integer() for schema in schemas):
        raise ValueError("sequenceId must contain non-null integers")
    input_layouts = metadata.depth_layouts.relevant_layouts(temporal_columns)
    depth = bool(input_layouts)
    media_columns = image_columns(metadata.image_sources)
    inline_media = False
    if (
        sequence_table is not None
        and (media_columns or metadata.preconditioning_image)
        and not (config.image_paths or config.preconditioning_image_paths)
    ):
        from sequifier.io.indexed_sequences import PREFIX_IMAGE

        prefix_available = metadata.preconditioning_image is None or (
            static_path
            and PREFIX_IMAGE
            in scan_static((Path(static_path),), recorded_manifest).collect_schema()
        )
        inline_media = bool(media_columns <= available and prefix_available)
    sequence_provenance = dict((manifest or {}).get("provenance", {}))
    if aliases:
        # A prediction request may supply only a subset of aliases. Keep them
        # separate from the complete action mapping of a recorded trajectory.
        sequence_provenance["action_aliases"] = aliases
    if manifest is not None:
        sequence_provenance["action_columns"] = {
            name: physical
            for name, physical in manifest.get("action_columns", {}).items()
            if physical in available
        }
    if sequence_table is not None and (
        inline_media
        or not (
            config.image_paths
            or config.preconditioning_image_paths
            or metadata.time_alignment_column
        )
    ):
        return _prepare_structured_rollout(
            sequence_table[0],
            static_path,
            destination,
            metadata,
            temporal_columns,
            passthrough,
            mask_column,
            inline_media,
            static_columns=static_columns,
            raw_columns=raw_columns,
            executed_actions=executed_actions,
            recorded_manifest=recorded_manifest,
            sequence_provenance=sequence_provenance,
            transient=transient,
        )
    image_sources, prefix = bind_image_paths(
        metadata.image_sources,
        metadata.preconditioning_image,
        config.image_paths,
        config.preconditioning_image_paths,
    )
    with IndexedSequenceWriter(destination, transient=transient) as writer:
        options = PreprocessorModel.model_validate(
            {
                "run": {
                    "project_root": str(root),
                    "reproducibility": {"seed": config.run.reproducibility.seed},
                    "execution": {
                        "data_loading": {
                            "num_workers": 1 if num_workers is None else num_workers
                        }
                    },
                },
                "preprocessing_data_path": str(raw_path),
                "read_format": read_format,
                "write_format": "pt" if depth else "parquet",
                "merge_output": not depth,
                "selected_columns": temporal_columns,
                "splits": {
                    "train": {"fraction": 1.0, "window_length": metadata.window_length}
                },
                "max_target_offset": metadata.max_target_offset,
                "normalize_real_columns": metadata.normalize_real_columns,
                "static_data_path": str(configured_static)
                if configured_static and static_columns
                else None,
                "depth_layouts": input_layouts,
                "image_sources": image_sources,
                "preconditioning_image": prefix,
                "time_alignment_column": metadata.time_alignment_column,
                "mask_column": mask_column,
                "storage": "indexed",
                "output_path": str(destination),
                "indexed_passthrough": sorted(set(passthrough_columns)),
            }
        )
        options.indexed_passthrough = sorted(passthrough)
        options._published_directory = getattr(config, "_published_directory", None)
        overrides = {
            "static_columns": static_columns,
            "arrival_action_columns": sorted(arrival_columns & available),
        }
        if (actions or aliases) and read_format == "csv":
            # A model supplies declared action labels. Exported metadata carries
            # their fitted types under the logical names.
            labels = metadata.categorical_label_types
            physical_labels = {
                column: labels[name]
                for name, column in aliases.items()
                if name in labels
            }
            physical_labels.update(action_label_types(actions or {}, aliases))
            overrides["categorical_label_types"] = labels | physical_labels
        metadata = metadata.model_copy(update=overrides)
        if static_path and static_columns:
            options.static_data_path = str(static_path)
        preprocessor = Preprocessor(options, input_files=files)
        preprocessor.arrivals = arrivals
        preprocessor.arrival_manifest = recorded_manifest
        preprocessor.prepare_prediction(
            writer, sequence_provenance, metadata, raw_columns=raw_columns
        )
    return writer.prediction_view()


def _seed_observations(context, metadata, categories):
    """Encode fitted tokens before Polars can coerce mixed strings and numeric labels."""
    from sequifier.io.policy_materialization import encode_value

    codecs = {}
    records = []
    for step in context:
        row = step.observation.copy()
        for name in categories & row.keys():
            value = row[name]
            if step.masked or value is None:
                row[name] = None
                continue
            labels = value if isinstance(value, list) else [value]
            if name in metadata.cardinality_config and "[mask]" in labels:
                raise ValueError(f"{name}: reserved categorical value '[mask]'")
            row[name] = encode_value(
                value, name, metadata, force_raw=True, codecs=codecs, storage=metadata
            )
        records.append(row)
    return pl.DataFrame(records)


def encode_seed_context(payload, metadata, observations):
    from sequifier.io.policy_preprocessing import _mask_features
    from sequifier.io.sequence import CONTEXT_RECORDS

    context = CONTEXT_RECORDS.validate_json(payload)
    if not context:
        return payload
    categories = metadata.id_maps.keys() & observations
    rows = _seed_observations(context, metadata, categories)
    active = [
        name
        for name in observations
        if name in metadata.column_data_types and name in rows.columns
    ]
    if not active:
        return payload
    encoded, fitted = _encode_recorded_features(
        rows, active, metadata, encoded_categories=categories
    )
    encoded = _mask_features(
        encoded,
        active,
        fitted,
        metadata.depth_layouts,
        masked=pl.lit(pl.Series([step.masked for step in context])),
    )
    return CONTEXT_RECORDS.dump_json(
        tuple(
            step.model_copy(update={"observation": row})
            for step, row in zip(context, encoded.to_dicts(), strict=True)
        )
    ).decode()


def _encode_recorded_features(rows, columns, metadata, *, encoded_categories=()):
    from sequifier.io.feature_fitting import FittedColumns
    from sequifier.io.policy_preprocessing import _encoded_observation
    from sequifier.io.preprocessing import FittedFeatureTransform

    layouts = metadata.depth_layouts
    fitted = FittedColumns.from_metadata(columns, dict(metadata))
    rows = fitted.fill_initial_feedback(rows)

    def encode(name):
        dtype = rows.schema[name]
        if name in encoded_categories:
            transform = FittedFeatureTransform(fitted.col_types[name], None, None)
        else:
            transform = fitted.column_transform(
                name,
                dtype.inner if isinstance(dtype, (pl.List, pl.Array)) else dtype,
                metadata.normalize_real_columns,
                metadata.cardinality_config,
            )
        if dtype == pl.Null:
            output = transform.output_dtype
            return pl.lit(
                None, dtype=pl.List(output) if layouts.is_deep_column(name) else output
            ).alias(name)
        return _encoded_observation(rows, name, layouts, transform)

    return rows.with_columns(encode(name) for name in columns), fitted


def _prepare_structured_rollout(
    projection,
    static_path,
    destination,
    metadata,
    columns,
    passthrough,
    mask_column,
    inline_media,
    *,
    static_columns,
    raw_columns,
    executed_actions,
    recorded_manifest=None,
    sequence_provenance=None,
    transient=False,
):
    from sequifier.config.depth_layout import depth_mask_metadata_key
    from sequifier.io.indexed_sequences import PREFIX_IMAGE
    from sequifier.io.policy_preprocessing import _mask_features
    from sequifier.io.sequence import select_static_rows
    from sequifier.trajectory.tables import IndexedTable, scan_static, scan_tables

    if (metadata.image_sources or metadata.preconditioning_image) and not inline_media:
        raise ValueError(
            "Structured rollout preparation requires the recorded image inputs"
        )
    layouts = metadata.depth_layouts.relevant_layouts(columns)
    extra = image_columns(metadata.image_sources) | {
        depth_mask_metadata_key(name) for name in layouts.root
    }
    scan = scan_tables(projection.paths)
    schema = projection.apply(scan).collect_schema()
    required = {*extra, *columns, *passthrough}
    if mask_column:
        required.add(mask_column)
    if missing := required - set(schema.names()):
        raise InputError(
            f"Rollout lacks structured input columns: {brief(sorted(missing))}"
        )
    selected = ["sequenceId", "itemPosition", *sorted(required)]
    physical = projection.physical_columns(selected)
    table = IndexedTable(scan.select(physical), "sequenceId", paths=projection.paths)
    required_static = [
        *static_columns,
        *([PREFIX_IMAGE] if metadata.preconditioning_image else []),
    ]
    static = None
    if required_static:
        if static_path is None:
            raise ValueError(f"Rollout lacks static input columns: {required_static}")
        source = scan_static(
            (Path(static_path),),
            recorded_manifest,
            csv_schema=csv_label_schema(
                metadata.categorical_label_types, metadata.discretization_config
            ),
        )
        if set(required_static) - set(source.collect_schema().names()):
            raise ValueError(f"Rollout lacks static input columns: {required_static}")
        static = source.select("sequenceId", *required_static).collect()
        static = select_static_rows(static, table.ranges)
        encoded, fitted = _encode_recorded_features(static, static_columns, metadata)
        fitted.validate_stored_reals(encoded)
        static = retain_raw_columns(encoded, static, raw_columns)
    actions = set((sequence_provenance or {}).get("action_columns", {}).values())
    actions.update(metadata.arrival_action_columns)
    actions.update(metadata.feedback_initial_values)
    actions.update(metadata.mask_exempt_columns)
    actions.discard(INCOMING_ACTION_PRESENT)
    retained = {INCOMING_ACTION_PRESENT, *actions}.intersection(columns)
    with IndexedSequenceWriter(destination, transient=transient) as writer:
        if static is not None:
            writer.add_static(static)
        for sequence in table.ranges:
            rows = projection.apply(table.load(sequence)).select(selected)
            rows = preserve_executed_actions(rows, executed_actions)
            encoded, fitted = _encode_recorded_features(rows, columns, metadata)
            if actions:
                from sequifier.special_tokens import SPECIAL_TOKEN_IDS

                encoded = encoded.with_columns(
                    pl.col(name).fill_null(
                        SPECIAL_TOKEN_IDS.mask if name in fitted.id_maps else 0
                    )
                    for name in actions.intersection(columns)
                )
            encoded = _mask_features(
                encoded,
                [name for name in columns if name not in retained],
                fitted,
                layouts,
                masked=pl.col(mask_column) if mask_column else pl.lit(False),
            )
            writer.add(retain_raw_columns(encoded, rows, raw_columns), {})
        prefix = metadata.preconditioning_image
        kind = dataset_tensor_kind(layouts)
        writer.publish(
            {
                **dict(metadata),
                "prediction_aligned_splits": [],
                "fit_split_indices": [],
                "window_lengths": None,
                "split_index": None,
                "split_ratios": None,
                "split_column": None,
                "split_values": None,
                "indexed_curriculum_columns": [],
                "indexed_passthrough": sorted(passthrough | raw_columns),
                "indexed_derived_features": [],
                "indexed_column_aliases": {},
                "depth_layouts": layouts,
                "tensor_payload_kind": kind,
                "tensor_payload_version": dataset_tensor_version(kind),
                "static_columns": static_columns,
                "static_features_path": "static.parquet"
                if static is not None
                else None,
                "raw_mask_column": mask_column,
                "mask_exempt_columns": sorted(retained) if mask_column else [],
                **MediaBinding(metadata.image_sources, prefix).metadata(inline=True),
            },
            feature_columns=columns,
            provenance=sequence_provenance,
            prediction=True,
        )
    return writer.prediction_view()


def resolve_inference_view(config):
    path = Path(config.project_root) / config.data_path if config.data_path else None
    if config.input_layout == "raw":
        table = (
            path is not None
            and path.is_file()
            and config.read_format in ("csv", "parquet")
        )
        if path is None or (not table and is_indexed_view(path)):
            raise ValueError("Raw inference requires a fresh input.path")
        return None
    view = IndexedView.load(path) if is_indexed_view(path) else None
    if config.input_layout == "indexed" and path is not None and view is None:
        raise ValueError("Indexed inference requires an indexed split manifest")
    if view is not None:
        view.validate_resources()
    return view


@contextmanager
def fresh_view_from_raw(
    config, *, required_columns=(), passthrough_columns=(), actions=None, raw_seed=False
):
    root = Path(config.project_root).resolve()
    raw_path = root / config.data_path
    with TemporaryDirectory(prefix="sequifier-inference-") as temporary:
        yield _prepare_inference(
            config,
            root=root,
            raw_path=raw_path,
            destination=Path(temporary) / "dataset",
            transient=True,
            metadata=config.dataset_metadata,
            read_format=config.read_format,
            required_columns=required_columns,
            passthrough_columns=passthrough_columns,
            actions=actions,
            raw_seed=raw_seed,
        )


def export_policy_metadata(config):
    from sequifier.planning.preprocessing import reconcile

    reconcile(config, write_policy_metadata, preview=False)
    return Path(config.run.project_root) / config.output_path


def write_policy_metadata(config):
    """Export the frozen contract of a policy trained before explicit preparation."""
    root = Path(config.run.project_root)
    metadata, _, _ = preparation_metadata(config)
    output = root / config.output_path
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(metadata.model_dump(mode="json"), stream, indent=2)
