"""Plan preprocessing at the publication boundary shared by each storage layout."""

import json
from contextlib import nullcontext
from pathlib import Path

from sequifier.config.column_names import INCOMING_ACTION_PRESENT
from sequifier.config.naming import resolve_run_seed
from sequifier.config.preprocess_config import (
    ExportMetadataConfig,
    PrepareInferenceConfig,
    PreprocessorModel,
    rollout_preprocessing_config,
)
from sequifier.config.sequence_import_config import (
    PreparePolicyConfig,
    SequenceImportConfig,
)
from sequifier.config.splits import SequencePreprocessingSettings
from sequifier.helpers import normalize_path
from sequifier.io.atomic import publish_directory
from sequifier.io.output_paths import require_public_destination
from sequifier.io.preprocessing_workspace import WORKSPACE_DIR, window_data_name
from sequifier.planning.artifacts import (
    RECEIPT_FORMAT,
    Decision,
    ProjectFiles,
    brief,
    compare_settings,
    differences,
    require_same_inputs,
    settings_snapshot,
)
from sequifier.planning.catalog import current_receipt, input_changes, publish
from sequifier.planning.ownership import (
    capture_outputs,
    publication_workspace,
    published,
)
from sequifier.planning.settings import declaration_order, portable_settings


def window_name(config):
    return window_data_name(config.preprocessing_data_path)


def destination(config):
    root = Path(config.run.project_root).resolve()
    if path := config.output_path:
        return root / path
    return root / "data" / window_name(config)


def sequence_inputs(source, project, binding, *, include_static=True):
    from sequifier.artifacts.dependencies import changed_groups, portable_groups
    from sequifier.trajectory.sources import resolve_source

    declaration = portable_settings(source.model_dump(mode="json"), project)
    if (
        binding.get("source") != declaration
        or binding.get("include_static") != include_static
        or any(changed_groups(binding.get("groups", {}), project))
    ):
        dependencies = resolve_source(
            source, project.root, include_static=include_static
        ).dependencies
        binding.update(
            source=declaration,
            include_static=include_static,
            groups=portable_groups(dependencies.selection(), project),
            files=sorted(project.name(p) for p in dependencies.identity),
        )
    return [project.path(p) for p in binding["files"]]


def input_files(config, project, binding):
    from sequifier.config.metadata import load_dataset_metadata
    from sequifier.io.images import is_timed_video, media_files
    from sequifier.io.prepare_inference import (
        is_sequence_input,
        prediction_static_fields,
        preparation_metadata,
    )
    from sequifier.preprocess import Preprocessor, _folder_input_files

    root = Path(config.run.project_root)
    files = []
    uses_static = True
    # Earlier producers could store non-finite values after casting, even
    # with inferred dtypes. Rebuilding also restores exact prediction actions.
    if isinstance(
        config, (PreprocessorModel, PreparePolicyConfig, PrepareInferenceConfig)
    ):
        binding["finite_stored_reals"] = True
    if isinstance(config, SequenceImportConfig) and any(
        field.active_when or field.lower is not None or field.upper is not None
        for field in config.policy_binding.actions.values()
    ):
        binding["checked_action_bounds_and_activity"] = True
    # Rebuild earlier projections that could discard the explicit reset flag.
    binding.pop("action_presence", None)
    if isinstance(config, (PreprocessorModel, PreparePolicyConfig)):
        frozen = (
            load_dataset_metadata(str(root / config.metadata_config_path))
            if config.metadata_config_path
            else None
        )
        if isinstance(config, PreparePolicyConfig):
            if config.depth_layouts or (frozen and frozen.depth_layouts):
                binding["action_presence"] = INCOMING_ACTION_PRESENT
        elif frozen and (frozen.arrival_action_columns or frozen.mask_exempt_columns):
            binding["action_presence"] = INCOMING_ACTION_PRESENT
    if isinstance(config, (PreparePolicyConfig, SequenceImportConfig)):
        files.extend(sequence_inputs(config.source, project, binding))
        if config.initialize_from:
            files.append(root / config.initialize_from)
    else:
        if isinstance(config, (PrepareInferenceConfig, ExportMetadataConfig)):
            metadata, model_files, actions = preparation_metadata(config)
            files.extend(model_files)
            # Rebuild earlier predictions that treated feedback as an observation.
            retained = {*metadata.mask_exempt_columns, *metadata.arrival_action_columns}
            if retained:
                binding["recorded_inputs"] = sorted(retained)
            else:
                binding.pop("recorded_inputs", None)
            if isinstance(config, ExportMetadataConfig):
                return files
            # Rebuild older views whose encoded reset values lost their nullness.
            auxiliary = config.action_columns or config.passthrough_columns
            if retained or auxiliary or actions:
                binding["action_presence"] = INCOMING_ACTION_PRESENT
            source = root / config.preprocessing_data_path
            sequence = is_sequence_input(source, config.read_format)
            uses_static = bool(
                prediction_static_fields(config, metadata, recorded=sequence)
            )
        else:
            source = Path(config.preprocessing_data_path)
            sequence = is_sequence_input(source, config.read_format)
        if sequence:
            from sequifier.config.policy_train_config import SequenceSourceConfig

            files.extend(
                sequence_inputs(
                    SequenceSourceConfig(manifest_path=str(source.absolute())),
                    project,
                    binding,
                    include_static=(not config.static_data_path and uses_static)
                    if isinstance(config, PrepareInferenceConfig)
                    else True,
                )
            )
        elif isinstance(config, PreprocessorModel):
            files.extend(Preprocessor(config).table_input_paths())
        elif source.is_dir():
            files.extend(
                _folder_input_files(
                    str(source),
                    config.read_format or "",
                    (
                        root / config.static_data_path
                        if config.static_data_path
                        else None,
                        destination(config),
                    ),
                )
            )
        else:
            files.append(source)
    if isinstance(config, SequenceImportConfig):
        return files
    if config.metadata_config_path:
        files.append(root / config.metadata_config_path)
    if uses_static and config.static_data_path:
        files.append(normalize_path(config.static_data_path, str(root)))
    if isinstance(config, PrepareInferenceConfig):
        locations = [
            *config.image_paths.values(),
            *(config.preconditioning_image_paths or {}).values(),
        ]
    else:
        from sequifier.io.feature_fitting import precomputed_map_paths

        files.extend(precomputed_map_paths(root, config.use_precomputed_maps).values())
        locations = [source.path for source in config.image_sources.values()]
        if prefix := config.preconditioning_image:
            locations.extend((prefix.paths or {}).values())
    # Rebuild earlier timed video selections, including already embedded frames.
    binding.pop("timed_video_alignment", None)
    for location in filter(None, locations):
        media = media_files(location, str(root))
        files.extend(media)
        if any(is_timed_video(path) for path in media):
            binding["timed_video_alignment"] = "us"
    return files


def window_outputs(config, metadata):
    root = Path(config.run.project_root)
    yield metadata
    values = json.loads(metadata.read_bytes())
    for path in values["split_paths"]:
        split = Path(normalize_path(path, str(root)))
        yield split
        if split.is_dir():
            manifest = split / "metadata.json"
            yield manifest
            for shard in json.loads(manifest.read_bytes())["batch_files"]:
                yield split / shard["path"]
    if path := values.get("static_features_path"):
        yield root / path
    for source in values.get("image_sources", {}).values():
        if path := source.get("time_index_path"):
            yield root / path
        for path in source.get("video_index_paths", {}).values():
            yield root / path


def directory_members(path):
    """Only replace a previously published dataset's own files."""
    if (path / "dataset.json").is_file():
        manifest = json.loads((path / "dataset.json").read_bytes())
        if manifest.get("format") == "sequifier.indexed-sequences":
            return [path / name for name in ["dataset.json", *manifest["members"]]]
    if (path / "manifest.json").is_file():
        manifest = json.loads((path / "manifest.json").read_bytes())
        if manifest.get("format") == "sequifier.sequence-data":
            from sequifier.trajectory.manifest import sequence_files

            return list(sequence_files(path / "manifest.json"))
    return []


def settings_for(config, project, authored=None):
    indexed = isinstance(config, PreprocessorModel) and config.storage == "indexed"
    effective = config.model_dump(mode="json")
    runtime = []
    if (
        isinstance(config, SequencePreprocessingSettings)
        and config.metadata_config_path
    ):
        # Older receipts recorded the configured flag even when the encoder
        # always used the fitted setting. Record which source controls it.
        effective["normalization_source"] = (
            "metadata" if config.inherits_normalization else "config"
        )
        if config.inherits_normalization:
            del effective["normalize_real_columns"]
        runtime.append("settings.normalization_source")
    if indexed:
        for field in (
            "write_format",
            "merge_output",
            "batches_per_file",
            "allow_sequence_splitting",
            "process_by_file",
        ):
            del effective[field]
    if isinstance(config, PreparePolicyConfig) or indexed:
        effective["window_stride"] = config.resolved_window_stride
    if authored is None:
        authored = config.model_dump(mode="json", exclude_unset=True)
    seed = getattr(config.run, "reproducibility", None)
    if seed and (
        seed._requested_random
        or authored.get("run", {}).get("reproducibility", {}).get("seed") == "random"
    ):
        effective["run"]["reproducibility"]["seed"] = "random"
        authored.setdefault("run", {}).setdefault("reproducibility", {})["seed"] = (
            "random"
        )
    if isinstance(config, (PreparePolicyConfig, PrepareInferenceConfig)) or indexed:
        del effective["run"]["execution"]["data_loading"]["num_workers"]
    elif isinstance(config, PreprocessorModel) and not config.num_workers:
        from multiprocessing import cpu_count

        effective["run"]["execution"]["data_loading"]["num_workers"] = cpu_count()
        runtime.append("settings.run.execution.data_loading.num_workers")
    return settings_snapshot(
        portable_settings(authored, project),
        declaration_order(
            portable_settings(effective, project),
            {"splits", "actions", "feedback", "image_sources", "depth_layouts"},
        ),
        runtime=runtime,
    )


def preprocessing_decision(config, dest, saved, settings, inputs, windows, project):
    warnings = ()
    if not saved:
        reason = "no preprocessing receipt"
    elif "mask_column" in (previous := saved["settings"]["authored"]) and previous.get(
        "operation"
    ) in {"prepare_policy", "import_sequences"}:
        # The old request cannot be replayed under the source-only mask contract.
        reason = "policy mask settings moved to source.mask_column"
    else:

        def replay(authored):
            values = {
                **authored,
                "run": {**authored.get("run", {}), "project_root": str(project.root)},
            }
            from sequifier.config.command_ownership import bind_request_seed
            from sequifier.config.preprocess_config import resolve_preprocessing_request

            if (
                values.get("operation") in {"prepare_policy", "import_sequences"}
                and "preprocessing_data_path" in values
            ):
                # Replay a folder or manifest binding as it existed at production.
                values.pop("preprocessing_data_path")
                frozen = saved["selection"]["source"]
                source = dict(values.get("source", {}))
                source.update(
                    {
                        k: frozen[k]
                        for k in (
                            "paths",
                            "manifest_path",
                            "split",
                            "metadata_config_path",
                        )
                        if frozen.get(k)
                    }
                )
                values["source"] = source
            replayed = resolve_preprocessing_request(
                bind_request_seed(values, saved["seed"]), "recorded request"
            )
            return settings_for(replayed, project, authored)["effective"]

        reason, warnings = compare_settings(saved["settings"], settings, replay)
        if changed := input_changes(project, saved["inputs"], inputs):
            reason = f"source changed: {brief(changed)}" + (
                f"; {reason}" if reason else ""
            )
        outputs = saved["outputs"]
        if not reason and (missing := differences(outputs, project.inventory(outputs))):
            reason = f"output missing or changed: {brief(missing)}"
        if not reason:
            return Decision("skip", warnings=warnings)
    splits = getattr(config, "splits", {})
    source = getattr(config, "preprocessing_data_path", None) or brief(inputs)
    details = [f"Source {source}"]
    if splits:
        details.append("Splits " + brief(splits))
    details.append(f"Output {dest}")
    if isinstance(config, SequenceImportConfig):
        details.append(
            "manifest.json, part-*.parquet and optional sequence-metadata.parquet"
        )
    elif not windows and not isinstance(config, ExportMetadataConfig):
        details.append(
            "dataset.json, items-*.parquet and optional static or media files"
        )
    if windows and isinstance(config, PreprocessorModel):
        details.append("metadata.json and optional static or media files")
        details.append(
            "Split files "
            + brief(
                f"{window_name(config)}-split{i}"
                + (f".{config.write_format}" if config.merge_output else "")
                for i in range(len(splits))
            )
        )
    return Decision(
        getattr(
            config,
            "operation",
            "prepare windows" if windows else "prepare indexed sequences",
        ).replace("_", " "),
        reason,
        tuple(details),
        warnings,
    )


def validate_destination(dest, inputs, *, directory, replacing):
    if dest.is_symlink():
        raise ValueError(f"Preprocessing destination is a symbolic link: {dest}")
    if any(
        Path(p).resolve() == dest.resolve()
        or (directory and dest.resolve() in Path(p).resolve().parents)
        for p in inputs
    ):
        raise ValueError(f"Preprocessing destination overlaps an input: {dest}")
    if dest.exists() and (not replacing or directory != dest.is_dir()):
        raise FileExistsError(dest)


def source_inventory(config, binding):
    project = ProjectFiles(config.run.project_root)
    paths = [Path(p).absolute() for p in input_files(config, project, binding)]
    if isinstance(config, (PreprocessorModel, PrepareInferenceConfig)):
        source = Path(config.preprocessing_data_path)
        if isinstance(config, PrepareInferenceConfig):
            source = project.path(source)
        if source.is_dir():
            paths.append(source.absolute())
    return project.require(paths)


def verify_inputs(config, inputs):
    require_same_inputs(
        inputs,
        source_inventory(config, {}),
        "Preprocessing inputs changed during execution",
        strict=True,
    )


def prepare_rollout(source, config_path, seed, directory, *, reuse=False):
    """Fit and window a collected sequence in its consumer's workspace."""
    from sequifier.preprocess import _execute_preprocessing

    project = source.dependencies.project
    config_files = []
    config = rollout_preprocessing_config(
        config_path,
        project.path(source.declaration.manifest_path),
        directory,
        project.root,
        seed,
        config_files,
    )
    inputs = source_inventory(config, {})
    if reuse:
        import hashlib

        # The workspace is scoped to one run. Compare resolved settings, including
        # split order, and all observed inputs except the recipe's own filename.
        effective = settings_for(config, project)["effective"]
        key = json.dumps([effective, seed, inputs], sort_keys=True).encode()
        directory = directory / hashlib.sha256(key).hexdigest()
        config = config.model_copy(update={"output_path": str(directory)})
    inputs.update(project.require(config_files))
    if not reuse or not (directory / "dataset.json").is_file():
        _execute_preprocessing(config)
    return directory / "dataset.json", {
        str(project.path(name)): stamp for name, stamp in inputs.items()
    }


def replace_publication(config, execute, dest, inputs):
    """Publish the completed output, then discard the previous directory as a unit."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with publication_workspace(dest, WORKSPACE_DIR) as work:
        stage = Path(work) / dest.name
        replacement = config.model_copy(update={"output_path": str(stage)})
        if isinstance(
            replacement,
            (PreprocessorModel, PrepareInferenceConfig, PreparePolicyConfig),
        ):
            replacement._published_directory = dest
        execute(replacement)
        verify_inputs(config, inputs)
        if stage.is_dir():
            publish_directory(stage, dest)
        else:
            stage.replace(dest)
            published([dest])


def reconcile(
    config,
    execute,
    *,
    preview,
    authored=None,
    config_path=None,
    config_files=(),
    lineage=None,
    expected_inputs=None,
):
    dest = destination(config).absolute()
    require_public_destination(dest)
    if WORKSPACE_DIR in dest.parts:
        raise ValueError(f"Reserved preprocessing destination: {dest}")
    control = dest.parent / WORKSPACE_DIR
    record_path = control / f"{dest.name}.run.json"
    windows = isinstance(config, PreprocessorModel) and config.storage == "windows"
    directory = not isinstance(config, ExportMetadataConfig)
    with (
        nullcontext()
        if preview
        else capture_outputs(config.run.project_root, config_path, [dest])
    ):
        project = ProjectFiles(config.run.project_root)
        saved = (
            current_receipt(
                project.root, record_path, "preprocess", recover=not preview
            )
            or {}
        )
        settings = settings_for(config, project, authored)
        if preview and lineage:
            lineage.bind(
                project,
                project.require(config_files),
                saved,
                destination=dest,
                declared=(
                    getattr(config, "preprocessing_data_path", None),
                    getattr(config, "metadata_config_path", None),
                    getattr(config, "model_path", None),
                ),
            )
        reproducibility = getattr(config.run, "reproducibility", None)
        binding = dict(saved["selection"]) if saved else {}
        inputs = source_inventory(config, binding)
        if expected_inputs is not None and inputs != expected_inputs:
            raise ValueError(
                "Preprocessing inputs changed while selecting the publication"
            )
        decision = preprocessing_decision(
            config, dest, saved, settings, inputs, windows, project
        )
        if saved and binding != saved["selection"] and decision.action == "skip":
            decision = Decision(
                "prepare",
                "source selection, storage requirements or input validation changed",
                warnings=decision.warnings,
            )
        if preview and lineage:
            decision = lineage.check(inputs, decision)
        show = lineage.show if preview and lineage else lambda d: d.show("preprocess")
        if decision.action == "skip":
            show(decision)
            return
        validate_destination(
            dest,
            [project.path(p) for p in inputs],
            directory=directory,
            replacing=bool(saved),
        )
        show(decision)
        if preview:
            if lineage and lineage.plan.overview:
                return
            from sequifier.planning.dependencies import publication_notice

            publication_notice(
                config.run.project_root,
                [dest],
                members=[project.path(p) for p in saved.get("outputs", ())],
                recorded=[dest] if saved.get("outputs") else [],
            )
            return
        # The CLI binds "random" to a placeholder during planning. Programmatic
        # requests already drew their seed when the configuration was validated.
        if (
            authored is not None
            and reproducibility is not None
            and settings["effective"]["run"]["reproducibility"]["seed"] == "random"
        ):
            reproducibility.seed = resolve_run_seed("random")
        record = {
            "format": RECEIPT_FORMAT,
            "stage": "preprocess",
            "config_files": project.require(config_files),
            "selection": binding,
            "settings": settings,
            "seed": reproducibility.seed if reproducibility else None,
            "inputs": inputs,
        }
        record["settings"]["resolved"] = portable_settings(
            config.model_dump(mode="json"), project
        )
        replace_publication(config, execute, dest, inputs)
        if directory:
            metadata = dest / ("metadata.json" if windows else "dataset.json")
            paths = (
                list(window_outputs(config, metadata))
                if windows
                else directory_members(dest)
            )
            record["destination_observation"] = project.require([dest])[
                project.name(dest)
            ]
        else:
            metadata = dest
            paths = [dest]
        outputs = project.inventory(paths)
        if not outputs or not all(outputs.values()):
            raise ValueError(f"Preprocessing did not produce all outputs for {dest}")
        if metadata.is_file():
            values = json.loads(metadata.read_bytes())
            if values.get("format") == "sequifier.indexed-sequences":
                record["indexed_splits"] = {
                    project.name(metadata): list(values["splits"])
                }
            else:
                record["splits"] = [
                    name
                    for path in values.get("split_paths", ())
                    if (name := project.name(project.root / path)) in outputs
                ]
        publish(project.root, record_path, dest, {**record, "outputs": outputs})
