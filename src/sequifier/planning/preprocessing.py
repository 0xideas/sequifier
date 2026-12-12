"""Plan preprocessing at the publication boundary shared by each storage layout."""

import hashlib
import json
import shutil
from contextlib import nullcontext
from pathlib import Path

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
from sequifier.helpers import normalize_path
from sequifier.io.atomic import destination_lock
from sequifier.io.output_paths import require_public_destination
from sequifier.io.preprocessing_workspace import (
    WORKSPACE_DIR,
    partial_directory,
    window_data_name,
)
from sequifier.planning.artifacts import (
    RECEIPT_FORMAT,
    Decision,
    ProjectFiles,
    brief,
    compare_settings,
    differences,
    files_under,
    settings_snapshot,
)
from sequifier.planning.catalog import (
    current_receipt,
    input_changes,
    publish,
    write_journal,
)
from sequifier.planning.ownership import capture_outputs, published
from sequifier.planning.settings import declaration_order, portable_settings


def window_name(config):
    return window_data_name(config.preprocessing_data_path)


def window_destinations(config):
    data = Path(config.project_root).absolute() / "data"
    name = window_name(config)
    yield data / f"{name}-temp"
    for suffix in (
        "static.parquet",
        "image-time-index.parquet",
        "video-indexes",
    ):
        yield data / f"{name}-{suffix}"
    extension = "." + config.write_format if config.merge_output else ""
    for index in range(len(config.splits)):
        yield data / f"{name}-split{index}{extension}"


def destination(config):
    root = Path(config.run.project_root).resolve()
    if path := getattr(config, "indexed_output_path", None) or getattr(
        config, "output_path", None
    ):
        return root / path
    return root / "configs/metadata_configs" / f"{window_name(config)}.json"


def sequence_inputs(source, project, binding):
    from sequifier.artifacts.dependencies import changed_groups, portable_groups
    from sequifier.trajectory.sources import resolve_source

    declaration = portable_settings(source.model_dump(mode="json"), project)
    if binding.get("source") != declaration or any(
        changed_groups(binding.get("groups", {}), project)
    ):
        dependencies = resolve_source(source, project.root).dependencies
        binding.update(
            source=declaration,
            groups=portable_groups(dependencies.selection(), project),
            files=sorted(
                project.name(p)
                for p in dependencies.identity.keys() - dependencies.validation_only
            ),
        )
    return [project.path(p) for p in binding["files"]]


def input_files(config, project, binding):
    from sequifier.io.images import media_files
    from sequifier.io.prepare_inference import is_sequence_input
    from sequifier.preprocess import Preprocessor, _folder_input_files

    root = Path(config.run.project_root)
    if isinstance(config, ExportMetadataConfig):
        return [root / config.model_path]
    files = []
    if isinstance(config, (PreparePolicyConfig, SequenceImportConfig)):
        files.extend(sequence_inputs(config.source, project, binding))
        if config.initialize_from:
            files.append(root / config.initialize_from)
    else:
        source = Path(config.preprocessing_data_path)
        if isinstance(config, PrepareInferenceConfig):
            source = root / source
        if is_sequence_input(source, config.read_format):
            from sequifier.config.policy_train_config import SequenceSourceConfig

            files.extend(
                sequence_inputs(
                    SequenceSourceConfig(manifest_path=str(source.absolute())),
                    project,
                    binding,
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
    if config.static_data_path:
        files.append(normalize_path(config.static_data_path, str(root)))
    if isinstance(config, PrepareInferenceConfig):
        locations = [
            *config.image_paths.values(),
            *(config.preconditioning_image_paths or {}).values(),
        ]
    else:
        if (
            isinstance(config, PreprocessorModel)
            or config.use_precomputed_maps is not None
        ):
            files.extend((root / "configs/id_maps").glob("*.json"))
        locations = [source.path for source in config.image_sources.values()]
        if prefix := config.preconditioning_image:
            locations.extend((prefix.paths or {}).values())
    for location in filter(None, locations):
        files.extend(media_files(location, str(root)))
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
            return [
                path / "manifest.json",
                path / manifest["sequence_metadata"]["path"],
                *(path / shard["path"] for shard in manifest["shards"]),
            ]
    return []


def settings_for(config, project, authored=None):
    sequence_index = (
        isinstance(config, PreprocessorModel)
        and config.indexed_output_path is not None
        and config.read_format == "sequence"
    )
    effective = config.model_dump(mode="json", exclude={"reprocess"})
    if sequence_index:
        # A committed manifest is rendered as one table into indexed storage.
        for field in (
            "write_format",
            "merge_output",
            "batches_per_file",
            "allow_sequence_splitting",
            "process_by_file",
        ):
            del effective[field]
    if isinstance(config, PreparePolicyConfig) or sequence_index:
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
    runtime = []
    if isinstance(config, PreparePolicyConfig) or (
        sequence_index and not config.depth_layouts
    ):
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
        outputs = saved.get("outputs", {})
        if not reason and not outputs:
            reason = "interrupted preprocessing"
        elif not reason and (
            missing := differences(outputs, project.inventory(outputs))
        ):
            reason = f"output missing or changed: {brief(missing)}"
        if not reason:
            return Decision("skip", warnings=warnings)
    splits = getattr(config, "splits", {})
    source = getattr(config, "preprocessing_data_path", None) or brief(inputs)
    details = [f"Source {source}"]
    if splits:
        details.append("Splits " + brief(splits))
    details.append(f"Output {dest}")
    if windows:
        details.append(
            "Split files "
            + brief(
                f"{window_name(config)}-split{i}"
                + (f".{config.write_format}" if config.merge_output else "")
                for i in range(len(splits))
            )
        )
    return Decision(
        getattr(config, "operation", "prepare windows").replace("_", " "),
        reason,
        tuple(details),
        warnings,
    )


def validate_destination(dest, inputs, owned, *, directory, exclusive):
    if dest.is_symlink():
        raise ValueError(f"Preprocessing destination is a symbolic link: {dest}")
    if any(
        Path(p).resolve() == dest.resolve()
        or (directory and dest.resolve() in Path(p).resolve().parents)
        for p in inputs
    ):
        raise ValueError(f"Preprocessing destination overlaps an input: {dest}")
    if directory and dest.is_dir():
        foreign = set(map(str, files_under([dest]))) - owned
        if foreign:
            raise FileExistsError(
                f"Preprocessing destination contains unrelated files: {brief(sorted(foreign))}"
            )
    elif dest.exists() and (directory or exclusive):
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
    if differences(inputs, source_inventory(config, {}), strict=True):
        raise ValueError("Preprocessing inputs changed during execution")


def prepare_rollout(source, config_path, seed):
    """Publish one indexed dataset for this commit and effective preparation recipe."""
    from sequifier.preprocess import _execute_preprocessing

    project = source.dependencies.project
    manifest = project.path(source.declaration.manifest_path)
    # The producer pins its manifest at <collection>/commits/<commit>/manifest.json.
    directory = manifest.parents[2] / "prepared" / manifest.parent.name
    config_files = []
    config = rollout_preprocessing_config(
        config_path, manifest, directory, project.root, seed, config_files
    )
    config_versions = project.require(config_files)
    inputs = source_inventory(config, {})
    pinned = {project.name(path) for path in source.dependencies.identity}
    external = {name: stamp for name, stamp in inputs.items() if name not in pinned}
    settings = settings_for(config, project)["effective"]
    del settings["indexed_output_path"]
    recipe = json.dumps([settings, external], sort_keys=True, separators=(",", ":"))
    output = directory / hashlib.sha256(recipe.encode()).hexdigest()
    config = config.model_copy(update={"indexed_output_path": str(output)})
    reconcile(
        config,
        _execute_preprocessing,
        preview=False,
        config_files=config_files,
        expected_inputs=inputs,
    )
    dependencies = {
        str(project.path(p)): stamp for p, stamp in (inputs | config_versions).items()
    }
    return output / "metadata.json", dependencies


def replace_publication(config, execute, dest, stage, record_path, pending):
    """Build alongside an existing dataset and retain it if its replacement fails."""
    backup = stage.parent / f"{dest.name}.previous"
    if stage.is_dir():
        shutil.rmtree(stage)
    elif stage.exists():
        stage.unlink()
    field = (
        "indexed_output_path"
        if getattr(config, "indexed_output_path", None)
        else "output_path"
    )
    replacement = config.model_copy(update={field: str(stage)})
    if isinstance(
        replacement, (PreprocessorModel, PrepareInferenceConfig, PreparePolicyConfig)
    ):
        replacement._published_directory = dest.resolve()
    execute(replacement)
    verify_inputs(config, pending["inputs"])
    if stage.is_dir():
        # A retry must recognize the new members if it stops just after the swap.
        members = {
            ProjectFiles(config.run.project_root).name(dest / path.relative_to(stage))
            for path in directory_members(stage)
        }
        write_journal(
            config.run.project_root,
            record_path,
            {**pending, "owned": sorted(members.union(pending["owned"]))},
        )
    if dest.is_dir():
        if backup.exists():
            shutil.rmtree(backup)
        dest.rename(backup)
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        stage.replace(dest)
        published([dest])
        if dest.is_dir():
            published(dest.rglob("*"))
    except BaseException:
        if backup.exists():
            backup.rename(dest)
        raise
    if backup.exists():
        shutil.rmtree(backup)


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
    windows = isinstance(config, PreprocessorModel) and not config.indexed_output_path
    directory = not windows and not isinstance(config, ExportMetadataConfig)
    stage = control / f"{dest.name}.replacement"
    locations = [stage, partial_directory(stage), control / f"{dest.name}.previous"]
    if not directory and not dest.is_dir():
        locations.append(dest)
    if windows:
        locations.extend(window_destinations(config))
    with (
        nullcontext()
        if preview
        else capture_outputs(
            config.run.project_root, config_path, locations, lock=destination_lock(dest)
        )
    ):
        project = ProjectFiles(config.run.project_root)
        saved = (
            current_receipt(
                project.root, record_path, "preprocess", recover=not preview
            )
            or {}
        )
        backup = control / f"{dest.name}.previous"
        if not preview and backup.exists() and not dest.exists():
            backup.rename(dest)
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
        if (
            saved
            and binding != saved["selection"]
            and (
                decision.action == "skip"
                or decision.reason == "interrupted preprocessing"
            )
        ):
            decision = Decision(
                "prepare",
                "source membership or shard order changed",
                warnings=decision.warnings,
            )
        if preview and lineage:
            decision = lineage.check(inputs, decision)
        show = lineage.show if preview and lineage else lambda d: d.show("preprocess")
        if decision.action == "skip":
            show(decision)
            return
        owned = {
            str(project.path(p)) for p in saved.get("outputs") or saved.get("owned", [])
        }
        validate_destination(
            dest,
            [project.path(p) for p in inputs],
            owned,
            directory=directory,
            exclusive=not saved,
        )
        if isinstance(config, PreprocessorModel) and not config.indexed_output_path:
            for path in window_destinations(config):
                if saved and path.name == f"{window_name(config)}-temp":
                    continue
                if path.exists() and (not saved or saved.get("outputs")):
                    unowned = [p for p in files_under([path]) if str(p) not in owned]
                    if unowned:
                        raise FileExistsError(
                            f"Unowned preprocessing output: {brief(unowned)}"
                        )
        show(decision)
        if preview:
            if lineage and lineage.plan.overview:
                return
            from sequifier.planning.dependencies import publication_notice

            publication_notice(
                config.run.project_root,
                [dest],
                members=owned,
                recorded=[dest] if saved.get("outputs") else [],
            )
            return
        record = {
            "format": RECEIPT_FORMAT,
            "stage": "preprocess",
            "config_files": project.require(config_files),
            "selection": binding,
            "settings": settings,
            "seed": reproducibility.seed if reproducibility else None,
            "inputs": inputs,
        }
        # Preserve partial work for an unchanged interrupted computation.
        reset = not saved or decision.reason != "interrupted preprocessing"
        if (
            reproducibility
            and settings["effective"]["run"]["reproducibility"]["seed"] == "random"
        ):
            from sequifier.config.naming import resolve_run_seed

            record["seed"] = reproducibility.seed = (
                resolve_run_seed("random") if reset else saved["seed"]
            )
        discard_partial = reset or getattr(config, "reprocess", False)
        if not reset and decision.warnings:
            values = saved["settings"]["resolved"]
            config = type(config).model_validate(
                {**values, "run": {**values["run"], "project_root": str(project.root)}}
            )
            if producing_seed := getattr(config.run, "reproducibility", None):
                producing_seed.seed = saved["seed"]
            record["settings"] = saved["settings"]
        if reset or not decision.warnings:
            record["settings"]["resolved"] = portable_settings(
                config.model_dump(mode="json"), project
            )
        if isinstance(config, PreprocessorModel) and windows:
            config = config.model_copy()
            config._owned_window_outputs = {Path(path) for path in owned}
        if windows or directory:
            scratch = (
                project.root / "data" / f"{window_name(config)}-temp"
                if windows
                else partial_directory(stage)
            )
            # Clear superseded work before a retry can see the new request's receipt.
            if discard_partial and scratch.exists():
                location = scratch.resolve()
                if any(
                    project.path(name).resolve().is_relative_to(location)
                    for name in inputs
                ):
                    raise ValueError(
                        f"Preprocessing workspace overlaps an input: {scratch}"
                    )
                shutil.rmtree(scratch)
        pending = {**record, "owned": sorted(project.name(p) for p in owned)}
        write_journal(project.root, record_path, pending)
        if directory or (not windows and dest.exists()):
            replace_publication(config, execute, dest, stage, record_path, pending)
        else:
            execute(config)
            verify_inputs(config, inputs)
        paths = [dest]
        if directory:
            paths = directory_members(dest)
        elif windows:
            paths = list(window_outputs(config, dest))
        if directory:
            record["destination_observation"] = project.require([dest])[
                project.name(dest)
            ]
        outputs = project.inventory(paths)
        if not outputs or not all(outputs.values()):
            raise ValueError(f"Preprocessing did not produce all outputs for {dest}")
        if windows:
            old_index = (
                project.root
                / "data"
                / f"{window_name(config)}-image-time-index.parquet"
            )
            name = project.name(old_index)
            if str(old_index) in owned and name not in outputs and name not in inputs:
                old_index.unlink(missing_ok=True)
        metadata = dest / "metadata.json" if directory else dest
        if metadata.is_file():
            values = json.loads(metadata.read_bytes())
            split_root = dest if directory else project.root
            record["splits"] = [
                name
                for path in values.get("split_paths", ())
                if (name := project.name(split_root / path)) in outputs
            ]
            record["fitted"] = {
                key: values[key]
                for key in (
                    "column_data_types",
                    "n_classes",
                    "id_maps",
                    "selected_columns_statistics",
                    "cardinality_config",
                )
                if key in values
            }
        publish(project.root, record_path, dest, {**record, "outputs": outputs})
