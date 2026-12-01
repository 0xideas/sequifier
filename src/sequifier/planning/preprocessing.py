"""Plan preprocessing at the publication boundary shared by each storage layout."""

import json
import shutil
from contextlib import nullcontext
from pathlib import Path

from sequifier.config.preprocess_config import (
    ExportMetadataConfig,
    PrepareInferenceConfig,
    PreprocessorModel,
)
from sequifier.config.sequence_import_config import (
    PreparePolicyConfig,
    SequenceImportConfig,
)
from sequifier.fingerprints import fingerprint, reuse_checksums
from sequifier.helpers import normalize_path
from sequifier.io.atomic import file_lock, write_json_atomic
from sequifier.io.preprocessing_workspace import WORKSPACE_DIR
from sequifier.planning.artifacts import (
    Decision,
    brief,
    differences,
    files_under,
    observe,
    read_record,
)


def window_name(config):
    source = Path(config.preprocessing_data_path)
    return source.parent.name if source.name == "manifest.json" else source.stem


def destination(config):
    root = Path(config.run.project_root).resolve()
    if path := getattr(config, "indexed_output_path", None) or getattr(
        config, "output_path", None
    ):
        return root / path
    return root / "configs/metadata_configs" / f"{window_name(config)}.json"


def input_files(config, validation_only=None):
    from sequifier.io.images import media_files
    from sequifier.io.prepare_inference import is_sequence_input
    from sequifier.preprocess import Preprocessor, _folder_input_files

    root = Path(config.run.project_root)
    if isinstance(config, ExportMetadataConfig):
        return [root / config.model_path]
    files = []
    if isinstance(config, (PreparePolicyConfig, SequenceImportConfig)):
        dependencies = config.resolved_source().dependencies
        files.extend(dependencies.identity)
        if validation_only is not None:
            validation_only.update(dependencies.validation_only)
        if config.initialize_from:
            files.append(root / config.initialize_from)
    else:
        source = Path(config.preprocessing_data_path)
        if isinstance(config, PrepareInferenceConfig):
            source = root / source
        if is_sequence_input(source, config.read_format):
            from sequifier.config.policy_train_config import SequenceSourceConfig
            from sequifier.trajectory.sources import resolve_source

            files.extend(
                resolve_source(
                    SequenceSourceConfig(manifest_path=str(source.resolve()))
                ).dependencies.identity
            )
        elif isinstance(config, PreprocessorModel):
            files.extend(Preprocessor(config).table_input_paths())
        elif source.is_dir():
            files.extend(
                _folder_input_files(
                    str(source),
                    config.read_format or "",
                    exclude_directory=destination(config),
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
        yield from files_under([normalize_path(path, str(root))])
    for key in ("source_observations_path", "static_features_path"):
        if path := values.get(key):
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
            return [path / name for name in ["dataset.json", *manifest["checksums"]]]
    if (path / "manifest.json").is_file():
        manifest = json.loads((path / "manifest.json").read_bytes())
        if manifest.get("format") == "sequifier.sequence-data":
            return [
                path / "manifest.json",
                path / manifest["sequence_metadata"]["path"],
                *(path / shard["path"] for shard in manifest["shards"]),
            ]
    return []


def legacy_indexed(config, dest, inputs):
    """An existing indexed publication identifies both its preparation and every split."""
    from sequifier.io.preprocessing_workspace import preparation_identity

    if (
        not isinstance(config, (PreprocessorModel, PreparePolicyConfig))
        or not config.indexed_output_path
    ):
        return False
    manifest = read_record(dest / "dataset.json")
    if not manifest or manifest.get("format") != "sequifier.indexed-sequences":
        return False
    previous = manifest.get("provenance", {}).get("preparation")
    if not previous:
        return False
    ordered, exclude = {}, {}
    if isinstance(config, PreparePolicyConfig):
        ordered = {
            "action_order": list(config.policy_binding.actions),
            "feedback_order": list(config.policy_binding.feedback),
        }
        exclude = config.execution_exclusion()
    checksums = {str(Path(p).resolve()): v["sha256"] for p, v in inputs.items() if v}
    effective, expected = preparation_identity(
        config, checksums, previous, exclude, ordered
    )
    if config.run.reproducibility._requested_random:
        config.run.reproducibility.seed = effective.run.reproducibility.seed
    if expected != previous:
        return False
    files = observe(dest / name for name in manifest["checksums"])
    return all(
        value
        and value["sha256"] == manifest["checksums"][str(Path(path).relative_to(dest))]
        for path, value in files.items()
    )


def preprocessing_decision(config, dest, saved, signature, inputs, windows):
    if not saved:
        if legacy_indexed(config, dest, inputs):
            return Decision("skip")
        reason = "no verified preprocessing record"
    elif changed := differences(saved["inputs"], inputs):
        reason = f"source changed: {brief(changed)}"
    elif signature != saved["settings"]:
        reason = "preprocessing settings changed"
    elif not (outputs := saved.get("outputs")):
        reason = "interrupted preprocessing"
    elif missing := differences(outputs, observe(outputs, outputs)):
        reason = f"output missing or changed: {brief(missing)}"
    else:
        return Decision("skip")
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
        if not owned:
            owned.update(str(p) for p in directory_members(dest))
        foreign = set(map(str, files_under([dest]))) - owned
        if foreign:
            raise FileExistsError(
                f"Preprocessing destination contains unrelated files: {brief(sorted(foreign))}"
            )
    elif dest.exists() and (directory or exclusive):
        raise FileExistsError(dest)


def verify_inputs(config, inputs):
    with reuse_checksums(inputs):
        if differences(inputs, observe(input_files(config), inputs)):
            raise ValueError("Preprocessing inputs changed during execution")


def replace_publication(config, execute, dest, control, record_path, pending):
    """Build alongside an existing dataset and retain it if its replacement fails."""
    stage = control / f"{dest.name}.replacement"
    backup = control / f"{dest.name}.previous"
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
    if isinstance(replacement, (PreprocessorModel, PrepareInferenceConfig)):
        replacement._published_directory = dest.resolve()
    execute(replacement)
    verify_inputs(config, pending["inputs"])
    if stage.is_dir():
        # A retry must recognize the new members if it stops just after the swap.
        members = {
            str(dest / path.relative_to(stage)) for path in directory_members(stage)
        }
        write_json_atomic(
            record_path, {**pending, "owned": sorted(members.union(pending["owned"]))}
        )
    if dest.is_dir():
        if backup.exists():
            shutil.rmtree(backup)
        dest.rename(backup)
    try:
        stage.replace(dest)
    except BaseException:
        if backup.exists():
            backup.rename(dest)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def reconcile(config, execute, *, preview):
    dest = destination(config).absolute()
    if WORKSPACE_DIR in dest.parts:
        raise ValueError(f"Reserved preprocessing destination: {dest}")
    control = dest.parent / WORKSPACE_DIR
    record_path = control / f"{dest.name}.run.json"
    windows = isinstance(config, PreprocessorModel) and not config.indexed_output_path
    directory = not windows and not isinstance(config, ExportMetadataConfig)
    with nullcontext() if preview else file_lock(control / f"{dest.name}.run.lock"):
        saved = read_record(record_path) or {}
        backup = control / f"{dest.name}.previous"
        if not preview and backup.exists() and not dest.exists():
            backup.rename(dest)
        excluded = (
            config.execution_exclusion()
            if isinstance(config, PreparePolicyConfig)
            else {}
        )
        settings = config.model_dump(
            mode="json", exclude={"reprocess": True, **excluded}
        )
        reproducibility = getattr(config.run, "reproducibility", None)
        if reproducibility and reproducibility._requested_random:
            settings["run"]["reproducibility"]["seed"] = "random"
            if saved.get("seed") is not None:
                reproducibility.seed = saved["seed"]
        # Split and action declaration order affects the stored representation.
        signature = fingerprint(json.dumps(settings))
        validation_only = set()
        with reuse_checksums(saved.get("inputs")):
            inputs = observe(input_files(config, validation_only), saved.get("inputs"))
        if absent := [name for name, digest in inputs.items() if not digest]:
            raise FileNotFoundError(f"Missing preprocessing input: {brief(absent)}")
        decision = preprocessing_decision(
            config, dest, saved, signature, inputs, windows
        )
        if decision.action == "skip":
            decision.show("preprocess")
            return
        owned = set(saved.get("outputs") or saved.get("owned", []))
        validate_destination(
            dest,
            inputs,
            owned,
            directory=directory,
            exclusive=isinstance(config, ExportMetadataConfig) and not saved,
        )
        decision.show("preprocess")
        if preview:
            from sequifier.planning.dependencies import publication_notice

            publication_notice(
                config.run.project_root,
                [dest],
                members=owned,
                recorded=[dest] if saved.get("outputs") else [],
            )
            return
        record = {
            "validation_only": sorted(validation_only),
            "settings": signature,
            "seed": reproducibility.seed if reproducibility else None,
            "inputs": inputs,
        }
        # Preserve partial work for an unchanged interrupted computation.
        reset = saved and (
            signature != saved["settings"]
            or differences(saved["inputs"], inputs)
            or saved.get("outputs")
        )
        if hasattr(config, "reprocess") and reset:
            config = config.model_copy(update={"reprocess": True})
        pending = {**record, "owned": sorted(owned)}
        write_json_atomic(record_path, pending)
        if not windows and dest.exists():
            replace_publication(config, execute, dest, control, record_path, pending)
        else:
            execute(config)
            verify_inputs(config, inputs)
        paths = [dest]
        if directory:
            paths = directory_members(dest)
        elif windows:
            paths = list(window_outputs(config, dest))
        outputs = observe(paths)
        if not outputs or not all(outputs.values()):
            raise ValueError(f"Preprocessing did not produce all outputs for {dest}")
        write_json_atomic(record_path, {**record, "outputs": outputs})
