"""Shared path geometry and destination checks."""

from pathlib import Path

from sequifier.logging_paths import artifact_directory, model_log_directory


def inference_part_path(base: Path, part: int) -> Path:
    return base.parent / base.stem / f"{base.stem}-part-{part:03d}{base.suffix}"


def contains_path(directory, path):
    return directory == path or directory in path.parents


def paths_overlap(left, right):
    return contains_path(left, right) or contains_path(right, left)


def validate_path_conflicts(paths, protected, *, label, check_each_other=True):
    protected = {Path(path).resolve() for path in protected}
    paths = [Path(path).resolve() for path in paths]
    for index, path in enumerate(paths):
        # Skip this entry by position so equal destinations still conflict.
        others = protected | (set(paths[index + 1 :]) if check_each_other else set())
        for other in others:
            if paths_overlap(path, other):
                raise ValueError(f"{label} {path} conflicts with input/output {other}")


def require_public_destination(path):
    if ".sequifier" in Path(path).resolve().parts:
        raise ValueError(
            f"Destination is inside the reserved project state directory: {path}"
        )


def validate_inference_destination(destination, inputs, *, label):
    require_public_destination(destination)
    entry = Path(destination)
    # Atomic replacement acts on the directory entry even if it is a symlink.
    entry = entry.parent.resolve() / entry.name
    resolved = entry.resolve()
    for input_path in inputs:
        source = Path(input_path).resolve()
        conflict = paths_overlap(resolved, source) or paths_overlap(entry, source)
        if not conflict:
            try:
                conflict = resolved.samefile(source)
            except (FileNotFoundError, NotADirectoryError):
                pass
        if conflict:
            raise ValueError(
                f"{label} {destination!s} conflicts with input {input_path}"
            )


def require_file_destinations(paths):
    for path in paths:
        require_public_destination(path)
        if path.is_dir() or any(p.exists() and not p.is_dir() for p in path.parents):
            raise ValueError(f"output requires a file destination: {path}")


def require_directory_destinations(paths):
    for path in paths:
        require_public_destination(path)
        if path.exists() and not path.is_dir():
            raise ValueError(f"output requires a directory: {path}")


def rollout_directory(config):
    return artifact_directory(
        config.project_root, "rollouts", config.study_name, config.model_name
    ).resolve()


def collection_directory(config, phase_name):
    from sequifier.config.naming import directory_name

    return rollout_directory(config) / "collections" / directory_name(phase_name)


def checkpoint_run_directory(project_root, model_name, study_name=None):
    return artifact_directory(
        project_root, "checkpoints", study_name, model_name
    ).resolve()


def checkpoint_history_directory(project_root, model_name, study_name=None):
    return checkpoint_run_directory(project_root, model_name, study_name) / "runs"


def run_manifest_path(config):
    root = artifact_directory(config.project_root, "checkpoints", config.study_name)
    return (root / f"{config.model_name}.json").absolute()


def model_export_directory(config):
    """One replaceable namespace for all optional exports of this model."""
    return Path(config.outputs.model_path).with_suffix(".exports")


def policy_graph_paths(config):
    """Name the requested actor graphs within the model export set."""
    prediction = config.run.export.prediction
    if config.run_mode == "supervised" or not prediction or not prediction.onnx:
        return {}
    model = model_export_directory(config) / Path(config.outputs.model_path).name
    names = [
        name
        for name, interface in config.interfaces.items()
        if interface.policy is not None
    ]
    return {
        name: model.with_suffix(".onnx")
        if len(names) == 1
        else model.with_name(f"{model.stem}-{name}.onnx")
        for name in names
    }


def validate_training_destinations(
    config,
    checkpoint,
    protected,
    *,
    group=False,
    checkpoint_model_name=None,
):
    """Reserve generated trees as well as explicit files before any publication."""
    checkpoint = Path(checkpoint).resolve()
    owner = checkpoint_model_name or config.model_name
    root = Path(config.project_root)
    directories = [model_log_directory(root, owner, config.study_name).resolve()]
    files = [checkpoint]
    if not group:
        files.extend([config.outputs.model_path, run_manifest_path(config)])
    from sequifier.rl.run_config import ResolvedPolicyRun

    if isinstance(config, ResolvedPolicyRun):
        phases = config.phases
    else:
        phases = config.training_plan
    if not group:
        parent = config.parent if isinstance(config, ResolvedPolicyRun) else config
        files.extend(policy_graph_paths(parent).values())

    deferred = getattr(config, "_rollout_plan", None)
    if deferred is not None and not group:
        phases = deferred.ordered_phases
        protected = set(protected)
        for dataset in deferred.datasets.values():
            for source in dataset.sources.values():
                for field in (
                    "metadata_config_path",
                    "manifest_path",
                    "preprocessing_config_path",
                    "static_data_path",
                    "path",
                ):
                    if value := getattr(source, field, None):
                        protected.add((root / value).resolve())
                protected.update(
                    (root / path).resolve() for path in getattr(source, "paths", ())
                )
        for phase in phases:
            reference = getattr(phase, "reference", None)
            if path := getattr(reference, "path", None):
                protected.add((root / path).resolve())

    for phase in phases:
        output = getattr(getattr(phase, "collection", None), "output", None)
        if output:
            directory = collection_directory(config, phase.name)
            files.append(directory / "manifest.json")
            directories.extend(
                directory / name for name in ("batches", "commits", "prepared")
            )
    files = [Path(path).resolve() for path in files]
    history = checkpoint_history_directory(root, owner, config.study_name)
    require_directory_destinations([history])
    if history.is_symlink():
        raise ValueError(f"checkpoint history is a symlink: {history}")
    validate_path_conflicts(
        [*files, *directories],
        [history],
        label="training output",
        check_each_other=False,
    )
    require_file_destinations(files)
    require_directory_destinations(directories)
    validate_path_conflicts([*files, *directories], protected, label="training output")
    if not group:
        exports = model_export_directory(config)
        require_directory_destinations([exports])
        validate_path_conflicts(
            [exports],
            [
                *protected,
                checkpoint,
                config.outputs.model_path,
                run_manifest_path(config),
            ],
            label="model export set",
        )


def resolve_training_output_paths(run):
    from sequifier.planning.artifacts import ProjectFiles

    project = ProjectFiles(run.project_root)
    root = project.root
    models = artifact_directory(root, "models", run.study_name)
    model = project.path(run.outputs.model_path or models / f"{run.model_name}.pt")
    if model.suffix.lower() != ".pt":
        raise ValueError("run.outputs.model_path must name a .pt portable model")
    run.outputs.model_path = str(model)
