"""Shared path geometry and destination checks."""

import re
from pathlib import Path

from sequifier.logging_paths import artifact_directory, model_log_directory


def inference_part_path(base: Path, part: int) -> Path:
    return base.with_name(f"{base.stem}-part-{part:03d}{base.suffix}")


def unique_paths(paths, message):
    paths = [Path(path).resolve() for path in paths]
    if len(set(paths)) != len(paths):
        raise ValueError(message)
    return paths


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


def validate_inference_destination(destination, inputs, *, label):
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
        if path.is_dir() or any(p.exists() and not p.is_dir() for p in path.parents):
            raise ValueError(f"output requires a file destination: {path}")


def require_directory_destinations(paths):
    for path in paths:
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


def phase_checkpoint_path(project_root, model_name, phase_name, study_name=None):
    root = checkpoint_run_directory(project_root, model_name, study_name)
    if phase_name == "latest":
        phase_name = "latest-checkpoint"
    path = root / f"{model_name}-{phase_name}.pt"
    if path.parent != root or path.is_symlink():
        raise ValueError(f"phase checkpoint escapes checkpoints: {path}")
    return path


def run_manifest_path(config):
    root = artifact_directory(config.project_root, "checkpoints", config.study_name)
    return (root / f"{config.model_name}.json").resolve()


def report_locator(config):
    destination = Path(config.outputs.report_path).resolve()
    if destination != run_manifest_path(config) and destination.is_relative_to(
        Path(config.project_root).resolve()
    ):
        return (
            checkpoint_run_directory(
                config.project_root,
                config.model_name,
                config.study_name,
            )
            / "report.path"
        )
    return None


def policy_graph_paths(config):
    """Place one graph per policy-bound interface beside the canonical model."""
    prediction = config.run.export.prediction
    if config.run_mode == "supervised" or not prediction or not prediction.onnx:
        return {}
    model = Path(config.outputs.model_path)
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
        files.extend([config.outputs.model_path, config.outputs.report_path])
        if locator := report_locator(config):
            files.append(locator)
    from sequifier.rl.run_config import ResolvedPolicyRun

    if isinstance(config, ResolvedPolicyRun):
        phases = config.phases
        dataset_names = ()
    else:
        phases = config.training_plan
        dataset_names = tuple(config.dataset_training)
    if not group:
        parent = config.parent if isinstance(config, ResolvedPolicyRun) else config
        files.extend(policy_graph_paths(parent).values())
    from sequifier.artifacts.phase import PhaseArtifacts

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
        artifacts = PhaseArtifacts.for_phase(config, phase.name, model_name=owner)
        snapshot = phase_checkpoint_path(root, owner, phase.name, config.study_name)
        if snapshot != checkpoint or not group:
            files.append(snapshot)
        # The reserved log directory already protects its phase reports.
        require_file_destinations([artifacts.report])
        if artifacts.report.is_symlink():
            raise ValueError(f"phase output is a symlink: {artifacts.report}")
        phase_files = [artifacts.model]
        if phase.algorithm != "supervised":
            if artifacts.best_weights.parent.is_symlink():
                raise ValueError(
                    f"phase output is a symlink: {artifacts.best_weights.parent}"
                )
            phase_files.append(artifacts.best_weights)
        for path in phase_files:
            if path.is_symlink():
                raise ValueError(f"phase output is a symlink: {path}")
        files.extend(phase_files)
        output = getattr(getattr(phase, "collection", None), "output", None)
        if output:
            directory = collection_directory(config, phase.name)
            files.append(directory / "manifest.json")
            directories.extend(
                directory / name for name in ("batches", "commits", "prepared")
            )
    files = [Path(path).resolve() for path in files]
    require_file_destinations(files)
    require_directory_destinations(directories)
    validate_path_conflicts([*files, *directories], protected, label="training output")
    if any(phase.algorithm == "supervised" for phase in phases):
        export_directory = artifact_directory(
            config.project_root, "models", config.study_name
        ).resolve()
        names = [config.model_name] + [
            f"{config.model_name}-{name}" for name in dataset_names
        ]
        pattern = re.compile(
            "(?:"
            + "|".join(re.escape(name) for name in names)
            + r")-(?:best|last)(?:-embedding)?-\d+\.(?:pt|onnx)"
        )
        for path in [*files, *directories, *(Path(p).resolve() for p in protected)]:
            if contains_path(path, export_directory) or (
                path.parent == export_directory and pattern.fullmatch(path.name)
            ):
                raise ValueError(
                    f"training destination/input overlaps generated exports: {path}"
                )


def resolve_training_output_paths(run):
    root = Path(run.project_root)
    models = artifact_directory(root, "models", run.study_name)
    model = (
        root / run.outputs.model_path
        if run.outputs.model_path
        else models / f"{run.model_name}.pt"
    ).resolve()
    if model.suffix.lower() != ".pt":
        raise ValueError("run.outputs.model_path must name a .pt portable model")
    run.outputs.model_path = str(model)
    run.outputs.report_path = str(
        (root / (run.outputs.report_path or run_manifest_path(run))).resolve()
    )
