"""Canonical paths for model-scoped logging artifacts."""

from pathlib import Path

from sequifier.config.naming import directory_name
from sequifier.typechecking import beartype


def artifact_directory(root, category, study_name=None, model_name=None) -> Path:
    """Locate a category, optionally scoped to a study and then a run."""
    directory = Path(root) / category
    for name in (study_name, model_name):
        if name is not None:
            directory /= directory_name(name)
            if directory.is_symlink():
                raise ValueError(f"Run artifact directory is a symlink: {directory}")
    return directory


@beartype
def model_log_directory(
    project_root: str | Path, model_name: str, study_name: str | None = None
) -> Path:
    """Return the directory containing one model's logging artifacts."""
    return artifact_directory(project_root, "logs", study_name, model_name)


@beartype
def rank_log_prefix(
    project_root: str | Path,
    model_name: str,
    rank: int,
    dataset_name: str | None = None,
    dataset_count: int = 1,
    study_name: str | None = None,
) -> Path:
    """Return the common filename prefix for one model rank's log files."""
    dataset = f"-{dataset_name}" if dataset_count > 1 and dataset_name else ""
    return model_log_directory(project_root, model_name, study_name) / (
        f"{model_name}{dataset}-rank{rank}"
    )


@beartype
def dataset_artifact_prefix(
    project_root: str | Path,
    model_name: str,
    *,
    dataset_name: str | None = None,
    dataset_count: int = 1,
    study_name: str | None = None,
) -> Path:
    """Return a dataset suffix only when more than one dataset is configured."""

    if dataset_count > 1 and dataset_name is None:
        raise ValueError("dataset_name is required for a multi-dataset artifact")
    suffix = f"-{dataset_name}" if dataset_count > 1 else ""
    return (
        model_log_directory(project_root, model_name, study_name)
        / f"{model_name}{suffix}"
    )


@beartype
def model_artifact_path(
    project_root: str | Path,
    model_name: str,
    artifact: str,
    extension: str,
    *,
    dataset_name: str | None = None,
    dataset_count: int = 1,
    study_name: str | None = None,
) -> Path:
    """Construct one canonical model or dataset-bound artifact path."""

    suffix = f"-{dataset_name}" if dataset_count > 1 and dataset_name else ""
    return (
        artifact_directory(project_root, "models", study_name)
        / f"{model_name}.exports"
        / f"{model_name}{suffix}-{artifact}.{extension.lstrip('.')}"
    )
