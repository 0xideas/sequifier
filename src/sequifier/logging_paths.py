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


def model_metric_prefix(project_root, model_name, study_name=None):
    return model_log_directory(project_root, model_name, study_name) / model_name
