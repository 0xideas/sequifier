"""Path-scoped checkpoints for preprocessing commands that publish a directory."""

import shutil
from contextlib import contextmanager
from pathlib import Path

WORKSPACE_DIR = ".sequifier-preprocessing"


def window_data_name(path):
    source = Path(path).absolute()
    return source.parent.name if source.name == "manifest.json" else source.stem


def partial_directory(destination: Path) -> Path:
    return destination.with_name(f"{destination.name}.partial")


@contextmanager
def preprocessing_workspace(destination):
    """Keep partial results until publication succeeds under the stage lock."""
    work = partial_directory(destination)
    work.mkdir(parents=True, exist_ok=True)
    publication = work / "publication"
    if publication.exists():
        shutil.rmtree(publication)
    yield work
    shutil.rmtree(work)
