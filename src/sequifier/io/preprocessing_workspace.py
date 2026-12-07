"""Path-scoped checkpoints for preprocessing commands that publish a directory."""

import shutil
from contextlib import contextmanager
from pathlib import Path

from loguru import logger

WORKSPACE_DIR = ".sequifier-preprocessing"


@contextmanager
def preprocessing_workspace(destination, *, indexed, resume):
    """Yield a checkpoint directory, or None when publication already completed."""
    import fcntl

    destination = Path(destination).absolute()
    parent = destination.parent / WORKSPACE_DIR
    parent.mkdir(parents=True, exist_ok=True)
    manifest_name = "dataset.json" if indexed else "manifest.json"
    work = parent / f"{destination.name}.{manifest_name}.partial"
    lock_path = parent / f"{destination.name}.lock"
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.exists():
            if not destination.is_dir() or any(destination.iterdir()):
                raise FileExistsError(destination)
            destination.rmdir()
        if work.exists():
            if resume:
                logger.info(f"Resuming preprocessing from {work}")
            else:
                logger.info(f"Discarding partial preprocessing at {work}")
                shutil.rmtree(work)
        work.mkdir(exist_ok=True)
        publication = work / "publication"
        if publication.exists():
            shutil.rmtree(publication)
        yield work
        shutil.rmtree(work)
