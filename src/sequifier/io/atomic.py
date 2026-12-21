"""Atomic publication shared by model, checkpoint and trajectory writers."""

import json
import os
import shutil
import uuid
from contextlib import contextmanager
from pathlib import Path

from sequifier.planning.ownership import before_replace, output_directory, published


@contextmanager
def atomic_path(path, *, durable=False, track=True, replace=True):
    path = Path(path)
    if track:
        output_directory(path.parent)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        yield temporary
        if durable:
            with temporary.open("rb") as stream:
                os.fsync(stream.fileno())
        if track:
            before_replace(path, temporary)
        if replace:
            temporary.replace(path)
        else:
            try:
                path.hardlink_to(temporary)
            except FileExistsError:
                if path.is_symlink() or not path.is_file():
                    raise
                # Replaying an older checkpoint keeps the first retained generation.
                return
        if track:
            published([path])
        if durable and os.name != "nt":
            descriptor = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def publish_directory(staged: Path, destination: Path, *, replace: bool = True) -> None:
    """Publish a complete directory in one rename and retire its previous contents.

    Both paths must be on the same filesystem. An exchange keeps an existing,
    nonempty destination visible until the replacement is ready.
    """
    import ctypes
    import sys

    staged = staged.absolute()
    destination = destination.absolute()
    if not replace and destination.exists():
        raise FileExistsError(destination)
    if replace and destination.exists():
        if destination.is_symlink() or not destination.is_dir():
            raise NotADirectoryError(destination)
        libc = ctypes.CDLL(None, use_errno=True)
        source, target = os.fsencode(staged), os.fsencode(destination)
        if sys.platform == "darwin":
            result = libc.renamex_np(source, target, 2)  # RENAME_SWAP
        elif sys.platform.startswith("linux"):
            result = libc.renameat2(-100, source, -100, target, 2)  # RENAME_EXCHANGE
        else:
            raise OSError("Atomic directory replacement requires Linux or macOS")
        if result != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), str(destination))
        shutil.rmtree(staged)
    else:
        output_directory(destination.parent)
        staged.rename(destination)
    published([destination])
    published(destination.rglob("*"))


def atomic_copy(source, destination):
    with atomic_path(destination, durable=True) as temporary:
        shutil.copyfile(source, temporary)


def atomic_save(path, payload, *, durable=True, track=True):
    import torch

    with atomic_path(path, durable=durable, track=track) as temporary:
        torch.save(payload, temporary)


def write_json_atomic(path, payload, *, track=True, **options):
    options = {"indent": 2, "allow_nan": False, **options}
    with atomic_path(path, durable=True, track=track) as temporary:
        temporary.write_text(json.dumps(payload, **options) + "\n", encoding="utf-8")


@contextmanager
def file_lock(path):
    """Keep the lock inode stable across runs and project-scoped purges."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
