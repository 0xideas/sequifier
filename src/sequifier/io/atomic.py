"""Atomic publication shared by model, checkpoint and trajectory writers."""

import json
import os
import shutil
import uuid
from contextlib import contextmanager
from pathlib import Path

from sequifier.planning.ownership import output_directory, published


@contextmanager
def atomic_path(path, *, durable=False):
    path = Path(path)
    output_directory(path.parent)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        yield temporary
        if durable:
            with temporary.open("rb") as stream:
                os.fsync(stream.fileno())
        temporary.replace(path)
        published([path])
        if durable and os.name != "nt":
            descriptor = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_copy(source, destination):
    with atomic_path(destination, durable=True) as temporary:
        shutil.copyfile(source, temporary)


def atomic_save(path, payload, *, durable=True):
    import torch

    with atomic_path(path, durable=durable) as temporary:
        torch.save(payload, temporary)


def write_json_atomic(path, payload, **options):
    options = {"indent": 2, "allow_nan": False, **options}
    with atomic_path(path, durable=True) as temporary:
        temporary.write_text(json.dumps(payload, **options) + "\n", encoding="utf-8")


@contextmanager
def file_lock(path):
    """Serialize publishers sharing a destination on POSIX."""
    import fcntl

    output_directory(path.parent)
    try:
        stream = path.open("x+b")
    except FileExistsError:
        stream = path.open("a+b")
    else:
        published([path])
    with stream as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
