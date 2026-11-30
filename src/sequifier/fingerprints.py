"""Deterministic identities for files and JSON-compatible content."""

import hashlib
import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def file_stamp(path):
    stat = Path(path).stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


_known_files: ContextVar[dict | None] = ContextVar("known_files", default=None)


@contextmanager
def reuse_checksums(files):
    """Share stat-validated checksums with native manifest readers during planning."""
    token = _known_files.set(files)
    try:
        yield
    finally:
        _known_files.reset(token)


def file_checksum(path):
    if (known := _known_files.get()) and (
        entry := known.get(str(Path(path).absolute()))
    ):
        if file_stamp(path) == entry["stat"]:
            return entry["sha256"]
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
