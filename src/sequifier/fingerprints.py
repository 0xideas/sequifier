"""Deterministic identities for files and JSON-compatible content."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path


def _json_bytes(value, ordered):
    return json.dumps(value, sort_keys=not ordered, allow_nan=False).encode()


def fingerprint(value, *, ordered=False):
    return hashlib.sha256(_json_bytes(value, ordered)).hexdigest()


def compact_settings(value, *, ordered=True):
    """Keep up to 4 KiB of fitted settings or file inventory directly inspectable."""
    encoded = _json_bytes(value, ordered)
    return (
        json.loads(encoded)
        if len(encoded) <= 4096
        else {"sha256": hashlib.sha256(encoded).hexdigest()}
    )


def file_stamp(path):
    """Device, inode, size in bytes, modification and change time in nanoseconds."""
    stat = Path(path).stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def file_checksum(path):
    path = Path(path).absolute()
    return _checksum(path, tuple(file_stamp(path)))


@lru_cache(maxsize=8192)
def _checksum(path, stamp):
    """Reuse the digest while the same local file and its change times match."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if tuple(file_stamp(path)) != stamp:
        raise ValueError(f"File changed while checksumming: {path}")
    return digest.hexdigest()


def setting_difference(saved, current, path="settings", *, ordered=False):
    """Describe the first difference between two plain settings trees."""
    if isinstance(saved, dict) and isinstance(current, dict):
        if missing := saved.keys() ^ current.keys():
            key = min(missing, key=str)
            child = f"{path}.{key}" if path else str(key)
            return f"{child}: {'added' if key in current else 'removed'}"
        if ordered and list(saved) != list(current):
            return f"{path}: declaration order changed"
        for key in saved if ordered else sorted(saved, key=str):
            child = f"{path}.{key}" if path else str(key)
            if diff := setting_difference(
                saved[key], current[key], child, ordered=ordered
            ):
                return diff
    elif isinstance(saved, (list, tuple)) and isinstance(current, (list, tuple)):
        if len(saved) != len(current):
            return f"{path}: length changed from {len(saved)} to {len(current)}"
        for index, (old, new) in enumerate(zip(saved, current)):
            if diff := setting_difference(
                old, new, f"{path}[{index}]", ordered=ordered
            ):
                return diff
    elif type(saved) is not type(current) or saved != current:
        if isinstance(saved, (dict, list, tuple)) or isinstance(
            current, (dict, list, tuple)
        ):
            return f"{path}: changed from {type(saved).__name__} to {type(current).__name__}"
        return f"{path}: checkpoint={saved!r}, current={current!r}"
    return None
