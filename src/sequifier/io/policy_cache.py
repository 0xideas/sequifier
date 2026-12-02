"""Content-addressed, atomic cache entries for derived policy data."""

import errno
import json
from pathlib import Path

from sequifier.fingerprints import fingerprint
from sequifier.io.atomic import write_json_atomic


def cache_path(root, kind, key):
    return (
        Path(root)
        / ".sequifier"
        / "policy-data"
        / "v1"
        / kind
        / (fingerprint(key) + ".json")
    )


def read_cache(path):
    if path is None:
        return None
    try:
        return json.loads(path.read_bytes())
    except (FileNotFoundError, PermissionError, ValueError):
        return None


def write_cache(path, value):
    if path is not None:
        try:
            write_json_atomic(path, value, indent=None, separators=(",", ":"))
        except OSError as error:
            if error.errno not in (errno.EROFS, errno.EACCES, errno.EPERM):
                raise
