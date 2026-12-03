"""Read-only observations used by command plans and their executors."""

import json
from dataclasses import dataclass
from pathlib import Path

from sequifier.fingerprints import file_checksum, file_stamp


def read_record(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return None


def observe_stats(paths):
    return {
        str(path.absolute()): {"stat": file_stamp(path)} if path.is_file() else None
        for path in map(Path, paths)
    }


def observe(paths, previous=None):
    """Hash changed files only. Recheck the stat after hashing a moving input."""
    result = {}
    previous = previous or {}
    for path in dict.fromkeys(str(Path(p).absolute()) for p in paths):
        if not Path(path).is_file():
            result[path] = None
            continue
        current = file_stamp(path)
        cached = previous.get(path)
        if cached and "sha256" not in cached:
            result[path] = {"stat": current}
        elif cached and current == cached["stat"]:
            result[path] = cached
        else:
            checksum = file_checksum(path)
            if file_stamp(path) != current:
                raise ValueError(f"File changed while planning: {path}")
            result[path] = {"stat": current, "sha256": checksum}
    return result


def verified_file(previous, current):
    digest = (previous or {}).get("sha256")
    return bool(digest and current and digest == current.get("sha256"))


def differences(previous, current):
    return [
        path
        for path in sorted(previous.keys() | current.keys())
        if (previous.get(path) or {}).get("sha256", previous.get(path))
        != (current.get(path) or {}).get("sha256", current.get(path))
        or (path in previous) != (path in current)
    ]


def files_under(paths):
    for path in map(Path, paths):
        if path.is_dir():
            yield from sorted(p for p in path.rglob("*") if p.is_file())
        else:
            yield path


def brief(items, limit=3):
    items = list(map(str, items))
    return ", ".join(items[:limit]) + (
        f" (+{len(items) - limit} more)" if len(items) > limit else ""
    )


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str = ""
    details: tuple[str, ...] = ()

    def show(self, command):
        if self.action == "skip":
            print(f"{command}: no work.")
        else:
            print(f"{command}: {self.action} — {self.reason}")
            for line in self.details:
                print(f"  {line}")
