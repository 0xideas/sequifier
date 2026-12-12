"""Portable file observations and settings comparisons shared by stage receipts."""

import os
import stat
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cached_property
from importlib.metadata import version
from pathlib import Path

RECEIPT_FORMAT = "sequifier.stage-receipt/v3"
TRAINING_RECEIPT_FORMAT = "sequifier.stage-receipt/v4"


class FinishedOutputExistsError(FileExistsError):
    """A CLI request targets an existing finished output."""


@dataclass(frozen=True)
class Comparison:
    strict: bool = False
    apply_new_defaults: bool = False


comparison = ContextVar("stage_comparison", default=Comparison())


@contextmanager
def comparing(options):
    token = comparison.set(options)
    try:
        yield
    finally:
        comparison.reset(token)


def validate_receipt(record, stage, path):
    if (
        not isinstance(record, dict)
        or record.get("format")
        != (TRAINING_RECEIPT_FORMAT if stage == "train" else RECEIPT_FORMAT)
        or record.get("stage") != stage
    ):
        raise ValueError(f"Unsupported {stage} receipt at {path}")
    settings = record.get("settings")
    if (
        not isinstance(settings, dict)
        or not {"producer", "effective", "authored", "origins", "runtime"}
        <= settings.keys()
    ):
        raise ValueError(f"Invalid {stage} settings in {path}")
    if not isinstance(record.get("inputs"), dict):
        raise ValueError(f"Invalid {stage} input inventory in {path}")
    if any(Path(name).is_absolute() for name in record["inputs"]):
        raise ValueError(f"Expected project-relative input paths in {path}")
    if stage == "train" and (
        record.get("artifact_type") != "sequifier_run_manifest"
        or record.get("status") not in {"complete", "superseded"}
        or not isinstance(record.get("computation"), dict)
    ):
        raise ValueError(f"Invalid training computation record at {path}")
    if stage == "infer" and record.get("state") not in {
        "running",
        "ready",
        "complete",
    }:
        raise ValueError(f"Invalid inference journal state in {path}")
    if stage == "train" or (
        stage == "infer" and record["state"] in {"ready", "complete"}
    ):
        if not isinstance(record.get("outputs"), dict):
            raise ValueError(f"Missing {stage} output inventory in {path}")
    return record


def file_identity(info):
    return f"{info.st_dev}:{info.st_ino}:{getattr(info, 'st_birthtime', '')}"


class ProjectFiles:
    def __init__(self, root):
        self.root = Path(root).absolute()
        self.precision = {}

    @cached_property
    def workspace(self):
        info = self.root.stat()
        return [info.st_dev, info.st_ino]

    def name(self, path):
        """Keep the declared entry, including the final component of a symlink."""
        try:
            return Path(os.path.relpath(self.root / path, self.root)).as_posix()
        except ValueError as error:
            raise ValueError(
                f"Cannot represent {path} relative to {self.root}"
            ) from error

    def path(self, name):
        return Path(os.path.abspath(self.root / name))

    def inventory(self, paths):
        entries = {}
        for name in sorted({self.name(path) for path in paths}):
            try:
                info = self.path(name).stat()
            except (FileNotFoundError, NotADirectoryError):
                entries[name] = None
                continue
            if stat.S_ISDIR(info.st_mode):
                entries[name] = {
                    "kind": "directory",
                    "local": [info.st_dev, info.st_ino, info.st_mtime_ns],
                }
            elif stat.S_ISREG(info.st_mode):
                path = self.path(name)
                if path.is_relative_to(self.root):
                    marker = self.workspace
                else:
                    parent = path.parent.stat()
                    marker = [parent.st_dev, parent.st_ino]
                if info.st_dev not in self.precision:
                    precision = 1
                    if "PC_TIMESTAMP_RESOLUTION" in os.pathconf_names:
                        try:
                            precision = max(
                                1, os.pathconf(path, "PC_TIMESTAMP_RESOLUTION")
                            )
                        except OSError:
                            pass
                    self.precision[info.st_dev] = precision
                entries[name] = {
                    "kind": "file",
                    "precision_ns": self.precision[info.st_dev],
                    "size": info.st_size,
                    "mtime_ns": info.st_mtime_ns,
                    "local": [info.st_dev, info.st_ino, info.st_ctime_ns],
                    "workspace": marker,
                }
                if path.is_symlink():
                    link = path.lstat()
                    entries[name]["local"].extend(
                        [link.st_dev, link.st_ino, link.st_ctime_ns]
                    )
            else:
                raise ValueError(f"Expected a file or directory at {self.path(name)}")
        return entries

    def require(self, paths):
        entries = self.inventory(paths)
        if absent := [name for name, value in entries.items() if value is None]:
            raise FileNotFoundError(f"Missing required input: {brief(absent)}")
        return entries


def matches(saved, current, *, strict=None):
    if not saved or not current or saved["kind"] != current["kind"]:
        return False
    if strict is None:
        strict = comparison.get().strict
    if not strict or current["kind"] == "directory":
        return True
    precision = max(saved["precision_ns"], current["precision_ns"])
    if (
        saved["size"] != current["size"]
        or saved["mtime_ns"] // precision != current["mtime_ns"] // precision
    ):
        return False
    comparable = (
        saved["workspace"] == current["workspace"]
        and saved["local"][0] == current["local"][0]
    )
    return not comparable or saved["local"] == current["local"]


def differences(previous, current, *, strict=None):
    return [
        name
        for name in sorted(previous.keys() | current.keys())
        if not matches(previous.get(name), current.get(name), strict=strict)
    ]


def files_under(paths):
    for path in map(Path, paths):
        if path.is_dir():
            yield from sorted(
                p for p in path.rglob("*") if p.is_symlink() or p.is_file()
            )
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
    warnings: tuple[str, ...] = ()

    def show(self, command):
        for message in self.warnings:
            print(f"{command}: warning: {message} ({self.action})")
        if self.action == "skip":
            print(f"{command}: no work.")
        else:
            print(f"{command}: {self.action} — {self.reason}")
            for line in self.details:
                print(f"  {line}")


def settings_snapshot(authored, effective, *, runtime=()):
    def origins(values, supplied):
        if not isinstance(values, dict) or not isinstance(supplied, dict):
            return "authored"
        return {
            key: origins(value, supplied[key]) if key in supplied else "resolver"
            for key, value in values.items()
        }

    provenance = origins(effective, authored)
    return {
        "producer": version("sequifier"),
        "authored": authored,
        "effective": effective,
        "origins": provenance,
        "runtime": list(runtime),
    }


def _changes(old, new, path="settings"):
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(old.keys() | new.keys()):
            child = f"{path}.{key}"
            if key not in old:
                yield child, "<absent>", new[key]
            elif key not in new:
                yield child, old[key], "<absent>"
            else:
                yield from _changes(old[key], new[key], child)
    elif isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        for index, (before, after) in enumerate(zip(old, new)):
            yield from _changes(before, after, f"{path}[{index}]")
    elif old != new or type(old) is not type(new):
        yield path, old, new


def compare_settings(saved, current, replay):
    """Attribute resolver and authored changes separately under the current version."""
    final = list(_changes(saved["effective"], current["effective"]))
    if not final:
        return "", ()
    old_version, new_version = saved["producer"], current["producer"]
    if old_version == new_version:
        changed = final
        warnings = ()
    else:
        resolved = replay(saved["authored"])
        drift = list(_changes(saved["effective"], resolved))

        def overlaps(path, others):
            return any(
                path == other
                or path.startswith((other + ".", other + "["))
                or other.startswith((path + ".", path + "["))
                for other in others
            )

        final_fields = {key for key, _, _ in final}
        runtime = set(saved["runtime"]) | set(current["runtime"])
        warnings = tuple(
            f"Sequifier {old_version} → {new_version}, {key}: {old!r} → {new!r}"
            for key, old, new in drift
            if key not in runtime and overlaps(key, final_fields)
        )
        user = {key for key, _, _ in _changes(resolved, current["effective"])}
        changed = [
            item
            for item in final
            if overlaps(item[0], user)
            or item[0] in runtime
            or comparison.get().apply_new_defaults
        ]
    if changed:
        key, old, new = changed[0]
        return f"{key} changed from {old!r} to {new!r}", warnings
    return "", warnings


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
