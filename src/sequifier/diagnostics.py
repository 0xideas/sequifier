"""Small, bounded diagnostics shared by CLI commands and the Python API."""

from collections.abc import Callable, Iterable, Mapping, Sized
from itertools import islice


class InputError(ValueError):
    """An expected input or compatibility error suitable for display by the CLI."""


def brief(items: Iterable, limit: int = 3, *, render: Callable[..., str] = str) -> str:
    """Format a sample without rendering every item in a large collection."""
    total = len(items) if isinstance(items, Sized) else None
    iterator = iter(items)
    sample = ", ".join(map(render, islice(iterator, limit)))
    remaining = total - limit if total is not None else sum(1 for _ in iterator)
    return f"{sample} (+{remaining} more)" if remaining > 0 else sample


def field_diff(expected, actual) -> str:
    """Compare field names, preserving order information for ordered schemas."""
    wanted, found = set(expected), set(actual)
    parts = []
    for label, fields in (("missing", wanted - found), ("unexpected", found - wanted)):
        if fields:
            ordered = sorted(fields, key=lambda key: (type(key).__name__, key))
            parts.append(f"{label} ({len(fields)}): {brief(ordered)}")
    if parts:
        return "; ".join(parts)
    for index, (old, new) in enumerate(zip(expected, actual)):
        if old != new:
            return f"index {index}: expected {old!r}, found {new!r}"
    return f"expected {len(expected)} entries, found {len(actual)}"


def mapping_diff(expected, actual) -> str:
    """Describe changes to scalar fields such as observation units and dtypes."""
    if not isinstance(expected, Mapping) or not isinstance(actual, Mapping):
        return f"expected {type(expected).__name__}, found {type(actual).__name__}"
    parts = []
    if expected.keys() != actual.keys():
        parts.append(field_diff(expected, actual))
    changed = (
        f"{key}: expected {expected[key]!r}, found {actual[key]!r}"
        for key in sorted(expected.keys() & actual.keys(), key=str)
        if expected[key] != actual[key]
    )
    if sample := brief(changed):
        parts.append(sample)
    return "; ".join(parts)


def validation_message(error) -> str:
    """Keep Pydantic locations and reasons without echoing the supplied inputs."""
    from pydantic import ValidationError

    if not isinstance(error, ValidationError):
        return str(error)
    lines = [f"{error.title} validation failed"]
    limit = 5
    errors = error.errors(include_input=False, include_url=False, include_context=False)
    for detail in errors[:limit]:
        path = ".".join(map(str, detail["loc"])) or "root"
        message = detail["msg"].removeprefix("Value error, ")
        lines.append(f"  {path}: {message}")
    if len(errors) > limit:
        lines.append(f"  ... {len(errors) - limit} more errors")
    return "\n".join(lines)
