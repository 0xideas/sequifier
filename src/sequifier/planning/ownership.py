"""Remember which config wrote each output, including files outside the project."""

import errno
import fcntl
import os
import sqlite3
import stat
from contextlib import closing, contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from typing import NamedTuple

_DATABASE = Path(".sequifier/artifacts.sqlite3")
_publications: ContextVar[set[Path] | None] = ContextVar(
    "published_artifacts", default=None
)
SEARCH_CONFIG_ENV = "SEQUIFIER_PARENT_SEARCH_CONFIG"


def published(paths):
    """Include explicit publications whose destinations are determined during a run."""
    files = _publications.get()
    if files is not None:
        files.update(map(Path, paths))


def output_directory(path):
    """Create missing parent directories and record only the ones we create."""
    if path.is_dir():
        return
    output_directory(path.parent)
    try:
        path.mkdir()
    except FileExistsError:
        if not path.is_dir():
            raise
    else:
        published([path])


@contextmanager
def _collect_publications():
    files = set()
    token = _publications.set(files)
    try:
        yield files
    finally:
        _publications.reset(token)


class _Entry(NamedTuple):
    identity: str
    directory: bool
    size: int
    modified: int


@contextmanager
def _project_lock(root, mode):
    descriptor = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, mode)
        yield
    finally:
        os.close(descriptor)


def _stamp(path):
    try:
        info = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    if not (
        stat.S_ISDIR(info.st_mode)
        or stat.S_ISREG(info.st_mode)
        or stat.S_ISLNK(info.st_mode)
    ):
        return None
    # Appending to a log changes its contents while retaining its file identity.
    identity = f"{info.st_dev}:{info.st_ino}:{getattr(info, 'st_birthtime', '')}"
    if stat.S_ISDIR(info.st_mode):
        return _Entry(identity, True, 0, 0)
    return _Entry(identity, False, info.st_size, info.st_mtime_ns)


def _snapshot(locations):
    entries = {}
    pending = list(locations)
    while pending:
        path = pending.pop()
        stamp = _stamp(path)
        if stamp is None or path in entries:
            continue
        entries[path] = stamp
        if stamp.directory:
            pending.extend(path.iterdir())
    return entries


def _database(root):
    path = root / _DATABASE
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f"Artifact index must be inside the project: {path}")
    return path


def _save(root, config, entries):
    database = _database(root)
    database.parent.mkdir(exist_ok=True)
    parent = os.environ.get(SEARCH_CONFIG_ENV)
    owner = os.path.relpath(config, root)
    search = os.path.relpath(parent, root) if parent else None
    with closing(sqlite3.connect(database, timeout=60)) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS artifacts "
            "(path TEXT PRIMARY KEY, config TEXT NOT NULL, search TEXT, stamp TEXT NOT NULL)"
        )
        db.executemany(
            "INSERT OR REPLACE INTO artifacts VALUES (?, ?, ?, ?)",
            (
                (
                    os.path.relpath(p.parent.resolve() / p.name, root),
                    owner,
                    search,
                    s.identity,
                )
                for p, s in entries.items()
            ),
        )


@contextmanager
def capture_outputs(root, config, locations, *, lock=None):
    """Track changes within a writer's reserved destinations and its explicit publications."""
    if config is None:
        with lock or nullcontext():
            yield
        return
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    config = Path(config).resolve()
    locations = [Path(p).absolute() for p in locations]
    with _project_lock(root, fcntl.LOCK_SH), _collect_publications() as files:
        # The writer lock itself may create part of the output directory tree.
        missing_dirs = {
            directory
            for p in locations
            for directory in (p, *p.parents)
            if not directory.exists()
        }
        with lock or nullcontext():
            before = _snapshot(locations)
            try:
                yield
            finally:
                after = _snapshot(locations)
                changed = {p: s for p, s in after.items() if before.get(p) != s}
                for p in files | {p for p in missing_dirs if p.is_dir()}:
                    if (stamp := _stamp(p)) is not None:
                        changed[p] = stamp
                if changed:
                    _save(root, config, changed)


def _remove(path, identity):
    # A user may have replaced an output or redirected a parent since the run.
    if path.parent.resolve() != path.parent:
        return False
    current = _stamp(path)
    if current is None or current.identity != identity:
        return False
    if current.directory:
        try:
            path.rmdir()
        except OSError as error:
            if error.errno in (errno.ENOTEMPTY, errno.EEXIST):
                return False
            raise
    else:
        path.unlink()
    return True


def purge_outputs(root, config=None):
    """Remove recorded files and empty output directories for the selected configs."""
    root = Path(root).resolve(strict=True)
    database = _database(root)
    config = Path(config).resolve(strict=True) if config is not None else None
    with _project_lock(root, fcntl.LOCK_EX):
        if not database.is_file():
            return 0
        with closing(sqlite3.connect(database)) as db, db:
            owners = set()
            if config is not None:
                owners.add(os.path.relpath(config, root))
            else:
                for (name,) in db.execute(
                    "SELECT config FROM artifacts UNION SELECT search FROM artifacts"
                ):
                    if name and not name.startswith("../") and (root / name).is_file():
                        owners.add(name)
            targets = {
                name: stamp
                for name, owner, search, stamp in db.execute(
                    "SELECT path, config, search, stamp FROM artifacts"
                )
                if owner in owners or search in owners
            }
            removed = sum(
                _remove(Path(os.path.abspath(root / name)), targets[name])
                for name in sorted(targets, key=len, reverse=True)
            )
            db.executemany(
                "DELETE FROM artifacts WHERE path = ?", ((n,) for n in targets)
            )
            empty = db.execute("SELECT 1 FROM artifacts LIMIT 1").fetchone() is None
        if empty:
            database.unlink()
            if not any(database.parent.iterdir()):
                database.parent.rmdir()
        return removed
