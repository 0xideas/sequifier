"""Remember which config wrote each output, including files outside the project."""

import errno
import fcntl
import json
import os
import stat
from contextlib import contextmanager, nullcontext, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from sequifier.planning.artifacts import ProjectFiles, file_identity
from sequifier.planning.catalog import (
    SEARCH_CONFIG_ENV,
    connection,
    database_path,
    deliver_receipt,
    own,
)


@dataclass
class OutputCapture:
    root: Path
    config: str | None
    search: str | None
    locations: list[Path]
    model: Path | None = None
    receipt: Path | None = None
    files: set[Path] = field(default_factory=set)
    before: dict = field(default_factory=dict)

    @contextmanager
    def claims(self):
        after = _snapshot(self.locations)
        changed = {
            p: stamp for p, stamp in after.items() if self.before.get(p) != stamp
        }
        for path in self.files:
            if (stamp := _stamp(path)) is not None:
                changed[path] = stamp
        entries = [
            (
                os.path.relpath(path.parent.resolve() / path.name, self.root),
                self.config,
                self.search,
                stamp.identity,
            )
            for path, stamp in changed.items()
        ]
        yield self.config, self.search, entries
        self.before = after
        self.files.clear()


_capture: ContextVar[OutputCapture | None] = ContextVar("output_capture", default=None)


def captured_outputs(project):
    capture = _capture.get()
    if capture is None or capture.root != project.root.resolve():
        return nullcontext((None, None, []))
    return capture.claims()


def before_replace(path, temporary):
    """Remember the final model's inode before it can become visible without a receipt."""
    capture = _capture.get()
    if capture is None or capture.receipt is None or capture.model != path.absolute():
        return
    with connection(capture.root, write=True) as db:
        db.execute(
            "INSERT OR REPLACE INTO unfinished_models VALUES (?, ?, ?, ?, ?)",
            (
                os.path.relpath(path, capture.root),
                os.path.relpath(capture.receipt, capture.root),
                capture.config,
                capture.search,
                file_identity(temporary.lstat()),
            ),
        )


def published(paths):
    """Include explicit publications whose destinations are determined during a run."""
    capture = _capture.get()
    if capture is not None:
        capture.files.update(Path(p).absolute() for p in paths)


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


@contextmanager
def publication_workspace(destination, prefix):
    """Reuse a private staging name and discard an interrupted attempt on retry."""
    import hashlib
    import shutil

    key = hashlib.sha256(destination.name.encode()).hexdigest()
    private = destination.parent / f"{prefix}-{key}"
    private.mkdir(exist_ok=True)
    if private.is_symlink():
        raise ValueError(f"Invalid staging directory: {private}")
    with _project_lock(private, fcntl.LOCK_EX | fcntl.LOCK_NB):
        work = private / "attempt"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir()
        try:
            yield work
        finally:
            shutil.rmtree(work, ignore_errors=True)
            private.rmdir()


def _collection(name):
    """Recognize the run directory or a member, with or without a study."""
    path = Path(name)
    if "collections" in path.parts:
        for directory in (path.parent, path):
            if any(
                directory.match(f"{category}/{model}/collections/*/*")
                for category in ("checkpoints", "rollouts")
                for model in ("*", "*/*")
            ):
                return directory
    return None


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
    identity = file_identity(info)
    if stat.S_ISDIR(info.st_mode):
        return _Entry(identity, True, 0, 0)
    if _collection(path):
        # Collection members are immutable. Do not remove an in-place edit.
        identity = f"{identity}:{info.st_size}:{info.st_mtime_ns}"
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


@contextmanager
def capture_outputs(root, config, locations, *, lock=None, model=None, receipt=None):
    """Capture writes while the stage owns its destination and purge is excluded."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    parent = _capture.get()
    owner = os.path.relpath(Path(config).resolve(), root) if config else None
    if owner is None and parent and parent.root == root:
        owner = parent.config
    search = os.environ.get(SEARCH_CONFIG_ENV)
    capture = OutputCapture(
        root,
        owner,
        os.path.relpath(search, root) if search else None,
        [Path(p).absolute() for p in locations],
        model,
        receipt,
    )
    with _project_lock(root, fcntl.LOCK_SH):
        token = _capture.set(capture)
        try:
            with lock or nullcontext():
                capture.before = _snapshot(capture.locations)
                previous = {
                    path.relative_to(root)
                    for path, stamp in capture.before.items()
                    if receipt
                    and stamp.directory
                    and _collection(path) == path
                    and path.is_relative_to(root)
                }
                try:
                    yield
                finally:
                    with capture.claims() as (_, _, entries):
                        if entries:
                            with connection(root, write=True) as db:
                                own(db, entries)
        finally:
            _capture.reset(token)

    if previous:
        # Only clean up a superseded attempt after a successful retry. Another
        # active command can still be reading it, so defer if the lock is busy.
        with (
            suppress(BlockingIOError),
            _project_lock(root, fcntl.LOCK_EX | fcntl.LOCK_NB),
        ):
            _cleanup_after_training(capture, previous)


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


def _remove_outputs(root, targets):
    return sum(
        _remove(Path(os.path.abspath(root / name)), targets[name])
        for name in sorted(targets, key=len, reverse=True)
    )


def _retained_collections(project, db, candidates, owners, removing):
    """Keep whole collections for surviving readers and recovery points."""
    if not candidates:
        return set()
    from sequifier.config.naming import directory_name

    live = set()
    order = {}
    runs = {directory.name for directory in candidates}
    for owner, search, status, receipt in db.execute(
        "SELECT config, search, status, receipt FROM publications "
        "WHERE status='complete' OR path LIKE 'checkpoints/%.json' ORDER BY rowid"
    ):
        report = json.loads(receipt)
        if report.get("run_id") in runs and report["stage"] == "train":
            order[report["run_id"]] = [
                directory_name(phase["name"]) for phase in report["phases"]
            ]
        if status == "complete" and owner not in owners and search not in owners:
            for name in (*report["inputs"], *report["outputs"]):
                if (directory := _collection(name)) in candidates:
                    live.add(directory)

    for directory in candidates - live:
        model = Path("checkpoints", *directory.parts[1:-3])
        run, phase = directory.name, directory.parent.name
        history = project.root / model / "runs" / run
        if history.resolve() != history:
            live.add(directory)
            continue
        pins = {
            pin.parent.name
            for pin in history.glob("*/*.pt")
            if project.name(pin) not in removing and pin.is_file()
        }
        # The producer's own handoff starts its consumer. Later pins may
        # still require its rows even if that handoff was manually removed.
        phases = order.get(run, [])
        if pins and (
            phase not in phases or not pins.issubset(phases[: phases.index(phase)])
        ):
            live.add(directory)
    return live


def _cleanup_after_training(capture, previous):
    project = ProjectFiles(capture.root)
    with connection(project.root, write=True) as db:
        row = db.execute(
            "SELECT receipt FROM publications WHERE path=? AND status='complete'",
            (project.name(capture.receipt),),
        ).fetchone()
        if not row:
            return
        current = json.loads(row["receipt"])["run_id"]
        old = {path for path in previous if path.name != current}
        old -= _retained_collections(project, db, old, set(), {})
        if not old:
            return
        targets = {
            name: stamp
            for name, stamp in db.execute(
                "SELECT path, stamp FROM artifacts WHERE config IS ? AND search IS ?",
                (capture.config, capture.search),
            )
            if _collection(name) in old
        }
        _remove_outputs(project.root, targets)
        db.executemany(
            "DELETE FROM artifacts WHERE path=?", ((name,) for name in targets)
        )


def purge_outputs(root, config=None, *, replacement=False):
    """Remove recorded files and empty output directories for the selected configs."""
    root = Path(root).resolve(strict=True)
    database = database_path(root)
    config = Path(config).resolve(strict=True) if config is not None else None
    with _project_lock(root, fcntl.LOCK_EX):
        if not database.is_file():
            return 0
        project = ProjectFiles(root)
        with connection(root, write=True) as db:
            if config:
                owners = {project.name(config)}
            else:
                owners = {
                    name
                    for (name,) in db.execute(
                        "SELECT config FROM artifacts UNION SELECT search FROM artifacts "
                        "UNION SELECT config FROM publications UNION SELECT search FROM publications "
                        "UNION SELECT config FROM unfinished_models UNION SELECT search FROM unfinished_models"
                    )
                    if name
                    and not name.startswith("../")
                    and project.path(name).is_file()
                }
            for row in db.execute(
                "SELECT * FROM publications WHERE pending IS NOT NULL"
            ).fetchall():
                if row["config"] in owners or row["search"] in owners:
                    deliver_receipt(db, project, row)
            targets = {}
            retained = []
            collections = {}
            history = {
                path
                for pattern in ("checkpoints/*/runs", "checkpoints/*/*/runs")
                if replacement
                for path in root.glob(pattern)
                if path.is_dir() and not path.is_symlink()
            }
            for name, owner, search, stamp in db.execute(
                "SELECT path, config, search, stamp FROM artifacts UNION ALL "
                "SELECT path, config, search, stamp FROM unfinished_models"
            ):
                if owner in owners or search in owners:
                    path = project.path(name)
                    if path in history or not history.isdisjoint(path.parents):
                        retained.append((name, owner, search, stamp))
                        continue
                    current = _stamp(path)
                    if current and current.identity == stamp:
                        targets[name] = stamp
                        if directory := _collection(name):
                            collections.setdefault(directory, []).append(
                                (name, owner, search, stamp)
                            )
            for directory in _retained_collections(
                project, db, set(collections), owners, targets
            ):
                for entry in collections[directory]:
                    targets.pop(entry[0])
                    retained.append(entry)
            removed = _remove_outputs(root, targets)
            selected = [(owner, owner) for owner in owners]
            db.executemany("DELETE FROM artifacts WHERE config=? OR search=?", selected)
            own(db, retained)
            db.executemany(
                "DELETE FROM unfinished_models WHERE config=? OR search=?", selected
            )
            db.executemany(
                "UPDATE publications SET status='historical' WHERE config=? OR search=?",
                selected,
            )
        return removed
