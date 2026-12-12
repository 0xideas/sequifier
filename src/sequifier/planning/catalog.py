"""Project publications, observed artifact versions and filesystem ownership."""

import json
import os
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from sequifier.planning.artifacts import (
    ProjectFiles,
    differences,
    file_identity,
    matches,
    validate_receipt,
)
from sequifier.planning.dependency_records import Artefact, computation

DATABASE = Path(".sequifier/artifacts.sqlite3")
SEARCH_CONFIG_ENV = "SEQUIFIER_PARENT_SEARCH_CONFIG"

_SCHEMA = """
CREATE TABLE publications (
    id TEXT PRIMARY KEY, path TEXT NOT NULL, destination TEXT NOT NULL,
    config TEXT, search TEXT, receipt TEXT NOT NULL, status TEXT NOT NULL, pending TEXT
);
CREATE UNIQUE INDEX current_receipt ON publications(path) WHERE status != 'historical';
CREATE TABLE versions (
    path TEXT NOT NULL, observation TEXT NOT NULL, producer TEXT NOT NULL,
    PRIMARY KEY(path, observation)
);
CREATE TABLE artifacts (path TEXT PRIMARY KEY, config TEXT, search TEXT, stamp TEXT NOT NULL);
CREATE TABLE unfinished_models (path TEXT PRIMARY KEY, receipt TEXT, config TEXT, search TEXT, stamp TEXT);
"""


def database_path(root):
    path = Path(root) / DATABASE
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f"Artifact catalog must be inside the project: {path}")
    return path


@contextmanager
def connection(root, *, write=False):
    path = database_path(root)
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
    location = path if write or path.exists() else ":memory:"
    with closing(sqlite3.connect(location, timeout=60, isolation_level=None)) as db:
        db.row_factory = sqlite3.Row
        if not db.execute("PRAGMA user_version").fetchone()[0]:
            # Another writer can initialize a newly created file before we get the lock.
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("PRAGMA user_version").fetchone()[0]:
                if db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table'"
                ).fetchone():
                    raise ValueError(f"Expected a fresh project catalog at {path}")
                for statement in _SCHEMA.strip().rstrip(";").split(";"):
                    db.execute(statement)
                db.execute("PRAGMA user_version=2")
            db.commit()
        if db.execute("PRAGMA user_version").fetchone()[0] != 2:
            raise ValueError(f"Unsupported project catalog at {path}")
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield db
        db.commit()


def own(db, entries):
    db.executemany("INSERT OR REPLACE INTO artifacts VALUES (?, ?, ?, ?)", entries)


def _revision(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return ""
    return f"{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_ctime_ns}"


def _head(db, name):
    return db.execute(
        "SELECT * FROM publications WHERE path=? AND status!='historical'", (name,)
    ).fetchone()


def deliver_receipt(db, project, row):
    """Replay the receipt rename if a process stopped after the catalog commit."""
    from sequifier.io.atomic import write_json_atomic

    if row is None or row["pending"] is None:
        return
    name, publication = row["path"], row["id"]
    path = project.path(name)
    record = json.loads(row["receipt"])
    training = record["stage"] == "train"
    if _revision(path) == row["pending"]:
        document = record if training else {"publication": publication}
        write_json_atomic(path, document, track=False)
    elif (
        not path.is_file()
        or json.loads(path.read_bytes()).get("publication") != publication
    ):
        raise FileExistsError(f"Receipt changed during publication: {path}")
    own(db, [(name, row["config"], row["search"], file_identity(path.lstat()))])
    if training:
        _store_version(db, name, project.require([path])[name], publication)
    db.execute("UPDATE publications SET pending=NULL WHERE id=?", (publication,))


def restore_training_manifest(root, path, publication):
    """Redeliver a missing manifest without creating a new publication."""
    project = ProjectFiles(root)
    with connection(root, write=True) as db:
        row = _head(db, project.name(path))
        if not row or row["id"] != publication or row["status"] != "complete":
            raise ValueError(f"Current training publication changed: {path}")
        deliver_receipt(db, project, {**row, "pending": ""})


def _journal_catalog(root, path):
    return os.path.relpath(database_path(root).absolute(), Path(path).parent)


def write_journal(root, path, record):
    from sequifier.io.atomic import write_json_atomic

    write_json_atomic(path, {**record, "catalog": _journal_catalog(root, path)})


def current_receipt(root, path, stage, *, recover=False):
    project = ProjectFiles(root)
    name = project.name(path)
    with connection(root) as db:
        row = _head(db, name)
        pending = row and row["pending"] is not None
        if not pending and stage != "train" and path.is_file():
            journal = json.loads(path.read_bytes())
            if journal.get("catalog") == _journal_catalog(root, path):
                return validate_receipt(journal, stage, path)
            if not row or journal != {"publication": row["id"]}:
                raise FileExistsError(f"Another publication owns {path}")
    if not row:
        if path.exists():
            raise FileExistsError(f"Receipt has no catalog owner: {path}")
        return None
    if pending and recover:
        with connection(root, write=True) as db:
            deliver_receipt(db, project, _head(db, name))
    record = validate_receipt(json.loads(row["receipt"]), stage, path)
    if stage == "train":
        record["status"] = row["status"]
    return record


def _observation(stamp):
    return json.dumps(stamp, sort_keys=True, separators=(",", ":"))


def _store_version(db, name, stamp, producer=None):
    if stamp is None:
        return
    # A repair can publish a mix of existing files and new versions.
    producer = _copied_version(db, name, stamp) or producer
    if producer:
        db.execute(
            "INSERT OR IGNORE INTO versions VALUES (?, ?, ?)",
            (name, _observation(stamp), producer),
        )


def _copied_version(db, name, stamp):
    """Resolve an observed file after a project copy changed its filesystem identity."""
    row = db.execute(
        "SELECT observation, producer FROM versions WHERE path=? ORDER BY rowid DESC LIMIT 1",
        (name,),
    ).fetchone()
    if (
        row
        and stamp["kind"] == "file"
        and matches(json.loads(row["observation"]), stamp, strict=True)
    ):
        return row["producer"]
    return None


def input_changes(project, saved, current):
    changed = set(differences(saved, current))
    candidates = set(differences(saved, current, strict=True)) - changed
    if candidates:
        with connection(project.root) as db:
            changed.update(
                name for name in candidates if _copied_version(db, name, current[name])
            )
    return sorted(changed)


def publish(root, path, destination, record):
    """Commit a receipt and the versions it published in one transaction."""
    from sequifier.planning.ownership import captured_outputs

    project = ProjectFiles(root)
    name = project.name(path)
    publication = record["publication"] if record["stage"] == "train" else uuid4().hex
    run = computation(record, destination, project)
    with (
        captured_outputs(project) as (config, search, claims),
        connection(root, write=True) as db,
    ):
        deliver_receipt(db, project, _head(db, name))
        own(db, claims)
        db.execute(
            "UPDATE publications SET status='historical' WHERE path=? AND status!='historical'",
            (name,),
        )
        db.execute(
            "INSERT INTO publications VALUES (?, ?, ?, ?, ?, ?, 'complete', ?)",
            (
                publication,
                name,
                project.name(destination),
                config,
                search,
                json.dumps(record, allow_nan=False),
                _revision(path),
            ),
        )
        for item in run.inputs:
            _store_version(db, project.name(item.path), item.observation)
        for item in run.outputs:
            key = project.name(item.path)
            _store_version(db, key, item.observation, publication)
            # A resumed inference journal may already have published this part.
            if run.command == "infer" and record["outputs"][key].get("owned"):
                if project.inventory([item.path])[key] == item.observation:
                    identity = file_identity(item.path.lstat())
                    db.execute(
                        "INSERT INTO artifacts VALUES (?, ?, ?, ?) ON CONFLICT(path) "
                        "DO UPDATE SET config=excluded.config, search=excluded.search, stamp=excluded.stamp "
                        "WHERE artifacts.stamp!=excluded.stamp",
                        (key, config, search, identity),
                    )
        if run.command == "train":
            db.execute("DELETE FROM unfinished_models WHERE receipt=?", (name,))
    with connection(root, write=True) as db:
        deliver_receipt(db, project, _head(db, name))


def supersede(root, path):
    with connection(root, write=True) as db:
        db.execute(
            "UPDATE publications SET status='superseded' WHERE path=? AND status='complete'",
            (ProjectFiles(root).name(path),),
        )


def unfinished_model(root, path, receipt, config):
    project = ProjectFiles(root)
    with connection(root) as db:
        row = db.execute(
            "SELECT stamp FROM unfinished_models WHERE path=? AND receipt=? AND config IS ?",
            (project.name(path), project.name(receipt), config),
        ).fetchone()
    return (
        row is not None
        and path.is_file()
        and row["stamp"] == file_identity(path.lstat())
    )


def recorded_computations(root):
    """Read immutable receipts; matching observations join consumers to published versions."""
    project = ProjectFiles(root)
    with connection(root) as db:
        versions = {
            (path, stamp): producer
            for path, stamp, producer in db.execute("SELECT * FROM versions")
        }

        def bind(item):
            key = (project.name(item.path), _observation(item.observation))
            return replace(item, publication=versions.get(key))

        for row in db.execute("SELECT * FROM publications ORDER BY rowid"):
            run = computation(
                json.loads(row["receipt"]), project.path(row["destination"]), project
            )
            run.publication, run.config = row["id"], row["config"]
            run.current = row["status"] == "complete"
            run.inputs = [bind(item) for item in run.inputs]
            run.outputs = [bind(item) for item in run.outputs]
            if run.command == "train" and row["pending"] is None:
                run.outputs.append(
                    Artefact(
                        project.path(row["path"]), "training report", run.publication
                    )
                )
            yield run
