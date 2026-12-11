"""Summarize entry configs from a project's configs directory."""

import os
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from sequifier.config.composition import load_composed_yaml_config
from sequifier.planning.artifacts import Decision


def _stage(values):
    if "base_config_path" in values or "parameters" in values:
        return "hyperparameter-search"
    if "operation" in values or "preprocessing_data_path" in values:
        return "preprocess"
    if "plan" in values or "phases" in values:
        return "train"
    if "task" in values or "artifact" in values:
        return "infer"
    return None


def _search_progress(path):
    from sequifier.config.hyperparameter_search_config import (
        load_hyperparameter_search_config,
    )
    from sequifier.hyperparameter_search import study_storage_path

    config = load_hyperparameter_search_config(str(path), skip_metadata=True)
    storage = study_storage_path(config)
    trained = 0
    if storage.exists():
        # Opening a study through Optuna can initialize or migrate its storage.
        with closing(
            sqlite3.connect(storage.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            trained = db.execute(
                """SELECT count(*) FROM trials JOIN studies USING (study_id)
                   WHERE study_name = ? AND state IN ('COMPLETE', 'PRUNED')""",
                (config.run.study_name,),
            ).fetchone()[0]
    budget = f" of {config.trials}" if config.trials is not None else ""
    return Decision("search", f"{trained}{budget} trials completed or pruned")


def _config_rows(plan, directory):
    entries = {}
    fragments = set()
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in {".yaml", ".yml"} or not path.is_file():
            continue
        inputs = []
        stage = None
        try:
            stage = _stage(load_composed_yaml_config(str(path), input_paths=inputs))
            decision = None
        except (ValueError, TypeError, AttributeError) as error:
            decision = Decision("blocked", str(error))
        fragments.update(Path(name).resolve() for name in inputs[1:])
        entries[path] = stage, decision

    for path, (stage, decision) in entries.items():
        if decision is None and path.resolve() in fragments:
            continue
        if decision is None and stage is None:
            decision = Decision("blocked", "unrecognized config type")
        if decision is None:
            try:
                decision = (
                    _search_progress(path)
                    if stage == "hyperparameter-search"
                    else plan.run(stage, path)
                )
            except Exception as error:
                # Each config can invoke a different resolver or artifact reader.
                # Keep independent results even when one of those readers fails.
                decision = Decision("blocked", str(error) or type(error).__name__)
        yield path, stage or "config", decision


def show_overview(plan, root):
    """Resolve relative config paths exactly as a CLI invocation in root would."""
    root = Path(root).resolve()
    previous = Path.cwd()
    os.chdir(root)
    try:
        rows = list(_config_rows(plan, Path("configs")))
    finally:
        os.chdir(previous)

    if not rows:
        print("No YAML entry configs found under configs/.")
        return False

    counts = Counter()
    lines = []
    stages = ("preprocess", "train", "infer", "hyperparameter-search", "config")
    for path, stage, decision in sorted(rows, key=lambda row: stages.index(row[1])):
        status = {"skip": "up to date", "blocked": "blocked", "search": "search"}.get(
            decision.action, "need work"
        )
        counts[status] += 1
        action = "up to date" if decision.action == "skip" else decision.action
        reason = " ".join(decision.reason.replace(str(root) + os.sep, "").split())
        if decision.warnings:
            reason = f"{len(decision.warnings)} warning(s). {reason}"
        if reason:
            action += " — " + (reason if len(reason) <= 120 else reason[:119] + "…")
        lines.append(f"  {path}  [{stage}]  {action}")
    totals = ", ".join(
        f"{counts[key]} {label}"
        for key, label in (
            ("up to date", "up to date"),
            ("need work", "needs work" if counts["need work"] == 1 else "need work"),
            ("blocked", "blocked"),
            ("search", "search study" if counts["search"] == 1 else "search studies"),
        )
        if counts[key]
    )
    print(
        f"Project plan · {len(rows)} config{'s' if len(rows) != 1 else ''} · {totals}"
    )
    print(*lines, sep="\n")
    return bool(counts["blocked"])
