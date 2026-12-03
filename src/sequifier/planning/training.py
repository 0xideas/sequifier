"""Decide training, exact continuation and publication from native run artifacts."""

import json
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from sequifier.artifacts.checkpoint_envelope import validate_checkpoint_envelope
from sequifier.artifacts.phase import PhaseArtifacts, PhaseCommit
from sequifier.artifacts.reports import publish_run_report
from sequifier.artifacts.run_checkpoint import checkpoint_path, load_checkpoint_for_plan
from sequifier.contract_versions import ContractVersions
from sequifier.export.service import ExportOptions, ExportService, export_paths
from sequifier.fingerprints import file_stamp
from sequifier.io.output_paths import (
    policy_graph_paths,
    run_manifest_path,
    validate_training_destinations,
)
from sequifier.planning.artifacts import (
    Decision,
    brief,
    differences,
    observe,
    observe_stats,
    read_record,
)


def command_identity(authored, metadata):
    from sequifier.fingerprints import fingerprint

    settings = authored.model_dump(
        mode="json",
        exclude={
            "run": {
                "export": True,
                "outputs": {"report_path", "model_path"},
                "retrain": True,
                "recovery": {"resume"},
            }
        },
    )
    # Ordering within e.g. action bindings, dataset parts and feature groups matters.
    return fingerprint(
        [
            json.dumps(settings),
            {k: v.model_dump(mode="json") for k, v in metadata.items()},
        ]
    )


def completed_request(run, identity, *, preview):
    """Check a completed publication before fitting policy metadata or loading tensors."""
    from sequifier.artifacts.run_checkpoint import training_lock
    from sequifier.io.output_paths import resolve_training_output_paths

    if run.retrain:
        return False
    checkpoint = checkpoint_path(run, resume=run.recovery.resume, for_read=True)
    if not checkpoint.is_file():
        return False
    run = run.model_copy(deep=True)
    resolve_training_output_paths(run)
    with (
        nullcontext()
        if preview
        else training_lock(checkpoint_path(run, resume=run.recovery.resume))
    ):
        report = load_report(run, checkpoint)
        saved = report.get("computation", {})
        if (
            saved.get("identity") != identity
            or saved.get("seed") is None
            or saved.get("checkpoint") != file_stamp(checkpoint)
            or report["model_path"] != run.outputs.model_path
            or saved["export"] != run.export.model_dump(mode="json")
        ):
            return False
        if changed_dependencies(report["source_provenance"], saved):
            return False
        if differences(saved["outputs"], observe(saved["outputs"], saved["outputs"])):
            return False
        if outdated_reports(run, report):
            return False
        Decision("skip").show("train")
        return True


def embedded_references(config, committed):
    """References used only by durable phases may be absent on recovery."""
    ready, pending = set(), set()
    for index, phase in enumerate(config.training_plan):
        reference = getattr(phase, "reference_config", None)
        if reference and reference.path:
            path = str((Path(config.project_root) / reference.path).resolve())
            (ready if index < committed else pending).add(path)
    if config.initialize_from:
        pending.add(str((Path(config.project_root) / config.initialize_from).resolve()))
    return sorted(ready - pending)


def changed_dependencies(dependencies, saved):
    inputs = observe_stats(dependencies)
    optional = set(saved.get("embedded_references", ()))
    changed = [
        p
        for p, value in inputs.items()
        if (value and value != dependencies[p])
        or (
            not value
            and p not in optional
            and ("inputs" not in saved or saved["inputs"].get(p))
        )
    ]
    for path, target in saved.get("links", {}).items():
        if str(Path(path).resolve()) != target:
            changed.append(path)
    for path, names in saved.get("media", {}).items():
        from sequifier.io.images import media_files

        if not Path(path).is_dir() or [f.name for f in media_files(path, ".")] != names:
            changed.append(path)
    return changed


def outdated_reports(config, report):
    stale = []
    for path in report_paths(config):
        try:
            valid = read_record(path) == report
        except (UnicodeDecodeError, json.JSONDecodeError):
            valid = False
        if not valid:
            stale.append(path)
    return stale


def report_paths(config):
    return [Path(config.outputs.report_path)]


def load_report(config, checkpoint):
    for path in [
        *report_paths(config),
        run_manifest_path(config),
        checkpoint.parent / "manifest.json",
    ]:
        try:
            report = read_record(path)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(report, dict) and (
            report.get("artifact_type") == "sequifier_run_manifest"
            and report.get("format_version") == ContractVersions.RUN_MANIFEST
            and report.get("status") == "complete"
            and report.get("checkpoint_path") == str(checkpoint)
        ):
            return report
    return {}


def phase_outputs(report):
    for phase in report["phases"]:
        artifacts = PhaseArtifacts(Path(phase["model_path"]))
        yield artifacts.model
        yield artifacts.report


def publication_observations(config, report, selection):
    from sequifier.export.onnx import external_tensor_files

    external = {
        p: list(external_tensor_files(p))
        for p in report["exports"]
        if p.endswith(".onnx")
    }
    from sequifier.planning.training_outputs import auxiliary_outputs

    previous = report.get("computation", {})
    if selection is None:
        selection = {
            k: previous[k]
            for k in ("media", "links", "validation_only")
            if k in previous
        }
    auxiliary = auxiliary_outputs(report)
    trajectory_files = {
        path for path, entry in auxiliary.items() if entry.get("trajectory")
    }
    outputs = [
        *(auxiliary.keys() - trajectory_files),
        *report["exports"],
        *phase_outputs(report),
        *(p for files in external.values() for p in files),
    ]
    return {
        "auxiliary": auxiliary,
        "embedded_references": embedded_references(config, len(report["phases"])),
        **selection,
        "external_files": external,
        "identity": config._command_identity,
        "seed": config.seed,
        "checkpoint": file_stamp(report["checkpoint_path"]),
        "inputs": report["source_provenance"],
        "outputs": {
            **observe(outputs, previous.get("outputs")),
            **observe_stats(trajectory_files),
        },
        "export": config.run.export.model_dump(mode="json"),
    }


def phase_budget(config, completed=0, progress=None):
    phases = (
        config._rollout_plan.ordered_phases
        if config._rollout_plan
        else config.training_plan
    )
    lines = []
    for index, phase in enumerate(phases[completed:], completed):
        limits = phase.budget.model_dump(exclude_none=True)
        budgets = []
        for unit, value in limits.items():
            done = (progress or {}).get(unit, 0) if index == completed else 0
            budgets.append(f"{max(value - done, 0)} {unit.replace('_', ' ')}")
        lines.append(f"{phase.name} ({phase.algorithm}, up to {' / '.join(budgets)})")
    return tuple(lines)


def checkpoint_details(envelope):
    recovery = envelope["recovery"]
    kind = envelope["recovery_type"]
    if kind == "supervised":
        state = recovery["run_state"]
        records = state["phase_commits"]
        done = state["phase_epoch"] - int(not state["phase_epoch_complete"])
        progress = (
            {"epochs": max(0, done)} if state["phase_index"] == len(records) else {}
        )
        return records, recovery["dependencies"], progress
    if kind == "policy":
        state = recovery.get("phase_state") or {}
        return (
            recovery["completed"],
            recovery["data_identity"],
            {
                "iterations": state.get("transaction", 0),
                "env_steps": state.get("env_steps", 0),
                "max_env_steps": state.get("env_steps", 0),
                "groups": state.get("groups", 0),
                "epochs": state.get("batch_order", {}).get("epoch", 0),
            },
        )
    dependencies = dict(recovery["dependencies"])
    for items in recovery.get("deferred_dependencies", {}).values():
        dependencies.update(items)
    return recovery["completed"], dependencies, {}


def requested_exports(config, report):
    paths = [Path(config.outputs.model_path)]
    if config.run_mode == "supervised":
        for kind in ("best", "last"):
            paths.extend(
                export_paths(
                    config, ExportOptions(kind, report["source_epoch"])
                ).values()
            )
    else:
        paths.extend(policy_graph_paths(config).values())
    return paths


def checkpoint_mismatch(config, envelope):
    kind = envelope["recovery_type"]
    if kind == "supervised":
        from sequifier.artifacts.dependencies import supervised_dependencies
        from sequifier.artifacts.run_checkpoint import RunCheckpoint
        from sequifier.training.checkpoint_service import CheckpointCompatibility
        from sequifier.training.runtime import PreparedSupervisedGroup

        if config.run_mode != "supervised":
            return "checkpoint settings differ"
        saved = RunCheckpoint.from_state_dict(envelope)
        current = PreparedSupervisedGroup.compile(config).config
        dependencies = supervised_dependencies(config)
        try:
            CheckpointCompatibility().validate_for_restore(saved, current, dependencies)
        except ValueError as error:
            return str(error)
        return None
    if kind == "policy" and config.run_mode == "policy":
        from sequifier.config.training_resolution import policy_run_config
        from sequifier.rl.learner import _plan_contract
        from sequifier.rl.run_checkpoint import validate_policy_resume

        policy = policy_run_config(config, config.training_plan)
        recovery = envelope["recovery"]
        try:
            validate_policy_resume(
                policy, _plan_contract(policy), recovery["plan"], recovery
            )
        except ValueError as error:
            return str(error)
        return None
    if kind == "learning" and config.run_mode == "coordinated":
        from sequifier.rl.prepared_inputs import PreparedTrainingInputs
        from sequifier.runtime.plan import continuation_groups
        from sequifier.training.coordinator import (
            learning_plan_identity,
            validate_learning_resume,
        )
        from sequifier.training.phase_runners import (
            PolicyPhaseGroup,
            SupervisedPhaseGroup,
            compile_phase_group,
        )
        from sequifier.training.rollout_sources import PendingGroup

        prepared = PreparedTrainingInputs.for_run(config)
        with prepared.run_scope():
            groups: list[PolicyPhaseGroup | SupervisedPhaseGroup | PendingGroup] = [
                compile_phase_group(config, phases, index, prepared)
                for index, phases in continuation_groups(
                    config.training_plan, group_supervised=True
                )
            ]
            compiled = config.model_copy(
                update={"training_plan": [p for group in groups for p in group.phases]}
            )
            if compiled._rollout_plan is not None:
                groups.extend(
                    PendingGroup.planned(compiled, len(compiled.training_plan))
                )
            budgets = [
                phase.budget.model_dump() for group in groups for phase in group.phases
            ]
            try:
                validate_learning_resume(
                    compiled,
                    envelope["recovery"],
                    learning_plan_identity(compiled),
                    learning_plan_identity(compiled, for_resume=True),
                    budgets,
                )
            except ValueError as error:
                return str(error)
            return None
    return "checkpoint settings differ"


@dataclass
class TrainingPlan:
    decision: Decision
    report: dict | None = None
    exports: tuple[Path, ...] = ()
    auxiliary: tuple[Path, ...] = ()
    phases: bool = False
    changed_publications: tuple[Path, ...] = ()

    def show_preview(self, config):
        from sequifier.planning.dependencies import publication_notice

        self.decision.show("train")
        if self.decision.action == "skip":
            return
        if self.report is None:
            checkpoint = checkpoint_path(config)
            previous = load_report(config, checkpoint_path(config, for_read=True))
            possible = []
            if config.run_mode == "supervised" and "source_epoch" in previous:
                # Epoch-named exports depend on where the new run finishes.
                possible = requested_exports(config, previous)
            publication_notice(
                config.project_root,
                [
                    Path(config.outputs.model_path),
                    *policy_graph_paths(config).values(),
                    checkpoint,
                ],
                possible=possible,
            )
        else:
            paths = [*self.exports, *self.auxiliary, *self.changed_publications]
            recorded = [
                *self.report["exports"],
                *self.auxiliary,
                *self.changed_publications,
            ]
            publication_notice(config.project_root, paths, recorded=recorded)


def read_checkpoint(path, *, allow_damaged=False):
    envelope = load_checkpoint_for_plan(path, allow_damaged=allow_damaged)
    if envelope is None:
        return None
    validate_checkpoint_envelope(envelope)
    return envelope


def training_plan(config):
    checkpoint = checkpoint_path(config, for_read=True)
    resume = config.run.recovery.resume

    def fresh(reason):
        if resume.policy == "required":
            raise ValueError(
                f"Required checkpoint {checkpoint} cannot satisfy this run: {reason}"
            )
        start = config.initialize_from or "initial weights"
        return TrainingPlan(
            Decision("train", reason, (f"Start from {start}", *phase_budget(config)))
        )

    if config.run.retrain:
        return fresh("fresh run requested")
    if not checkpoint.is_file():
        if resume.policy == "required":
            raise FileNotFoundError(
                f"Required run checkpoint does not exist: {checkpoint}"
            )
        return fresh(f"no checkpoint at {checkpoint}")

    report = load_report(config, checkpoint)
    saved = report.get("computation", {})
    same_checkpoint = saved.get("checkpoint") == file_stamp(checkpoint)
    envelope = None
    records, progress = [], {}
    if same_checkpoint:
        identity = saved["identity"]
        dependencies = report["source_provenance"]
    else:
        envelope = read_checkpoint(checkpoint, allow_damaged=bool(saved))
        if envelope is None:
            return fresh(f"checkpoint is unreadable: {checkpoint}")
        records, dependencies, progress = checkpoint_details(envelope)
        identity = envelope["recovery"].get("command_identity")
        if report.get("run_id") != envelope["recovery"].get(
            "run_id", envelope["recovery"].get("run_state", {}).get("run_id")
        ) or [
            (p["name"], p["selected_weight_hash"]) for p in report.get("phases", [])
        ] != [
            (r["result"]["name"], r["result"]["selected_weight_hash"]) for r in records
        ]:
            report = {}
            saved = {}
    selection = envelope["recovery"].get("input_selection", {}) if envelope else {}
    if envelope and not report:
        recovery = envelope["recovery"]
        started = recovery.get("phase_state") is not None or bool(
            (recovery.get("active") or {}).get("recovery")
        )
        selection = {
            **selection,
            "embedded_references": embedded_references(
                config, len(records) + int(started)
            ),
        }
    changed = changed_dependencies(dependencies, {**selection, **saved})
    if changed:
        return fresh(f"training input changed: {brief(changed)}")
    if identity is None or identity != config._command_identity:
        # Automatic reuse follows the authored command. A required checkpoint
        # follows the native runner's exact-resume compatibility rules.
        if identity is not None and resume.policy != "required":
            return fresh("training settings changed")
        if envelope is None:
            envelope = read_checkpoint(checkpoint)
        if reason := checkpoint_mismatch(config, envelope):
            return fresh(reason)

    if not report:
        completed = len(records)
        terminal = records and (
            records[-1]["result"]["stop_scope"] == "end_plan"
            or records[-1]["result"]["completion_reason"]
            == "integration_requested_stop"
        )
        remaining = () if terminal else phase_budget(config, completed, progress)
        return TrainingPlan(
            Decision(
                "resume" if remaining else "publish",
                "checkpoint has unfinished work",
                (f"From {checkpoint}", *remaining),
            )
        )
    saved_outputs = saved.get("outputs", {})
    auxiliary = saved.get("auxiliary", {})
    previous = {p: saved_outputs[p] for p in auxiliary}
    changed_auxiliary = differences(previous, observe(auxiliary, previous))
    lost_data = [p for p in changed_auxiliary if auxiliary[p].get("trajectory")]
    if lost_data:
        return fresh(f"collected sequence data missing or changed: {brief(lost_data)}")
    return publication_plan(config, report, changed_auxiliary)


def publication_plan(config, report, changed_auxiliary):
    saved = report.get("computation", {})
    expected = requested_exports(config, report)
    saved_outputs = saved.get("outputs", {})
    current = observe([*expected, *phase_outputs(report)], saved_outputs)
    checksums = report.get("export_checksums", {})
    missing = [
        path
        for path in expected
        if not current[str(path)]
        or current[str(path)]["sha256"] != checksums.get(str(path))
    ]
    for graph, files in saved.get("external_files", {}).items():
        path = Path(graph)
        if path in expected and path not in missing:
            previous = {p: saved_outputs[p] for p in files}
            if differences(previous, observe(files, previous)):
                missing.append(path)
    export_changed = bool(saved) and saved.get(
        "export"
    ) != config.run.export.model_dump(mode="json")
    if export_changed:
        # A layer selection or ONNX option can change bytes at the same path.
        old = saved["export"]
        new = config.run.export.model_dump(mode="json")
        if config.run_mode == "supervised":
            for kind in ("best", "last"):
                for (purpose, extension, _), path in export_paths(
                    config, ExportOptions(kind, report["source_epoch"])
                ).items():
                    before, after = old.get(purpose) or {}, new.get(purpose) or {}
                    settings_changed = before.get(extension) != after.get(
                        extension
                    ) or (
                        purpose == "embedding"
                        and before.get("layers") != after.get("layers")
                    )
                    if settings_changed and path not in missing:
                        missing.append(path)
        elif (old.get("prediction") or {}).get("onnx") != (
            new.get("prediction") or {}
        ).get("onnx"):
            missing.extend(
                path
                for path in policy_graph_paths(config).values()
                if path not in missing
            )
    changed_phases = [
        p
        for p in phase_outputs(report)
        if not current[str(p)]
        or (
            saved_outputs
            and current[str(p)]["sha256"]
            != (saved_outputs.get(str(p)) or {}).get("sha256")
        )
    ]
    stale_reports = outdated_reports(config, report)
    if (
        missing
        or changed_phases
        or changed_auxiliary
        or export_changed
        or stale_reports
        or set(checksums) != set(map(str, expected))
    ):
        reason = "requested publication is missing or changed"
        return TrainingPlan(
            Decision(
                "export" if missing else "publish",
                reason,
                (
                    brief(
                        [*missing, *changed_phases, *changed_auxiliary, *stale_reports]
                    )
                    or "Update run report",
                ),
            ),
            report,
            tuple(missing),
            tuple(map(Path, changed_auxiliary)),
            bool(changed_phases),
            tuple([*changed_phases, *stale_reports]),
        )
    return TrainingPlan(Decision("skip"))


def repair_publication(config, plan):
    from sequifier.artifacts.model_artifact import (
        read_execution_artifact,
        save_model_artifact,
    )
    from sequifier.artifacts.state_dict import canonicalize_state_dict
    from sequifier.export.policy import export_policy_graphs

    report = dict(plan.report)
    checkpoint = checkpoint_path(config)
    validate_training_destinations(
        config, checkpoint, set(map(Path, report["source_provenance"]))
    )
    requested = set(plan.exports)
    if (
        not requested
        and not plan.phases
        and not plan.auxiliary
        and report.get("computation", {}).get("export")
        == config.run.export.model_dump(mode="json")
        and set(report["exports"]) == set(map(str, requested_exports(config, report)))
    ):
        from sequifier.io.atomic import write_json_atomic

        for path in report_paths(config):
            if (
                not path.is_file()
                or path.read_bytes() != (json.dumps(report, indent=2) + "\n").encode()
            ):
                write_json_atomic(path, report)
        return
    if requested or plan.phases or plan.auxiliary:
        envelope = read_checkpoint(checkpoint_path(config, for_read=True))
        assert envelope is not None
        records, _, _ = checkpoint_details(envelope)
        if plan.auxiliary:
            from sequifier.planning.training_outputs import repair_auxiliary

            repair_auxiliary(report, plan.auxiliary, envelope)
        if plan.phases:
            for record in records:
                PhaseCommit.load(record).publish()
        canonical = Path(config.outputs.model_path)
        if canonical in requested:
            selected = PhaseCommit.load(records[-1])
            artifact = read_execution_artifact(selected.model_path)
            if config.run_mode == "policy":
                from dataclasses import replace

                artifact = replace(
                    artifact,
                    metadata=replace(
                        artifact.metadata,
                        provenance={
                            **{
                                key: value
                                for key, value in report.items()
                                if key not in ("computation", "export_checksums")
                            },
                            "transfer": report["initialization"]["transfer"],
                        },
                    ),
                )
            save_model_artifact(artifact, canonical)
        if config.run_mode == "supervised":
            for kind in ("best", "last"):
                options = ExportOptions(kind, report["source_epoch"])
                if requested.intersection(export_paths(config, options).values()):
                    weights = envelope["model"]["model_state_dict"]
                    if kind == "best":
                        weights = (
                            envelope["recovery"]["run_state"]["selection"]["weights"]
                            or weights
                        )
                    ExportService(config, 0).export(
                        None, canonicalize_state_dict(weights), options, only=requested
                    )
        else:
            graphs = {
                name: path
                for name, path in policy_graph_paths(config).items()
                if path in requested
            }
            if graphs:
                export_policy_graphs(config, read_execution_artifact(canonical), graphs)
    report.update(
        model_path=config.outputs.model_path,
        exports=list(map(str, requested_exports(config, report))),
    )
    publish_run_report(report, config)
