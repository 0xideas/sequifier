"""Decide training, exact continuation and publication from native run artifacts."""

from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from shlex import quote

from sequifier.artifacts.phase import PhaseCommit
from sequifier.artifacts.reports import (
    publish_run_report,
    report_paths,
    write_run_report,
)
from sequifier.artifacts.run_checkpoint import checkpoint_path, load_checkpoint_for_plan
from sequifier.export.service import ExportOptions, ExportService, export_paths
from sequifier.io.output_paths import (
    policy_graph_paths,
    run_manifest_path,
    validate_training_destinations,
)
from sequifier.planning.artifacts import (
    Decision,
    FinishedOutputExistsError,
    ProjectFiles,
    brief,
    compare_settings,
    differences,
    matches,
    settings_snapshot,
)
from sequifier.planning.catalog import (
    current_receipt,
    input_changes,
    supersede,
    unfinished_model,
)
from sequifier.planning.settings import declaration_order, portable_settings


def command_identity(authored, metadata, raw):
    project = ProjectFiles(authored.run.project_root)
    settings = authored.model_dump(
        mode="json",
        exclude={"run": {"export", "outputs", "logging", "retrain", "recovery"}},
    )
    if authored.model and not authored.initialize_from:
        from sequifier.config.training_resolution import resolve_execution_settings

        _, execution, _ = resolve_execution_settings(authored.model_copy(deep=True))
        settings["model"]["execution"] = execution.model_dump(mode="json")
    if path := authored.run.recovery.resume.checkpoint_path:
        settings["run"]["checkpoint_path"] = path
    from sequifier.artifacts.resume import normalize_loader_settings
    from sequifier.config.ownership import SupervisedExecution

    execution_settings = settings["run"]["execution"]
    distribution = authored.run.execution.distribution_settings
    execution_settings["distribution"] = distribution.model_dump(mode="json")
    if any(phase.algorithm == "supervised" for phase in authored.ordered_phases):
        supervised = authored.run.execution.supervised or SupervisedExecution(
            distribution=distribution
        )
        execution_settings["supervised"] = supervised.model_dump(mode="json")
    normalize_loader_settings(execution_settings, folder_inputs=True)
    inline = portable_settings(
        {name: value.model_dump(mode="json") for name, value in metadata.items()},
        project,
    )
    settings["inline_metadata"] = inline
    settings["phases"] = {name: settings["phases"][name] for name in authored.plan}
    request: dict = portable_settings(raw, project)
    request["inline_metadata"] = inline
    return settings_snapshot(
        request,
        declaration_order(
            portable_settings(settings, project),
            {
                "components",
                "interfaces",
                "actions",
                "sources",
                "branches",
                "groups",
                "axes",
                "columns",
                "image_cells",
            },
        ),
    )


def compare_request(previous, current, project):
    from sequifier.config.train_config import SequifierConfig

    def replay(request):
        values = {k: v for k, v in request.items() if k != "inline_metadata"}
        values["run"] = {**values["run"], "project_root": str(project.root)}
        effective = command_identity(
            SequifierConfig.model_validate(values), {}, values
        )["effective"]
        effective["inline_metadata"] = request["inline_metadata"]
        return effective

    if not previous["authored"]:
        return "previous run has no authored command", ()
    return compare_settings(previous, current, replay)


def freeze_training(config):
    """Keep the producing resolution separate from the compared numerical settings."""
    from sequifier.artifacts.checkpoint_paths import recovery_paths

    values = config.model_dump(
        mode="json",
        exclude={"run": {"logging", "outputs", "export", "recovery", "retrain"}},
    )
    config._command_identity["resolved"] = recovery_paths(
        values, config.project_root, loading=False
    )
    if config._rollout_plan is not None:
        config._command_identity["deferred"] = portable_settings(
            config._rollout_plan.model_dump(mode="json", exclude_none=True),
            ProjectFiles(config.project_root),
        )


def producing_config(run, identity):
    from sequifier.artifacts.checkpoint_paths import recovery_paths
    from sequifier.artifacts.run_checkpoint import read_training_plan
    from sequifier.config.train_config import SequifierConfig

    values = recovery_paths(identity["resolved"], run.project_root, loading=True)
    operational = run.model_dump(
        mode="json", include={"logging", "outputs", "export", "recovery", "retrain"}
    )
    values["run"].update(operational)
    restored = read_training_plan(values)
    restored._command_identity = identity
    if deferred := identity.get("deferred"):
        restored._rollout_plan = SequifierConfig.model_validate(
            {
                **deferred,
                "run": {**deferred["run"], "project_root": run.project_root},
            }
        )
    return restored


def training_writer(config, *, training=False):
    from sequifier.artifacts.run_checkpoint import training_lock
    from sequifier.logging_paths import artifact_directory
    from sequifier.planning.ownership import capture_outputs

    run = config.run
    identity = config._command_identity
    checkpoint = checkpoint_path(config)
    # A lock's parent must not create a directory where an output file belongs.
    validate_training_destinations(config, checkpoint, ())
    lock = training_lock(checkpoint, (run.outputs.model_path, run.outputs.report_path))
    root = Path(run.project_root)
    locations = []
    if training:
        locations = [
            artifact_directory(root, category, run.study_name, run.model_name)
            for category in ("logs", "checkpoints", "rollouts")
        ]
    config_path = (
        root / identity["config_path"]
        if identity and "config_path" in identity
        else None
    )
    return capture_outputs(
        root,
        config_path,
        locations,
        lock=lock,
        model=Path(run.outputs.model_path).absolute(),
        receipt=run_manifest_path(run),
    )


class FinishedModelExistsError(FinishedOutputExistsError):
    """The CLI would overwrite a finished training model."""


def finished_model_path(run, identity, *, recover=False):
    model = Path(run.outputs.model_path)
    report = current_receipt(
        run.project_root, run_manifest_path(run), "train", recover=recover
    )
    if model.is_file():
        if unfinished_model(
            run.project_root, model, run_manifest_path(run), identity.get("config_path")
        ):
            return None
        return model
    if report and report["status"] == "complete":
        published = Path(run.project_root) / report["model_path"]
        if published.is_file():
            return published
    return None


def finished_model_error(run, model):
    return FinishedModelExistsError(
        f"Finished model '{run.model_name}' already exists at {model}. "
        "Use --replace to purge this config's outputs before training."
    )


def completed_request(run, identity, *, preview, replace=False, lineage=None):
    """Check a completed publication before fitting policy metadata or loading tensors."""
    from sequifier.io.output_paths import resolve_training_output_paths

    run = run.model_copy(deep=True)
    resolve_training_output_paths(run)
    if preview and lineage:
        project = ProjectFiles(run.project_root)
        receipt = current_receipt(project.root, run_manifest_path(run), "train")
        lineage.bind(
            project,
            identity["config_files"],
            receipt,
            destination=run.outputs.model_path,
        )
    elif model := finished_model_path(run, identity, recover=not preview):
        if not replace:
            raise finished_model_error(run, model)
        from sequifier.purge import purge

        config_path = str(Path(run.project_root) / identity["config_path"])
        if preview:
            print(
                f"Would run sequifier purge {quote(config_path)} "
                f"and then train '{run.model_name}'."
            )
            return True
        purge(config_path, project_root=run.project_root)
        if model.is_file():
            raise FinishedModelExistsError(
                f"Finished model '{run.model_name}' still exists at {model} after "
                f"purging outputs owned by {config_path}."
            )
    if run.retrain:
        return False
    checkpoint = checkpoint_path(run, resume=run.recovery.resume, for_read=True)
    if run.recovery.resume.checkpoint_path and not checkpoint.is_file():
        raise FileNotFoundError(f"Missing selected checkpoint: {checkpoint}")
    report = load_report(run, checkpoint)
    if not report:
        return False
    project = ProjectFiles(run.project_root)
    change, _ = compare_request(report["settings"], identity, project)
    if change:
        return False
    config = producing_config(run, report["settings"])
    config._command_identity = identity
    with nullcontext() if preview else training_writer(config):
        if load_report(run, checkpoint).get("publication") != report["publication"]:
            return False
        saved = report["computation"]
        if not checkpoint_matches(
            project, report["checkpoint_path"], saved
        ) or changed_dependencies(report["inputs"], saved, project):
            return False
        if preview and lineage:
            show_global_training_preview(config, lineage, replace, report=report)
            return True
        work = training_plan(config)
        if work.report is None:
            return False
        if preview:
            work.show_preview(config)
        else:
            work.decision.show("train")
            repair_publication(config, work)
        return True


def supersede_completed_run(config):
    supersede(config.project_root, run_manifest_path(config))


def embedded_references(config, committed):
    """References used only by durable phases may be absent on recovery."""
    ready, pending = set(), set()
    for index, phase in enumerate(config.training_plan):
        reference = getattr(phase, "reference_config", None)
        if reference and reference.path:
            path = str((Path(config.project_root) / reference.path).absolute())
            (ready if index < committed else pending).add(path)
    if config.initialize_from:
        pending.add(
            str((Path(config.project_root) / config.initialize_from).absolute())
        )
    return sorted(ready - pending)


def checkpoint_matches(project, path, saved):
    return not differences(saved["checkpoint"], project.inventory([path]))


def changed_dependencies(dependencies, saved, project):
    ignored = set(saved.get("validation_only", ()))
    optional = set(saved.get("embedded_references", ()))
    current = project.inventory(dependencies)
    if missing := [
        p for p, stamp in current.items() if not stamp and p not in optional | ignored
    ]:
        raise FileNotFoundError(f"Missing training input: {brief(missing)}")
    changed = [
        p
        for p in input_changes(project, dependencies, current)
        if p not in ignored and (current[p] or p not in optional)
    ]
    from sequifier.artifacts.dependencies import changed_groups

    changed.extend(changed_groups(saved, project))
    return changed


def outdated_reports(config, report):
    project = ProjectFiles(config.project_root)
    receipt = run_manifest_path(config)
    destination = Path(config.outputs.report_path)
    expected = [] if destination == receipt else [destination]
    saved = report["computation"].get("report", {})
    stale = [destination] if differences(saved, project.inventory(expected)) else []
    if not receipt.is_file() and receipt not in stale:
        stale.append(receipt)
    return stale


def load_report(config, checkpoint):
    project = ProjectFiles(config.project_root)
    record = current_receipt(config.project_root, run_manifest_path(config), "train")
    if (
        record
        and record["status"] == "complete"
        and project.name(checkpoint)
        in {record["checkpoint_path"], record["computation"]["selected_checkpoint"]}
    ):
        return report_paths(record, lambda name: str(project.path(name)))
    return {}


def phase_outputs(report):
    for phase in report["phases"]:
        yield Path(phase["model_path"])
        yield Path(phase["provenance"]["report_path"])


def publication_observations(config, report, selection):
    from sequifier.artifacts.run_checkpoint import select_run_checkpoint
    from sequifier.export.onnx import external_tensor_files
    from sequifier.planning.training_outputs import auxiliary_outputs

    project = ProjectFiles(config.project_root)
    previous = report.get("computation", {})
    repaired = set(report.pop("_repaired", ()))
    old_graphs = previous["external_files"] if previous else {}
    external = {}
    for graph in report["exports"]:
        if graph.endswith(".onnx"):
            name = project.name(graph)
            external[graph] = (
                [project.path(p) for p in old_graphs[name]]
                if name in old_graphs and name not in repaired
                else list(external_tensor_files(graph))
            )
    from sequifier.artifacts.dependencies import portable_groups

    groups = portable_groups(previous if selection is None else selection, project)
    selection = selection or {}
    auxiliary = (
        {str(project.path(p)): value for p, value in previous["auxiliary"].items()}
        if previous
        else auxiliary_outputs(report)
    )
    outputs = [
        *auxiliary,
        *report["exports"],
        *phase_outputs(report),
        *(p for files in external.values() for p in files),
    ]
    if not previous:
        checked = selection.get("validation_only", ())
        report["inputs"] = {
            project.name(path): stamp
            for path, stamp in report["inputs"].items()
            if path not in checked
        }
    if previous:
        selected = previous["selected_checkpoint"]
    else:
        resume = config.run.recovery.resume
        selected = None
        if resume.checkpoint_path:
            path = select_run_checkpoint(project.path(resume.checkpoint_path), resume)
            if path is not None:
                selected = project.name(path)
                if selected != project.name(report["checkpoint_path"]):
                    report["inputs"].update(project.require([selected]))
    observations = project.inventory(outputs)
    if previous:
        # Keep production evidence for outputs a partial repair did not rewrite.
        observations = {
            p: report["outputs"][p]
            if p in report["outputs"] and p not in repaired
            else stamp
            for p, stamp in observations.items()
        }
    report["outputs"] = observations
    return {
        "auxiliary": {project.name(p): entry for p, entry in auxiliary.items()},
        "embedded_references": [
            project.name(p) for p in embedded_references(config, len(report["phases"]))
        ],
        **groups,
        "external_files": {
            project.name(p): [project.name(f) for f in files]
            for p, files in external.items()
        },
        "selected_checkpoint": selected,
        "seed": config.seed,
        "checkpoint": previous["checkpoint"]
        if previous
        else project.inventory([report["checkpoint_path"]]),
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
        records = recovery["completed"]
        state = recovery["phase_state"]
        progress = {}
        if state is not None:
            algorithm = recovery["plan"]["phases"][len(records)]["algorithm"]
            progress["iterations"] = state["transaction"]
            if algorithm in {"ppo", "grpo"}:
                progress.update(
                    env_steps=state["env_steps"], max_env_steps=state["env_steps"]
                )
                if algorithm == "grpo":
                    progress["groups"] = state["groups"]
            elif algorithm in {"policy_imitation", "dpo"}:
                progress["epochs"] = state["batch_order"]["epoch"]
        return records, recovery["data_identity"], progress
    dependencies = dict(recovery["dependencies"])
    for items in recovery["deferred_dependencies"].values():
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
            learning_resume_settings,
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
                    learning_resume_settings(compiled),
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
    producing_settings: dict | None = None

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


def _preview_input_paths(config):
    from sequifier.artifacts.backbone_repository import select_revision
    from sequifier.artifacts.dependencies import (
        add_backbone_revision,
        policy_dependencies,
        supervised_dependencies,
    )
    from sequifier.config.training_resolution import policy_run_config
    from sequifier.rl.prepared_inputs import PreparedTrainingInputs

    manifest = supervised_dependencies(config)
    if config.policy_data:
        prepared = PreparedTrainingInputs.for_run(config)
        resolved = prepared.resolve(config.policy_data)
        for index, phase in enumerate(config.training_plan):
            if phase.algorithm != "supervised":
                native = policy_run_config(config, [phase], index=index)
                manifest.merge(policy_dependencies(native, prepared, resolved))
    if not config.initialize_from and config.backbone_repository_path:
        revision = select_revision(
            config.execution.backbone, config.backbone_repository_path
        )
        if revision:
            add_backbone_revision(manifest, config, revision["revision_id"])
    paths = manifest.identity.keys() - manifest.validation_only
    if config.run.recovery.resume.checkpoint_path:
        paths.add(str(checkpoint_path(config, for_read=True)))
    return paths


def show_global_training_preview(config, lineage, replace, *, report=None):
    project = ProjectFiles(config.project_root)
    paths = report["inputs"] if report is not None else _preview_input_paths(config)
    inputs = project.inventory(paths)
    identity = config._command_identity
    finished = finished_model_path(config.run, identity)
    if finished and not lineage.has_receipt and not replace:
        raise finished_model_error(config.run, finished)
    if finished and replace:
        decision = Decision("replace", f"finished model at {finished}")
    else:
        decision = training_plan(config, inspect_finished=True).decision
    decision = lineage.check(inputs, decision)
    decision.show("train")
    if finished and decision.action != "skip":
        print("  Use --replace to rerun training with the existing model.")


def training_plan(config, *, inspect_finished=False):
    checkpoint = checkpoint_path(config, for_read=True)
    resume = config.run.recovery.resume
    project = ProjectFiles(config.project_root)
    warnings = ()
    receipt = run_manifest_path(config)
    # A queued CLI invocation can acquire the writer lock after another finishes.
    if (
        not inspect_finished
        and config._command_identity
        and "config_path" in config._command_identity
    ):
        if model := finished_model_path(config.run, config._command_identity):
            raise finished_model_error(config.run, model)
    previous = current_receipt(config.project_root, receipt, "train")
    if receipt.is_symlink():
        raise FileExistsError(f"Training receipt destination is occupied: {receipt}")
    if previous:
        owned = {
            previous["model_path"],
            *previous["outputs"],
            *previous["computation"].get("report", {}),
        }
    else:
        owned = set()
    model = Path(config.outputs.model_path)
    owner = (config._command_identity or {}).get("config_path")
    if model.is_file() and unfinished_model(project.root, model, receipt, owner):
        owned.add(project.name(model))
    for path in (model, Path(config.outputs.report_path)):
        if (
            path != receipt
            and (path.exists() or path.is_symlink())
            and project.name(path) not in owned
        ):
            # A local recovery checkpoint can finish an interrupted first publication.
            if (
                previous
                or not checkpoint.is_file()
                or checkpoint != checkpoint_path(config)
            ):
                raise FileExistsError(
                    f"Training output has no owning publication: {path}"
                )

    def fresh(reason):
        if resume.policy == "required":
            raise ValueError(
                f"Required checkpoint {checkpoint} cannot satisfy this run: {reason}"
            )
        start = config.initialize_from or "initial weights"
        return TrainingPlan(
            Decision(
                "train",
                reason,
                (f"Start from {start}", *phase_budget(config)),
                warnings,
            )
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
    saved = report["computation"] if report else {}
    same_checkpoint = bool(report) and checkpoint_matches(
        project, report["checkpoint_path"], saved
    )
    if report and not same_checkpoint:
        reason, warnings = compare_request(
            report["settings"], config._command_identity, project
        )
        return fresh(
            f"checkpoint changed: {checkpoint}" + (f"; {reason}" if reason else "")
        )
    envelope = None
    records, progress = [], {}
    if same_checkpoint:
        identity = report["settings"]
        dependencies = report["inputs"]
    else:
        envelope = load_checkpoint_for_plan(checkpoint, config.project_root)
        if (
            previous
            and previous["status"] == "superseded"
            and previous["run_id"] == envelope["phase_boundary"]["run_id"]
        ):
            return fresh("previous run was superseded before the first new checkpoint")
        records, dependencies, progress = checkpoint_details(envelope)
        identity = envelope["recovery"]["command_identity"]
    selection = envelope["recovery"]["input_selection"] if envelope else {}
    if envelope and not report:
        recovery = envelope["recovery"]
        started = (
            envelope["recovery_type"] == "policy"
            and recovery["phase_state"] is not None
            or envelope["recovery_type"] == "learning"
            and recovery["native_checkpoint"] is not None
        )
        selection = {
            **selection,
            "embedded_references": embedded_references(
                config, len(records) + int(started)
            ),
        }
    if not same_checkpoint:
        if not identity or "effective" not in identity:
            raise ValueError(f"Unsupported checkpoint settings at {checkpoint}")
        dependencies = {project.name(p): stamp for p, stamp in dependencies.items()}
        selection = {
            **selection,
            "embedded_references": [
                project.name(p) for p in selection.get("embedded_references", ())
            ],
        }
    if envelope:
        selection["validation_only"] = [
            project.name(p) for p in selection.get("validation_only", ())
        ]
    change, warnings = compare_request(identity, config._command_identity, project)
    from sequifier.planning.artifacts import comparison

    if change and (
        resume.policy != "required" or warnings and comparison.get().apply_new_defaults
    ):
        return fresh(change)
    changed = changed_dependencies(dependencies, {**selection, **saved}, project)
    if changed:
        return fresh(
            f"training input changed: {brief(changed)}"
            + (f"; {change}" if change else "")
        )
    if change:
        # Automatic reuse follows the authored command. A required checkpoint
        # follows the native runner's exact-resume compatibility rules.
        if envelope is None:
            envelope = load_checkpoint_for_plan(checkpoint, config.project_root)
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
                warnings,
            ),
            producing_settings=identity if warnings and not change else None,
        )
    saved_outputs = report["outputs"]
    auxiliary = saved["auxiliary"]
    previous = {p: saved_outputs[p] for p in auxiliary}
    changed_auxiliary = differences(previous, project.inventory(auxiliary))
    lost_data = [p for p in changed_auxiliary if auxiliary[p].get("trajectory")]
    if lost_data:
        return fresh(f"collected sequence data missing or changed: {brief(lost_data)}")
    phase_models = {project.name(phase["model_path"]) for phase in report["phases"]}
    if changed_models := differences(
        {p: saved_outputs[p] for p in phase_models}, project.inventory(phase_models)
    ):
        return fresh(
            f"selected phase model missing or changed: {brief(changed_models)}"
        )
    plan = publication_plan(config, report, changed_auxiliary)
    if warnings and not change:
        plan.producing_settings = identity
    plan.decision = replace(plan.decision, warnings=warnings)
    return plan


def publication_plan(config, report, changed_auxiliary):
    saved = report["computation"]
    expected = requested_exports(config, report)
    saved_outputs = report["outputs"]
    project = ProjectFiles(config.project_root)
    current = project.inventory([*expected, *phase_outputs(report)])
    missing = [
        path
        for path in expected
        if not matches(
            saved_outputs.get(project.name(path)), current[project.name(path)]
        )
    ]
    for graph, files in saved["external_files"].items():
        path = project.path(graph)
        if path in expected and path not in missing:
            previous = {p: saved_outputs[p] for p in files}
            if differences(previous, project.inventory(files)):
                missing.append(path)
    export_changed = saved["export"] != config.run.export.model_dump(mode="json")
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
        if not matches(saved_outputs.get(project.name(p)), current[project.name(p)])
    ]
    stale_reports = outdated_reports(config, report)
    if (
        missing
        or changed_phases
        or changed_auxiliary
        or export_changed
        or stale_reports
        or set(report["exports"]) != set(map(str, expected))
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
            tuple(map(project.path, changed_auxiliary)),
            bool(changed_phases),
            tuple([*changed_phases, *stale_reports]),
        )
    return TrainingPlan(Decision("skip"))


def repair_publication(config, plan):
    from sequifier.artifacts.model_artifact import (
        read_execution_artifact,
        save_model_artifact,
    )
    from sequifier.export.policy import export_policy_graphs

    project = ProjectFiles(config.project_root)
    report = dict(plan.report)
    checkpoint = checkpoint_path(config)
    validate_training_destinations(
        config, checkpoint, set(map(project.path, report["inputs"]))
    )
    requested = set(plan.exports)
    if (
        not requested
        and not plan.phases
        and not plan.auxiliary
        and report["computation"]["export"] == config.run.export.model_dump(mode="json")
        and set(report["exports"]) == set(map(str, requested_exports(config, report)))
    ):
        write_run_report(config, report)
        return
    if plan.phases:
        for phase in report["phases"]:
            if Path(phase["provenance"]["report_path"]) in plan.changed_publications:
                PhaseCommit(phase, {}).publish_report(config.project_root, force=True)
    if requested or plan.auxiliary:
        envelope = load_checkpoint_for_plan(
            Path(report["checkpoint_path"]), config.project_root
        )
        records, _, _ = checkpoint_details(envelope)
        if plan.auxiliary:
            from sequifier.planning.training_outputs import repair_auxiliary

            repair_auxiliary(report, plan.auxiliary, envelope, project)
        canonical = Path(config.outputs.model_path)
        if canonical in requested:
            selected = PhaseCommit.load(records[-1])
            artifact = read_execution_artifact(selected.model_path)
            if config.run_mode == "policy":
                from dataclasses import replace

                provenance = report_paths(report, project.name)
                for field in ("computation", "settings", "outputs"):
                    provenance.pop(field, None)
                provenance["inputs"] = sorted(report["inputs"])
                artifact = replace(
                    artifact,
                    metadata=replace(
                        artifact.metadata,
                        provenance={
                            **provenance,
                            "transfer": provenance["initialization"]["transfer"],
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
                        None, weights, options, only=requested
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
    report["_repaired"] = [
        project.name(p)
        for p in [*requested, *plan.auxiliary, *plan.changed_publications]
    ]
    publish_run_report(report, config)
