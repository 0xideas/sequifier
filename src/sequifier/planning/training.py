"""Decide training, exact continuation and publication from native run artifacts."""

from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

from sequifier.artifacts.dependencies import dependency_path
from sequifier.artifacts.reports import publish_run_report, report_paths
from sequifier.artifacts.run_checkpoint import checkpoint_path, load_checkpoint_for_plan
from sequifier.diagnostics import InputError
from sequifier.io.output_paths import run_manifest_path, validate_training_destinations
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
    restore_training_manifest,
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
    # Saving at a different safe boundary does not change the training request.
    for phase in settings["phases"].values():
        phase.pop("checkpoints", None)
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
    lock = training_lock(checkpoint)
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


def _appending(run, previous, identity):
    from sequifier.artifacts.extension import extends_plan

    return previous and not run.retrain and extends_plan(previous["settings"], identity)


def completed_request(run, identity, *, preview, replace=False, lineage=None):
    """Check a completed publication before fitting policy metadata or loading tensors."""
    from sequifier.io.output_paths import resolve_training_output_paths

    run = run.model_copy(deep=True)
    resolve_training_output_paths(run)
    manifest_only = False
    reexport = False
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
            receipt = current_receipt(run.project_root, run_manifest_path(run), "train")
            if _appending(run, receipt, identity):
                return False
            reexport = bool(
                receipt
                and receipt["computation"]["export"]
                != run.export.model_dump(mode="json")
                and receipt["settings"].get("config_path")
                == identity.get("config_path")
            )
            if run.retrain or (run_manifest_path(run).exists() and not reexport):
                raise finished_model_error(run, model)
            manifest_only = not reexport
        else:
            from sequifier.purge import purge

            config_path = str(Path(run.project_root) / identity["config_path"])
            if preview:
                print(
                    f"Would replace outputs owned by {config_path} and train '{run.model_name}', "
                    "preserving checkpoint history and shared backbone repositories."
                )
                return True
            purge(config_path, project_root=run.project_root, replacement=True)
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
        work = training_plan(config, inspect_finished=manifest_only or reexport)
        if reexport and work.decision.action not in {"export", "publish"}:
            raise finished_model_error(run, run.outputs.model_path)
        if manifest_only and work.decision.action != "restore":
            raise finished_model_error(run, run.outputs.model_path)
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
            path = dependency_path(Path(config.project_root) / reference.path)
            (ready if index < committed else pending).add(path)
    if config.initialize_from:
        pending.add(dependency_path(Path(config.project_root) / config.initialize_from))
    return sorted(ready - pending)


def checkpoint_matches(project, path, saved):
    return path is None or not differences(
        saved["checkpoint"], project.inventory([path])
    )


def changed_dependencies(dependencies, saved, project):
    optional = set(saved.get("embedded_references", ()))
    current = project.inventory(dependencies)
    if missing := [
        p for p, stamp in current.items() if not stamp and p not in optional
    ]:
        raise FileNotFoundError(f"Missing training input: {brief(missing)}")
    changed = [
        p
        for p in input_changes(project, dependencies, current)
        if current[p] or p not in optional
    ]
    from sequifier.artifacts.dependencies import changed_groups

    changed.extend(changed_groups(saved, project))
    return changed


def load_report(config, checkpoint):
    project = ProjectFiles(config.project_root)
    record = current_receipt(config.project_root, run_manifest_path(config), "train")
    if (
        record
        and record["status"] == "complete"
        and project.name(checkpoint)
        in {
            record["checkpoint_path"] or project.name(checkpoint_path(config)),
            record["computation"]["selected_checkpoint"],
        }
    ):
        return report_paths(record, lambda name: str(project.path(name)))
    return {}


def phase_outputs(report):
    for phase in report["phases"]:
        yield Path(phase["model_path"])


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
            if name in repaired:
                # The graph and its tensor files were published together.
                repaired.update(project.name(p) for p in external[graph])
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
        report["inputs"] = {
            project.name(path): stamp for path, stamp in report["inputs"].items()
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
                if selected != project.name(checkpoint_path(config)):
                    report["inputs"].update(project.require([selected]))
    observations = project.inventory(outputs)
    if report["checkpoint_path"]:
        checkpoint = project.name(report["checkpoint_path"])
        if checkpoint in report["inputs"]:
            # A terminal resume can publish directly from a read-only backup.
            observations.pop(checkpoint, None)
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
        else project.inventory([report["checkpoint_path"]])
        if report["checkpoint_path"]
        else {},
        "export": config.run.export.model_dump(mode="json"),
    }


def phase_budget(config, completed=0, progress=None):
    from sequifier.config.train_config import SequifierConfig

    if isinstance(config, SequifierConfig):
        phases = config.ordered_phases
    elif config._rollout_plan:
        phases = config._rollout_plan.ordered_phases
    else:
        phases = config.training_plan
    lines = []
    for index, phase in enumerate(phases[completed:], completed):
        limits = phase.budget.model_dump(exclude_none=True)
        batches = limits.pop("batches_per_epoch", None)
        completed_units = (progress or {}) if index == completed else {}
        budgets = []
        for unit, value in limits.items():
            remaining = max(value - completed_units.get(unit, 0), 0)
            budgets.append(f"{remaining} {unit.replace('_', ' ')}")
        budget = " / ".join(budgets)
        if batches is not None:
            budget += f" of {batches} batches"
        lines.append(f"{phase.name} ({phase.algorithm}, up to {budget})")
        epoch = completed_units.get("epochs", 0) + 1
        if batches is not None and epoch <= limits["epochs"]:
            from sequifier.training.mixing import ProportionalMix

            quotas, totals = ProportionalMix(phase).summary(epoch)
            for source, quota, total in zip(phase.sources, quotas, totals):
                lines.append(
                    f"{source.source} ({quota} batches in epoch {epoch}, "
                    f"{total} in the full phase)"
                )
        collection = getattr(phase, "collection", None)
        if collection is not None and collection.capture is not None:
            from sequifier.io.output_paths import collection_directory

            private = collection.output is None
            purpose = "Internal" if private else "Public"
            directory = collection_directory(config.run, phase.name, private=private)
            lines.append(
                f"{purpose} collection {directory}/<run>/manifest.json "
                "(Parquet parts and optional static data)"
            )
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
    # A coordinated run embeds the active group's supervised epoch cursor.
    # Rounding can give the next epoch different quotas from the first one.
    native = recovery["native_checkpoint"]
    progress = {}
    if native is not None and native["recovery_type"] == "supervised":
        _, _, progress = checkpoint_details(native)
    return recovery["completed"], dependencies, progress


def requested_exports(config, report):
    from sequifier.export.service import export_plan

    return list(
        dict.fromkeys(export_plan(config, report["weight_selections"]).values())
    )


def checkpoint_mismatch(config, envelope, *, extension=0):
    kind = envelope["recovery_type"]
    if kind == "supervised" and config.run_mode == "supervised":
        from sequifier.artifacts.dependencies import (
            add_backbone_revision,
            supervised_dependencies,
        )
        from sequifier.artifacts.run_checkpoint import RunCheckpoint
        from sequifier.training.checkpoint_service import CheckpointCompatibility
        from sequifier.training.runtime import PreparedSupervisedGroup

        saved = RunCheckpoint.from_state_dict(envelope)
        current = PreparedSupervisedGroup.compile(config).config
        dependencies = supervised_dependencies(config)
        add_backbone_revision(
            dependencies, config, saved.run_state["backbone_parent_revision_id"]
        )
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
    if config.run_mode == "coordinated" and (kind == "learning" or extension):
        from sequifier.artifacts.extension import coordinated_prefix
        from sequifier.rl.prepared_inputs import PreparedTrainingInputs
        from sequifier.training.coordinator import (
            compile_learning_plan,
            learning_resume_settings,
            validate_learning_resume,
        )

        prepared = PreparedTrainingInputs(config.project_root)
        with prepared.run_scope():
            compiled, _, _, budgets = compile_learning_plan(
                config, prepared, envelope=envelope
            )
            if kind != "learning":
                coordinated_prefix(compiled, envelope)
                return None
            try:
                validate_learning_resume(
                    compiled,
                    envelope["recovery"],
                    learning_resume_settings(compiled),
                    budgets,
                    extension=extension,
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
    producing_settings: dict | None = None

    def show_preview(self, config):
        from sequifier.planning.dependencies import publication_notice

        self.decision.show("train")
        if self.decision.action == "skip":
            return
        if self.report is None:
            from sequifier.io.output_paths import (
                alternate_model_path,
                model_export_directory,
            )

            run = config.run
            paths = [
                Path(run.outputs.model_path),
                checkpoint_path(run, resume=run.recovery.resume),
                run_manifest_path(run),
            ]
            print(f"  Training outputs {brief(paths)}")
            publication_notice(
                run.project_root,
                [*paths, model_export_directory(run)],
                possible=[alternate_model_path(run, name) for name in ("best", "last")],
            )
        else:
            paths = [*self.exports, *self.auxiliary, run_manifest_path(config)]
            recorded = [
                *self.report["exports"],
                *self.auxiliary,
                run_manifest_path(config),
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
    paths = set(manifest.identity)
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
    lineage.show(
        decision,
        "Use --replace to rerun training with the existing model." if finished else "",
    )


def preview_new_training(authored):
    """A fresh plan only needs declared budgets, destinations and source bindings."""
    from sequifier.config.training_resolution import TrainingSources, _active_datasets
    from sequifier.io.output_paths import resolve_training_output_paths
    from sequifier.rl.prepared_inputs import PreparedTrainingInputs

    if not any(
        phase.algorithm != "supervised" and phase.source_kind != "none"
        for phase in authored.ordered_phases
    ):
        return False
    run = authored.run
    resume = run.recovery.resume
    checkpoint = checkpoint_path(run, resume=resume, for_read=True)
    if (
        resume.policy == "required"
        or checkpoint.exists()
        or run_manifest_path(run).exists()
    ):
        return False
    resolve_training_output_paths(run)
    if Path(run.outputs.model_path).exists():
        return False
    root = Path(run.project_root)
    prepared = PreparedTrainingInputs(run.project_root)
    datasets = _active_datasets(authored, authored.ordered_phases, root, prepared)
    if not any(
        part.type == "sequence" and part.format != "prepared"
        for dataset in datasets.values()
        for part in dataset.sources.values()
    ):
        return False
    from sequifier.training.rollout_sources import plan_rollouts

    plan_rollouts(authored)
    sources = TrainingSources(
        authored.model_copy(update={"datasets": datasets}), root, None
    )
    for part in sources.physical.values():
        if part.spec.type == "sequence":
            prepared.source(part.spec, root)
    reason = "fresh run requested" if run.retrain else f"no checkpoint at {checkpoint}"
    fresh_plan(authored, reason).show_preview(authored)
    return True


def fresh_plan(config, reason, warnings=()):
    if config.initialize_from:
        start = config.initialize_from
    elif repository := config.model.backbone.repository:
        start = f"the latest revision of backbone {repository.backbone_id!r}"
        if repository.load_policy == "if_exists":
            start += " or initial weights if the repository is empty"
    else:
        start = "initial weights"
    return TrainingPlan(
        Decision(
            "train", reason, (f"Start from {start}", *phase_budget(config)), warnings
        )
    )


def training_plan(config, *, inspect_finished=False):
    checkpoint = checkpoint_path(config, for_read=True)
    resume = config.run.recovery.resume
    project = ProjectFiles(config.project_root)
    warnings = ()
    receipt = run_manifest_path(config)
    previous = current_receipt(config.project_root, receipt, "train")
    appending = _appending(config.run, previous, config._command_identity)
    # A queued CLI invocation can acquire the writer lock after another finishes.
    if (
        not inspect_finished
        and not appending
        and config._command_identity
        and "config_path" in config._command_identity
    ):
        if model := finished_model_path(config.run, config._command_identity):
            raise finished_model_error(config.run, model)
    if receipt.is_symlink():
        raise FileExistsError(f"Training receipt destination is occupied: {receipt}")
    if previous:
        owned = {
            previous["model_path"],
            *previous["outputs"],
        }
    else:
        owned = set()
    model = Path(config.outputs.model_path)
    owner = (config._command_identity or {}).get("config_path")
    if model.is_file() and unfinished_model(project.root, model, receipt, owner):
        owned.add(project.name(model))
    if (
        (model.exists() or model.is_symlink())
        and project.name(model) not in owned
        and (
            previous
            or not checkpoint.is_file()
            or checkpoint != checkpoint_path(config)
        )
    ):
        raise FileExistsError(f"Training output has no owning publication: {model}")

    def fresh(reason):
        if resume.policy == "required":
            raise InputError(
                f"Required checkpoint {checkpoint} cannot satisfy this run: {reason}"
            )
        return fresh_plan(config, reason, warnings)

    if config.run.retrain:
        return fresh("fresh run requested")
    report = load_report(config, checkpoint)
    if appending and previous:
        if not previous["checkpoint_path"] or not checkpoint.is_file():
            raise InputError(
                "Appending phases requires the completed run's final checkpoint"
            )
        # A previous attempt at the extension may have advanced latest already.
        report = {}
    if not checkpoint.is_file() and (not report or report["checkpoint_path"]):
        if resume.policy == "required":
            raise FileNotFoundError(
                f"Required run checkpoint does not exist: {checkpoint}"
            )
        return fresh(f"no checkpoint at {checkpoint}")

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
            and not appending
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
            raise InputError(f"Unsupported checkpoint settings at {checkpoint}")
        dependencies = {project.name(p): stamp for p, stamp in dependencies.items()}
        selection = {
            **selection,
            "embedded_references": [
                project.name(p) for p in selection.get("embedded_references", ())
            ],
        }
    change, warnings = compare_request(identity, config._command_identity, project)
    from sequifier.planning.artifacts import comparison

    if appending and previous and envelope:
        from sequifier.artifacts.extension import extension_size

        if envelope["phase_boundary"]["run_id"] != previous["run_id"]:
            raise InputError("The selected checkpoint belongs to a different run")
        if count := extension_size(config, envelope):
            if changed := changed_dependencies(dependencies, selection, project):
                raise InputError(
                    f"Cannot extend training. Training inputs changed ({len(changed)}): {brief(changed)}"
                )
            if reason := checkpoint_mismatch(config, envelope, extension=count):
                raise InputError(f"Cannot extend the completed plan: {reason}")
            return TrainingPlan(
                Decision("resume", "appended phases", phase_budget(config, count))
            )
        if change:
            raise InputError(f"Cannot resume the extended plan: {change}")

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
    phase_models = {
        project.name(phase["model_path"]) for phase in report["phases"][:-1]
    }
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


def reuse_portable_completion(config):
    """A completed Python run may have left latest at an earlier transaction."""
    from sequifier.artifacts.reports import resolved_settings

    if config.run.retrain or config.run.recovery.resume.checkpoint_path:
        return False
    report = load_report(config, checkpoint_path(config))
    if not report or report["checkpoint_path"]:
        return False
    saved = report["settings"]["effective"]
    current = resolved_settings(config)["effective"]
    if current != saved:
        if len(current["training_plan"]) > len(
            saved.get("training_plan", report["phases"])
        ):
            raise InputError(
                "Appending phases requires the completed run's final checkpoint"
            )
        raise ValueError(
            "Completed run has different settings. Use run.retrain for a new run."
        )
    plan = publication_plan(config, report, ())
    if plan.report:
        repair_publication(config, plan)
    return True


def publication_plan(config, report, changed_auxiliary):
    saved = report["computation"]
    expected = requested_exports(config, report)
    saved_outputs = report["outputs"]
    project = ProjectFiles(config.project_root)
    current = project.inventory(expected)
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
        from sequifier.config.ownership import ExportSettings

        previous_layers = ExportSettings.model_validate(
            saved["export"]
        ).embedding_layer_names
        if previous_layers != config.run.export.embedding_layer_names:
            missing = list(expected)
    if export_changed or any(path.suffix == ".onnx" for path in missing):
        missing = [p for p in expected if p.suffix == ".onnx" or p in missing]
    changed = [*missing, *changed_auxiliary]
    if changed or export_changed or set(report["exports"]) != set(map(str, expected)):
        return TrainingPlan(
            Decision(
                "export" if missing else "publish",
                "requested publication is missing or changed",
                (brief(changed) or "Update run manifest",),
            ),
            report,
            tuple(missing),
            tuple(map(project.path, changed_auxiliary)),
        )
    manifest = run_manifest_path(config)
    if not manifest.is_file():
        return TrainingPlan(
            Decision("restore", "run manifest is missing", (str(manifest),)), report
        )
    return TrainingPlan(Decision("skip"))


def repair_publication(config, plan):
    from sequifier.artifacts.model_selection import checkpoint_exports
    from sequifier.export.service import export_paths_by_selection, publish_exports

    project = ProjectFiles(config.project_root)
    report = dict(plan.report)
    checkpoint = checkpoint_path(config)
    validate_training_destinations(
        config, checkpoint, set(map(project.path, report["inputs"]))
    )
    requested = set(plan.exports)
    if plan.decision.action == "restore":
        restore_training_manifest(
            config.project_root, run_manifest_path(config), report["publication"]
        )
        return
    canonical = Path(config.outputs.model_path)
    replace_graphs = any(p.suffix == ".onnx" for p in requested) or (
        report["computation"]["export"] != config.run.export.model_dump(mode="json")
    )
    identities = report["weight_selections"]
    if requested or plan.auxiliary or replace_graphs:
        from functools import cache

        from sequifier.artifacts.model_artifact import read_execution_artifact

        @cache
        def selections():
            return checkpoint_exports(
                load_checkpoint_for_plan(
                    Path(report["checkpoint_path"]), config.project_root
                )
            )[1]

        def artifact_for(name):
            if report["checkpoint_path"]:
                return selections()(name)
            # Every available selection was published as a portable model.
            paths = report["export_paths_by_selection"][name]
            return read_execution_artifact(
                next(p for p in paths if p.lower().endswith(".pt"))
            )

        if plan.auxiliary:
            from sequifier.planning.training_outputs import repair_auxiliary

            repair_auxiliary(report, plan.auxiliary, artifact_for, project)
        if requested or replace_graphs:
            publish_exports(
                config,
                identities,
                artifact_for,
                canonical=canonical in requested,
                portable=any(
                    p != canonical and p.suffix.lower() == ".pt" for p in requested
                ),
                optional=replace_graphs,
            )
    report.update(
        model_path=config.outputs.model_path,
        exports=list(map(str, requested_exports(config, report))),
        export_paths_by_selection=export_paths_by_selection(
            config, report["weight_selections"]
        ),
    )
    report["_repaired"] = [project.name(p) for p in [*requested, *plan.auxiliary]]
    publish_run_report(report, config)
