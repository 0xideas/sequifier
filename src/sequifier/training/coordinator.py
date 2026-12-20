"""Coordinate native training and commit portable handoffs."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sequifier.artifacts.backbone_repository import select_revision
from sequifier.artifacts.checkpoint_envelope import (
    checkpoint_envelope,
    phase_boundary,
    recovery_payload,
    require_phase_boundary,
)
from sequifier.artifacts.dependencies import (
    GROUPS,
    DependencyManifest,
    add_backbone_revision,
    add_initialization,
)
from sequifier.artifacts.extension import (
    coordinated_prefix,
    extension_size,
    pin_extension,
    prefix_config,
    prefix_settings,
)
from sequifier.artifacts.model_artifact import read_execution_artifact
from sequifier.artifacts.phase import CommittedPhases, PhaseCommit, PhasePublication
from sequifier.artifacts.reports import (
    PhaseResult,
    completed_run_report,
    publish_run_report,
    publish_training_outputs,
    run_report,
)
from sequifier.artifacts.run_checkpoint import (
    checkpoint_path,
    load_checkpoint_for_plan,
    phase_contract,
    select_run_checkpoint,
    training_resume_settings,
    write_checkpoint,
)
from sequifier.config.components import ResumeConfig
from sequifier.diagnostics import InputError
from sequifier.io.output_paths import run_manifest_path, validate_training_destinations
from sequifier.planning.artifacts import setting_difference
from sequifier.runtime.plan import (
    PhaseOutcome,
    RunIdentity,
    continuation_groups,
    new_run_id,
    run_phases,
)
from sequifier.training.metrics import progress_after
from sequifier.training.phase_runners import (
    PolicyPhaseGroup,
    SupervisedPhaseGroup,
    compile_phase_group,
)
from sequifier.training.rollout_sources import PendingGroup

if TYPE_CHECKING:
    from sequifier.config.train_config import ResolvedSequifierConfig
    from sequifier.integration import IntegrationSpec
    from sequifier.rl.run_state import PolicyRunResult


@dataclass(frozen=True)
class LearningRunResult:
    model_path: str
    checkpoint_path: str | None
    report_path: str
    phases: tuple[PhaseResult, ...]


def run_training(
    config: ResolvedSequifierConfig,
    *,
    integration_specs: tuple[IntegrationSpec, ...] = (),
    integration_instances: tuple[Any, ...] = (),
    semantic_optimizer_grouping: bool = False,
) -> LearningRunResult | PolicyRunResult | None:
    """Choose native execution and recovery services for the resolved plan."""
    from sequifier.config.train_config import ResolvedSequifierConfig

    if not isinstance(config, ResolvedSequifierConfig):
        raise TypeError("Training requires a canonical resolved config.")
    phases = (
        config._rollout_plan.ordered_phases
        if config._rollout_plan
        else config.training_plan
    )
    if (
        integration_specs or integration_instances or semantic_optimizer_grouping
    ) and not any(phase.algorithm == "supervised" for phase in phases):
        raise ValueError(
            "Custom integrations and semantic optimizer grouping require a supervised phase"
        )
    from sequifier.training.launch import launch_training

    return launch_training(
        config,
        integration_specs=integration_specs,
        integration_instances=integration_instances,
        semantic_optimizer_grouping=semantic_optimizer_grouping,
    )


def run_policy_plan(config) -> LearningRunResult | PolicyRunResult | None:
    return run_training(config)


def execute_policy_plan(
    config,
    environment,
    *,
    integration_specs=(),
    integration_instances=(),
    semantic_optimizer_grouping=False,
):
    """Use native policy recovery when the plan shares an actor representation."""
    from sequifier.config.training_resolution import policy_run_config
    from sequifier.rl.learner import execute_policy
    from sequifier.rl.prepared_inputs import PreparedTrainingInputs

    prepared = PreparedTrainingInputs.for_run(config)
    with prepared.run_scope():
        if config.run_mode == "policy":
            native = policy_run_config(config, config.training_plan)
            return execute_policy(native, prepared, environment=environment)
        from sequifier.integration import IntegrationManager

        integrations = (
            IntegrationManager(
                specs=integration_specs,
                instances=integration_instances,
                rank=environment.rank,
                world_size=environment.world_size,
                distributed=environment.distributed,
            )
            if integration_specs or integration_instances
            else None
        )
        return _run_learning_plan(
            config,
            prepared,
            environment,
            integrations=integrations,
            semantic_optimizer_grouping=semantic_optimizer_grouping,
        )


def _group_termination(result):
    if result["completion_reason"] == "integration_requested_stop":
        return result["completion_reason"]
    return "early_stopping" if result["stop_scope"] == "end_plan" else None


def _prepare_plan(config, groups, revision, state, completed, stopped, prior_training):
    manifest = DependencyManifest(config.project_root)
    add_initialization(manifest, config)
    add_backbone_revision(
        manifest, config, revision["revision_id"] if revision else None
    )
    committed = len(completed)
    last_data_phase = -1
    active = state["active"]
    for group in groups:
        if isinstance(group, PendingGroup):
            continue
        # A recoverable active phase can use the reference embedded in its checkpoint.
        recovering = (
            active is not None
            and active["index"] == group.index
            and state["native_checkpoint"] is not None
        )
        dependencies, last = group.preflight(
            state["dependencies"],
            max(0, committed - group.index + int(recovering)),
            finished=stopped or group.index + len(group.phases) <= committed,
            prior_training=prior_training,
        )
        manifest.merge(dependencies)
        last_data_phase = max(last_data_phase, last)
        if group.index + len(group.phases) <= committed:
            group.release()
    for group in groups:
        if isinstance(group, PendingGroup):
            continue
        validate_training_destinations(
            group.config,
            group.checkpoint,
            manifest.protected_paths,
            checkpoint_model_name=config.model_name,
            group=True,
        )
    return manifest, last_data_phase


def _native_policy_prefix(envelope):
    """Preserve the original policy runner across promotion and later retries."""
    if envelope and envelope["recovery_type"] == "learning":
        envelope = envelope["recovery"]["native_checkpoint"]
    if envelope and envelope["recovery_type"] == "policy":
        plan = envelope["recovery"]["plan"]
        if plan["phase_offset"] == 0:
            # A standalone policy run can include several optimizer resets.
            return len(plan["phases"])
    return 0


def compile_learning_plan(config, prepared, *, envelope=None):
    """Resolve the same phase groups and scheduler budgets for preview and recovery."""
    # Policy groups retain this parent, including resolved supervised budgets.
    config = config.model_copy()
    groups: list[PolicyPhaseGroup | SupervisedPhaseGroup | PendingGroup] = [
        compile_phase_group(config, phases, index, prepared)
        for index, phases in continuation_groups(
            config.training_plan,
            group_supervised=True,
            native_prefix=_native_policy_prefix(envelope),
        )
    ]
    config.training_plan = [phase for group in groups for phase in group.phases]
    if config._rollout_plan is not None:
        groups.extend(PendingGroup.planned(config, len(config.training_plan)))
    phases = [phase for group in groups for phase in group.phases]
    budgets = [phase.budget.model_dump() for phase in phases]
    return config, groups, phases, budgets


def learning_resume_settings(config, *, prefix=None):
    from sequifier.artifacts.resume import normalize_phases, normalize_run

    settings = training_resume_settings(config)
    settings["phases"] = [phase_contract(p) for p in config.training_plan[:prefix]]
    normalize_phases(settings["phases"])
    if config._rollout_plan is not None and (
        prefix is None or prefix > len(config.training_plan)
    ):
        authored = config._rollout_plan.model_dump(
            mode="json", exclude={"run": {"recovery", "retrain"}}
        )
        authored["plan"] = authored["plan"][:prefix]
        authored["phases"] = {
            name: authored["phases"][name] for name in authored["plan"]
        }
        normalize_run(authored, folder_inputs=True)
        normalize_phases([authored["phases"][name] for name in authored["plan"]])
        settings["deferred"] = authored
    return settings


def validate_learning_resume(config, state, settings, budgets, *, extension=0):
    from sequifier.artifacts.resume import validate_budget_changes

    if extension:
        saved = state["resume_settings"]
        prefix = prefix_config(config, extension, saved["dataset_training"])
        settings = prefix_settings(
            saved, learning_resume_settings(prefix, prefix=extension)
        )
        budgets = budgets[:extension]

    same_command = (
        state["command_identity"]
        and config._command_identity
        and (
            state["command_identity"]["effective"]
            == config._command_identity["effective"]
        )
    )
    if not same_command and (
        diff := setting_difference(state["resume_settings"], settings, ordered=True)
    ):
        raise InputError(
            f"Learning run checkpoint differs from the requested plan: {diff}"
        )
    completed = state["completed"]
    active = (
        None
        if completed and _group_termination(completed[-1]["result"])
        else len(completed)
    )
    validate_budget_changes(state["phase_budgets"], budgets, active)


def _run_learning_plan(
    config,
    prepared,
    environment,
    *,
    integrations=None,
    semantic_optimizer_grouping=False,
):
    from sequifier.training.distributed_strategy import on_writer, strategy_for

    strategy = strategy_for(environment, config.run.execution.distribution_settings)
    writer = strategy.rank == 0
    resume = config.run.recovery.resume or ResumeConfig()
    checkpoint = checkpoint_path(config)
    state = {
        "dependencies": {},
        "deferred_dependencies": {},
        "input_selection": {},
        "completed": [],
        "active": None,
        "native_checkpoint": None,
        "run_id": new_run_id(),
    }
    envelope = None
    selected_checkpoint = select_run_checkpoint(
        checkpoint_path(config, for_read=True), resume
    )
    resuming = selected_checkpoint is not None
    extension = 0
    if selected_checkpoint is not None:
        envelope = load_checkpoint_for_plan(selected_checkpoint, config.project_root)
        extension = extension_size(config, envelope)
    # Compare completed prefixes only after resolving loader-derived schedules.
    config, groups, phases, budgets = compile_learning_plan(
        config, prepared, envelope=envelope
    )
    if envelope is not None:
        state = (
            coordinated_prefix(config, envelope)
            if extension and envelope["recovery_type"] != "learning"
            else dict(recovery_payload(envelope, "learning"))
        )
        if integrations is not None and "supervised_integrations" in state:
            integrations.load_state_dict(state["supervised_integrations"])
    state["run_id"] = strategy.broadcast(state["run_id"])
    active = state["active"]
    resume_settings = learning_resume_settings(config)
    if envelope is not None and envelope["recovery_type"] == "learning":
        validate_learning_resume(
            config, state, resume_settings, budgets, extension=extension
        )
    if extension:
        # A supervised group or continued optimizer can span the former end.
        final = state.pop("final_checkpoint")
        for group in groups:
            if group.index < extension < group.index + len(group.phases):
                active = state["active"] = {
                    "index": group.index,
                    "phase_index": extension,
                    "run_id": state["run_id"],
                }
                state["native_checkpoint"] = final
                break
    state["command_identity"] = config._command_identity
    state["resume_settings"] = resume_settings
    state["phase_budgets"] = budgets
    state["seed"] = config.seed

    revision = None
    if not config.initialize_from and (
        not resuming or state["backbone_revision"] is not None
    ):
        revision = on_writer(
            strategy,
            lambda: select_revision(
                config.execution.backbone,
                config.backbone_repository_path,
                revision_id=state.get("backbone_revision"),
            ),
        )
    state["backbone_revision"] = revision["revision_id"] if revision else None
    identity = strategy.broadcast(RunIdentity.start(state["run_id"]))
    commits = state.pop("completed")
    if active is None and state["native_checkpoint"] is not None:
        raise ValueError("Embedded native checkpoint requires an active phase group")
    if active is not None:
        ends = {group.index: group.index + len(group.phases) for group in groups}
        start = active["index"]
        if (
            active["run_id"] != identity.run_id
            or start not in ends
            or not start <= len(commits) < ends[start]
            or active["phase_index"] != len(commits)
            or (state["native_checkpoint"] is None and start != len(commits))
        ):
            raise ValueError(
                "learning run checkpoint has an invalid active phase group"
            )
    stopped = bool(
        not extension
        and active is None
        and commits
        and _group_termination(commits[-1]["result"])
    )
    last_holdout = max(
        (i for i, p in enumerate(phases) if p.algorithm == "dpo" and p.evaluation),
        default=-1,
    )
    prior_training = set() if last_holdout > 0 else None
    manifest, last_data_phase = _prepare_plan(
        config, groups, revision, state, commits, stopped, prior_training
    )
    if last_holdout < len(config.training_plan):
        prior_training = None
    if resuming:
        manifest.validate(state["dependencies"], extending=bool(extension))
    from sequifier.planning.artifacts import ProjectFiles, require_same_inputs

    project = ProjectFiles(config.project_root)
    for recorded in state["deferred_dependencies"].values():
        expected = {project.name(path): stamp for path, stamp in recorded.items()}
        require_same_inputs(
            expected, project.inventory(expected), "Deferred training inputs changed"
        )
    validate_training_destinations(config, checkpoint, manifest.protected_paths)

    # Pin only after preflight, before loading the updated handoff and rollout paths.
    if extension and envelope is not None:
        pin_extension(config, envelope, strategy)
    completed = CommittedPhases.load(phases, commits)
    state["dependencies"] = manifest.identity
    selection = state["input_selection"]
    current_selection = manifest.selection()
    for kind in GROUPS:
        selection.setdefault(kind, {}).update(current_selection.get(kind, {}))

    if last_data_phase < len(completed):
        prepared.release_data()

    def artifact_before(index):
        return (
            completed[index - 1].model_path if index else config.initialize_from or None
        )

    initial = config.initialize_from
    initial_identity = {"path": initial} if initial else None

    def boundary(native):
        active = state["active"]
        return phase_boundary(
            identity.run_id,
            selected=completed.selected_model or initial_identity,
            active={
                **active,
                "native": native["phase_boundary"] if native is not None else None,
            }
            if active is not None
            else None,
        )

    if envelope is not None and not extension:
        require_phase_boundary(envelope, boundary(state["native_checkpoint"]))
    selected_model = envelope["model"] if envelope else None

    final_models = None

    def publish_models(commit, selections):
        nonlocal final_models
        completed.append(commit)
        state["active"] = None
        final_models = selections

    def save_boundary(*, native=None, pin=None, candidate_weights=None):
        nonlocal selected_model
        if selected_model is None and initial:
            selected_model = read_execution_artifact(initial).state_dict()
        payload = checkpoint_envelope(
            "learning",
            {
                **state,
                "native_checkpoint": native,
                "completed": completed.records(),
            },
            selected_model,
            boundary=boundary(native),
        )
        if candidate_weights is not None:
            payload["candidate_weights"] = candidate_weights
        write_checkpoint(payload, checkpoint, config, pin=pin)

    workspaces = set()

    def prepare_pending(group, scope, *, finished=False):
        nonlocal prior_training
        group, sources, workspace = group.compile(
            config,
            completed,
            artifact_before(group.index),
            prepared,
            strategy,
            identity.run_id,
            scope,
            run_scope=run_scope,
            workspaces=workspaces,
        )
        recovering = not finished and state["native_checkpoint"] is not None
        inputs, _ = group.preflight(
            state["deferred_dependencies"].get(str(group.index)),
            len(completed) - group.index + int(recovering),
            finished=finished,
            prior_training=prior_training,
        )
        inputs.substitute_prepared_inputs(workspace, sources)
        add_initialization(inputs, group.config, artifact_before(group.index))
        expected = state["deferred_dependencies"].setdefault(
            str(group.index), inputs.identity
        )
        inputs.validate(expected)
        inputs.revalidate()
        if group.index + len(group.phases) > last_holdout:
            prior_training = None
        return group, inputs

    def run_group(transition):
        with ExitStack() as scope:
            return execute_group(transition.phase, scope)

    def execute_group(group, scope):
        index = group.index
        manifest.revalidate()
        active = state["active"]
        if active is None:
            active = {
                "index": index,
                "phase_index": index,
                "run_id": identity.run_id,
            }
            state["active"] = active
            if group.phases[0].latest_checkpoints.enabled:
                on_writer(strategy, save_boundary)
        if isinstance(group, PendingGroup):
            group, inputs = prepare_pending(group, scope)
            group_selection = inputs.selection()
            for kind in GROUPS:
                selection[kind].update(group_selection.get(kind, {}))
            validate_training_destinations(
                group.config,
                group.checkpoint,
                inputs.protected_paths,
                checkpoint_model_name=config.model_name,
                group=True,
            )
        native = state["native_checkpoint"]
        state["native_checkpoint"] = None

        def save_progress(payload, commit: PhaseCommit | None, pin):
            nonlocal selected_model
            if commit is not None:
                completed.append(commit)
                selected_model = payload["model"]
            if len(completed) == index + len(group.phases) or (
                commit is not None and _group_termination(commit.result)
            ):
                state["active"] = None
                if isinstance(group, SupervisedPhaseGroup) and integrations is not None:
                    state["supervised_integrations"] = payload["recovery"][
                        "integration_state"
                    ]["values"]
            else:
                active["phase_index"] = len(completed)
            if commit is not None and (
                len(completed) == len(phases) or _group_termination(commit.result)
            ):
                state["final_checkpoint"] = payload
            save_boundary(
                native=payload if state["active"] is not None else None,
                pin=pin,
                candidate_weights=payload.get("candidate_weights"),
            )

        group_offset = progress_after(
            completed[:index],
            0,
        )
        supervised_options = (
            {
                "integrations": integrations,
                "semantic_optimizer_grouping": semantic_optimizer_grouping,
            }
            if isinstance(group, SupervisedPhaseGroup)
            else {}
        )
        group.run(
            artifact_before(index),
            identity,
            PhasePublication(
                save_progress,
                publish_models=publish_models,
                global_step_offset=group_offset,
                native_resume=native,
                following_phase=phases[index + len(group.phases)]
                if index + len(group.phases) < len(phases)
                else None,
            ),
            revision or {},
            environment,
            previous_commit=completed[index - 1] if index else None,
            **supervised_options,
        )
        native_records, current = strategy.broadcast(
            (completed.records(), state["active"])
        )
        if not writer:
            for record in native_records[len(completed) :]:
                completed.append(PhaseCommit.load(record))
            state["active"] = current
        group.release()
        result = completed[-1].result
        termination = _group_termination(result)
        if termination is None and len(completed) != index + len(group.phases):
            raise ValueError("native phase group returned before committing its phases")
        return PhaseOutcome(None, result["stop_scope"], termination)

    def finish_group(transition, outcome):
        if transition.phase.index <= last_data_phase < len(completed):
            prepared.release_data()

    next_index = state["active"]["index"] if state["active"] else len(completed)
    start = next(
        (offset for offset, group in enumerate(groups) if group.index == next_index),
        len(groups),
    )
    if start == len(groups) and next_index != len(phases) and not stopped:
        raise ValueError("learning run checkpoint is between inconsistent phase groups")
    publication_checkpoint = checkpoint
    if (
        selected_checkpoint is not None
        and state["active"] is None
        and (start == len(groups) or stopped)
    ):
        publication_checkpoint = selected_checkpoint
        report = on_writer(
            strategy,
            lambda: completed_run_report(
                config, publication_checkpoint, identity.run_id, completed
            ),
        )
        if report is not None:
            return _learning_result(config, report)
    with ExitStack() as run_scope:
        # Completed rollout consumers are absent from ordinary preflight. Rebuild
        # their training coverage only if a remaining DPO holdout needs it.
        if not stopped and last_holdout >= next_index:
            for group in groups[:start]:
                if isinstance(group, PendingGroup) and group.phases[0].algorithm in (
                    "policy_imitation",
                    "iql",
                    "dpo",
                ):
                    with ExitStack() as scope:
                        prepare_pending(group, scope, finished=True)
        completion_reason = run_phases(
            groups,
            run_group,
            finish_group,
            start=start,
            terminal_reason=_group_termination(completed[-1].result)
            if stopped and state["active"] is None
            else None,
        )

    def publish_final():
        initialization = (
            completed[0]
            .result["provenance"]
            .get("actor_initialization", {"path": config.initialize_from})
        )
        prepared.close()
        # Generated rows are outputs of this run. Recovery keeps their exact
        # snapshot, but re-export only depends on the external training inputs.
        collections = {
            Path(c.collection_snapshot).parent
            for c in completed
            if c.collection_snapshot
        }

        def external(entries):
            return {
                path: value
                for path, value in entries.items()
                if Path(path).parent not in collections
            }

        manifest_report = run_report(
            config.outputs,
            publication_checkpoint,
            identity,
            completed,
            resume=resume,
            completion_reason=completion_reason,
            input_selection={
                kind: external(entries) for kind, entries in selection.items()
            },
            source_provenance={
                **manifest.identity,
                **external(
                    {
                        path: stamp
                        for inputs in state["deferred_dependencies"].values()
                        for path, stamp in inputs.items()
                    }
                ),
            },
            initialization=initialization,
            backbone_parent_revision_id=state["backbone_revision"],
            **publish_training_outputs(
                config,
                publication_checkpoint,
                state["backbone_revision"],
                identity.run_id,
                completed[-1].result,
                selections=final_models,
            ),
            resource_accounting=prepared.accounting.snapshot(),
        )
        publish_run_report(manifest_report, config)
        return manifest_report

    manifest_report = on_writer(strategy, publish_final)
    return _learning_result(config, manifest_report)


def published_training_result(config):
    """Return a local view of the result written by a spawned worker group."""

    from sequifier.planning.training import load_report
    from sequifier.rl.checkpoint import load_policy
    from sequifier.rl.learner import restore_policy_versions
    from sequifier.rl.run_state import ActorRepresentation, PolicyRunResult

    report = load_report(config, checkpoint_path(config, for_read=True))
    if not report:
        report = load_report(config, checkpoint_path(config))
    checkpoint = report["checkpoint_path"]
    if config.run_mode == "coordinated":
        return _learning_result(config, report)
    actor = load_policy(
        report["model_path"],
        device="cpu",
        interface_name=config.training_plan[-1].model_interface,
    )
    restore_policy_versions(actor, config.training_plan, report["phases"])
    actor.transfer_report = report["initialization"]["transfer"]
    return PolicyRunResult(
        actor.eval(),
        tuple(PhaseResult.model_validate(phase) for phase in report["phases"]),
        ActorRepresentation.from_actor(actor),
        report["model_path"],
        str(run_manifest_path(config)),
        checkpoint,
    )


def _learning_result(config, manifest_report):
    return LearningRunResult(
        config.outputs.model_path,
        manifest_report["checkpoint_path"],
        str(run_manifest_path(config)),
        tuple(PhaseResult.model_validate(phase) for phase in manifest_report["phases"]),
    )
