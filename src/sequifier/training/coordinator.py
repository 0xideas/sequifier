"""Coordinate native training and commit portable handoffs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sequifier.artifacts.backbone_repository import (
    publish_selected_backbone,
    select_revision,
)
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
from sequifier.artifacts.model_artifact import ModelArtifact, read_execution_artifact
from sequifier.artifacts.phase import (
    CommittedPhases,
    PhaseCommit,
    PhasePublication,
    publish_phase_reports,
)
from sequifier.artifacts.reports import (
    completed_run_report,
    publish_run_report,
    publish_selected_model,
    run_report,
)
from sequifier.artifacts.run_checkpoint import (
    checkpoint_path,
    phase_contract,
    select_run_checkpoint,
    training_resume_settings,
    write_checkpoint,
)
from sequifier.config.components import ResumeConfig
from sequifier.io.output_paths import policy_graph_paths, validate_training_destinations
from sequifier.planning.artifacts import setting_difference
from sequifier.runtime.plan import (
    PhaseOutcome,
    RunIdentity,
    continuation_groups,
    new_run_id,
    run_phases,
)
from sequifier.training.metrics import (
    model_metric_tables,
    progress_after,
    restore_metric_positions,
)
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
    checkpoint_path: str
    report_path: str
    phases: tuple[dict, ...]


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
    if config.run_mode != "supervised" and (
        integration_specs or integration_instances or semantic_optimizer_grouping
    ):
        raise ValueError(
            "policy phases do not support custom integrations or parameter grouping"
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


def execute_policy_plan(config, environment):
    """Use native policy recovery when the plan shares an actor representation."""
    from sequifier.config.training_resolution import policy_run_config
    from sequifier.rl.learner import execute_policy
    from sequifier.rl.prepared_inputs import PreparedTrainingInputs

    prepared = PreparedTrainingInputs.for_run(config)
    with prepared.run_scope():
        if config.run_mode == "policy":
            native = policy_run_config(config, config.training_plan)
            return execute_policy(native, prepared, environment=environment)
        return _run_learning_plan(config, prepared, environment)


def _prepare_plan(config, groups, revision, state, completed):
    manifest = DependencyManifest(config.project_root)
    add_initialization(manifest, config)
    add_backbone_revision(
        manifest, config, revision["revision_id"] if revision else None
    )
    committed = len(completed)
    stopped = bool(completed and completed[-1].result["stop_scope"] == "end_plan")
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


def learning_resume_settings(config):
    from sequifier.artifacts.resume import normalize_phases, normalize_run

    settings = training_resume_settings(config)
    settings["phases"] = [phase_contract(p) for p in config.training_plan]
    normalize_phases(settings["phases"])
    if config._rollout_plan is not None:
        authored = config._rollout_plan.model_dump(
            mode="json", exclude={"run": {"recovery", "retrain"}}
        )
        normalize_run(authored, folder_inputs=True)
        normalize_phases([authored["phases"][name] for name in authored["plan"]])
        settings["deferred"] = authored
    return settings


def validate_learning_resume(config, state, settings, budgets):
    from sequifier.artifacts.resume import validate_budget_changes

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
        raise ValueError(
            f"learning run checkpoint differs from the requested plan: {diff}"
        )
    completed = state["completed"]
    active = (
        None
        if completed and completed[-1]["result"]["stop_scope"] == "end_plan"
        else len(completed)
    )
    validate_budget_changes(state["phase_budgets"], budgets, active)


def _run_learning_plan(config, prepared, environment):
    from sequifier.training.distributed_strategy import on_writer, strategy_for

    strategy = strategy_for(environment, config.run.execution.distribution_settings)
    writer = strategy.rank == 0
    resume = config.run.recovery.resume or ResumeConfig()
    checkpoint = checkpoint_path(config)
    state = {
        "dependencies": {},
        "deferred_dependencies": {},
        "deferred_validation_only": {},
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
    if selected_checkpoint is not None:
        from sequifier.artifacts.run_checkpoint import load_checkpoint_for_plan

        envelope = load_checkpoint_for_plan(selected_checkpoint, config.project_root)
        state = recovery_payload(envelope, "learning")
    state["run_id"] = strategy.broadcast(state["run_id"])
    active = state["active"]
    # Policy groups retain this parent, including resolved supervised scheduler budgets.
    config = config.model_copy()
    groups: list[PolicyPhaseGroup | SupervisedPhaseGroup | PendingGroup] = [
        compile_phase_group(config, phases, index, prepared)
        for index, phases in continuation_groups(
            config.training_plan, group_supervised=True
        )
    ]
    config.training_plan = [phase for group in groups for phase in group.phases]
    resume_settings = learning_resume_settings(config)
    if config._rollout_plan is not None:
        groups.extend(PendingGroup.planned(config, len(config.training_plan)))
    phases = [phase for group in groups for phase in group.phases]
    budgets = [phase.budget.model_dump() for phase in phases]
    if resuming:
        validate_learning_resume(config, state, resume_settings, budgets)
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
    completed = CommittedPhases.load(phases, state.pop("completed"))
    if active is None and state["native_checkpoint"] is not None:
        raise ValueError("Embedded native checkpoint requires an active phase group")
    if active is not None:
        ends = {group.index: group.index + len(group.phases) for group in groups}
        start = active["index"]
        if (
            active["run_id"] != identity.run_id
            or start not in ends
            or not start <= len(completed) < ends[start]
            or active["phase_index"] != len(completed)
            or (state["native_checkpoint"] is None and start != len(completed))
        ):
            raise ValueError(
                "learning run checkpoint has an invalid active phase group"
            )
    manifest, last_data_phase = _prepare_plan(
        config, groups, revision, state, completed
    )
    if resuming:
        manifest.validate(state["dependencies"])
    state["dependencies"] = manifest.identity
    selection = state["input_selection"]
    current_selection = manifest.selection()
    for kind in GROUPS:
        selection.setdefault(kind, {}).update(current_selection.get(kind, {}))
    selection["validation_only"] = sorted(manifest.validation_only)
    from sequifier.planning.artifacts import ProjectFiles, differences

    project = ProjectFiles(config.project_root)
    for group_index, recorded in state["deferred_dependencies"].items():
        ignored = set(state["deferred_validation_only"][group_index])
        expected = {
            project.name(path): stamp
            for path, stamp in recorded.items()
            if path not in ignored
        }
        if changed := differences(expected, project.inventory(expected)):
            raise ValueError(f"Deferred training inputs changed: {changed}")
    validate_training_destinations(config, checkpoint, manifest.protected_paths)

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

    if envelope is not None:
        require_phase_boundary(envelope, boundary(state["native_checkpoint"]))
        if writer:
            restore_metric_positions(
                model_metric_tables(
                    config.project_root,
                    config.model_name,
                    config.study_name,
                    recorded=state["metric_positions"],
                ),
                identity.run_id,
                state["metric_positions"],
            )

    selected_model = envelope["model"] if envelope else None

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
                "metric_positions": {
                    path.name: path.stat().st_size
                    for path, _ in model_metric_tables(
                        config.project_root, config.model_name, config.study_name
                    )
                },
            },
            selected_model,
            boundary=boundary(native),
        )
        if candidate_weights is not None:
            payload["candidate_weights"] = candidate_weights
        write_checkpoint(payload, checkpoint, config, pin=pin)

    def run_group(transition):
        group = transition.phase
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
            on_writer(strategy, save_boundary)
        if isinstance(group, PendingGroup):
            group, inputs = group.compile(
                config, completed, artifact_before(group.index), prepared, strategy
            )
            recovering = state["native_checkpoint"] is not None
            deps, _ = group.preflight(
                state["deferred_dependencies"].get(str(group.index)),
                len(completed) - group.index + int(recovering),
            )
            inputs.merge(deps)
            expected = state["deferred_dependencies"].setdefault(
                str(group.index), inputs.identity
            )
            state["deferred_validation_only"][str(group.index)] = sorted(
                inputs.validation_only
            )
            group_selection = inputs.selection()
            for kind in GROUPS:
                selection[kind].update(group_selection.get(kind, {}))
            inputs.validate(expected)
            inputs.revalidate()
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
                commit is not None and commit.result["stop_scope"] == "end_plan"
            ):
                state["active"] = None
            else:
                active["phase_index"] = len(completed)
            save_boundary(
                native=payload if state["active"] is not None else None,
                pin=pin,
                candidate_weights=payload.get("candidate_weights"),
            )

        group_offset = progress_after(
            completed[:index],
            0,
        )
        group.run(
            artifact_before(index),
            identity,
            PhasePublication(
                save_progress,
                global_step_offset=group_offset,
                native_resume=native,
                following_phase=phases[index + len(group.phases)]
                if index + len(group.phases) < len(phases)
                else None,
            ),
            revision or {},
            environment,
            previous_commit=completed[index - 1] if index else None,
        )
        native_records, current = strategy.broadcast(
            (completed.records(), state["active"])
        )
        if not writer:
            for record in native_records[len(completed) :]:
                completed.append(PhaseCommit.load(record))
            state["active"] = current
        group.release()
        stop = completed[-1].result["stop_scope"]
        if stop != "end_plan" and len(completed) != index + len(group.phases):
            raise ValueError("native phase group returned before committing its phases")
        return PhaseOutcome(None, stop)

    def finish_group(transition, outcome):
        if transition.phase.index <= last_data_phase < len(completed):
            prepared.release_data()

    next_index = state["active"]["index"] if state["active"] else len(completed)
    start = next(
        (offset for offset, group in enumerate(groups) if group.index == next_index),
        len(groups),
    )
    stopped = bool(completed and completed[-1].result["stop_scope"] == "end_plan")
    if start == len(groups) and next_index != len(phases) and not stopped:
        raise ValueError("learning run checkpoint is between inconsistent phase groups")
    if resuming and state["active"] is None and (start == len(groups) or stopped):
        report = strategy.broadcast(
            completed_run_report(config, checkpoint, identity.run_id, completed)
            if writer
            else None
        )
        if report is not None:
            return _learning_result(config, checkpoint, report)
    completion_reason = run_phases(
        groups,
        run_group,
        finish_group,
        start=start,
        stopped=stopped and state["active"] is None,
        replay=lambda: (
            publish_phase_reports(completed, config.project_root) if writer else None
        ),
    )

    def publish_final():
        assert selected_model is not None
        final = ModelArtifact.from_state_dict(selected_model)
        graph_paths = policy_graph_paths(config)
        publish_selected_model(config, final, graphs=graph_paths)
        initialization = (
            completed[0]
            .result["provenance"]
            .get("actor_initialization", {"path": config.initialize_from})
        )
        prepared.close()
        published_selection = dict(selection)
        validation_only = set(manifest.validation_only)
        consumed = manifest.identity.keys() - validation_only
        for key, files in state["deferred_dependencies"].items():
            checked = set(state["deferred_validation_only"].get(key, ()))
            validation_only.update(checked)
            consumed.update(files.keys() - checked)
        published_selection["validation_only"] = sorted(validation_only - consumed)
        manifest_report = run_report(
            config.outputs,
            checkpoint,
            identity,
            completed,
            resume=resume,
            additional_exports=graph_paths.values(),
            completion_reason=completion_reason,
            input_selection=published_selection,
            source_provenance={
                **manifest.identity,
                **{
                    path: stamp
                    for inputs in state["deferred_dependencies"].values()
                    for path, stamp in inputs.items()
                },
            },
            initialization=initialization,
            backbone_parent_revision_id=state["backbone_revision"],
            backbone_publication=publish_selected_backbone(
                config,
                final.model_state_dict,
                state["backbone_revision"],
                identity.run_id,
                completed[-1].result,
            ),
            resource_accounting=prepared.accounting.snapshot(),
        )
        publish_run_report(manifest_report, config)
        return manifest_report

    manifest_report = on_writer(strategy, publish_final)
    return _learning_result(config, checkpoint, manifest_report)


def published_training_result(config):
    """Return a local view of the result written by a spawned worker group."""

    from sequifier.artifacts.reports import PhaseResult
    from sequifier.planning.training import load_report
    from sequifier.rl.checkpoint import load_policy
    from sequifier.rl.learner import restore_policy_versions
    from sequifier.rl.run_state import ActorRepresentation, PolicyRunResult

    report = load_report(config, checkpoint_path(config))
    checkpoint = report["checkpoint_path"]
    if config.run_mode == "coordinated":
        return _learning_result(config, checkpoint, report)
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
        config.outputs.report_path,
        checkpoint,
    )


def _learning_result(config, checkpoint, manifest_report):
    return LearningRunResult(
        config.outputs.model_path,
        str(checkpoint),
        config.outputs.report_path,
        tuple(
            {
                **{key: report[key] for key in ("name", "algorithm", "model_path")},
                "report": report,
            }
            for report in manifest_report["phases"]
        ),
    )
