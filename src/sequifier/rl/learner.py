"""Native policy phases over prepared data and validated recovery state."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path
from socket import gethostname
from typing import TYPE_CHECKING

import torch

from sequifier.artifacts.backbone_repository import load_revision, select_revision
from sequifier.artifacts.dependencies import add_backbone_revision, add_initialization
from sequifier.artifacts.extension import extension_size, pin_extension
from sequifier.artifacts.model_selection import model_selections
from sequifier.artifacts.phase import CommittedPhases, PhaseArtifacts, PhasePublication
from sequifier.artifacts.reports import (
    HandoffCandidate,
    PhaseResult,
    completed_run_report,
    publish_run_report,
    publish_training_outputs,
    run_report,
)
from sequifier.helpers import configure_determinism, configure_logger
from sequifier.io.output_paths import run_manifest_path, validate_training_destinations
from sequifier.planning.settings import portable_settings
from sequifier.rl.checkpoint import policy_model_artifact, validate_policy_weights
from sequifier.rl.compilation import compiled_policies
from sequifier.rl.preparation import (
    PolicyGroupPreparation,
    build_actor,
    preflight_optimization,
)
from sequifier.rl.prepared_inputs import PreparedTrainingInputs
from sequifier.rl.references import PolicyReferences
from sequifier.rl.registry import BUILTIN_ALGORITHMS
from sequifier.rl.run_checkpoint import RunCheckpoint, select_policy_checkpoint
from sequifier.rl.run_config import ResolvedPolicyRun
from sequifier.rl.run_state import (
    ActorRepresentation,
    PhaseContext,
    PolicyPhaseIdentity,
    PolicyRunResult,
)
from sequifier.rl.selection import load_candidate, policy_evaluation_identity
from sequifier.runtime.plan import (
    PhaseOutcome,
    RunIdentity,
    run_phases,
    validate_continuation,
)
from sequifier.runtime.precision import PrecisionPolicy
from sequifier.runtime.random_state import capture_rng_state, restore_rng_state
from sequifier.training.metrics import progress_after

if TYPE_CHECKING:
    from sequifier.config.train_config import ResolvedSequifierConfig, SequifierConfig
    from sequifier.training.coordinator import LearningRunResult


def _plan_contract(config):
    from sequifier.artifacts.run_checkpoint import (
        phase_contract,
        training_resume_settings,
    )

    return {
        "resume_settings": training_resume_settings(config.parent),
        "seed": config.parent.seed,
        "phase_offset": config.phase_offset,
        "phases": [phase_contract(phase) for phase in config.phases],
        "initialize_from": config.initialize_from,
    }


def restore_policy_versions(actor, phases, results):
    for phase, result in zip(phases, results):
        clocks = result["clocks"]
        if phase.algorithm == "ppo":
            width = phase.collection.env_steps_per_iteration
            actor.ppo_policy_version = (clocks["env_steps"] + width - 1) // width
        elif phase.algorithm == "grpo":
            width = phase.collection.groups_per_iteration
            actor.grpo_policy_version = (clocks["groups"] + width - 1) // width


def _initialize_history_actor(config):
    from sequifier.artifacts.model_artifact import load_execution_model
    from sequifier.model.history_transfer import (
        copy_history_weights,
        history_parameter_ids,
        validate_history_transfer,
    )
    from sequifier.rl.models import validate_independent_networks

    if not config.initialize_from:
        raise ValueError("history_only requires initialize_from")
    actor = build_actor(config)
    name = actor.interface_name
    decoder = actor.network.resolve_interface(name).require_decoder()
    history_ids = history_parameter_ids(actor.network, name)
    if any(id(parameter) in history_ids for parameter in decoder.parameters()):
        raise ValueError(f"{name}: history_only requires an untied action decoder")
    random = capture_rng_state(actor.device)
    try:
        source, execution, _ = load_execution_model(
            config.initialize_from, device=str(actor.device), interface_name=name
        )
    finally:
        restore_rng_state(actor.device, random)
    phase_handoff = config.parent.run_mode == "coordinated"
    validate_history_transfer(
        execution, actor.execution_config, name, phase_handoff=phase_handoff
    )
    validate_independent_networks(source, actor.network)
    components = copy_history_weights(
        source, actor.network, name, phase_handoff=phase_handoff
    )
    validate_policy_weights(actor)
    actor.transfer_report = {
        "mode": "history_only",
        "interface": name,
        "source_path": config.initialize_from,
        "source_preprocessing": "preserved",
        "transferred_components": components,
        "fresh_components": [f"interfaces.{name}.decoder"],
    }
    return actor


def _initialize_actor(config):
    if config.actor_initialization == "history_only":
        return _initialize_history_actor(config)
    if config.initialize_from:
        from sequifier.artifacts.model_artifact import read_execution_artifact
        from sequifier.artifacts.model_config import validate_execution_attachment
        from sequifier.rl.attachment import attachment_report

        artifact = read_execution_artifact(config.initialize_from)
        validate_execution_attachment(
            artifact.model_config.values,
            config.parent.execution,
            phase_handoff=config.parent.run_mode == "coordinated",
        )
        actor = build_actor(config, artifact=artifact)
        actor.transfer_report = attachment_report(actor, artifact.model_state_dict)
        return actor
    return build_actor(config)


def run_policy_training(
    config: ResolvedSequifierConfig | SequifierConfig,
) -> PolicyRunResult | LearningRunResult | None:
    """Resolve and launch a policy-only training plan."""
    from sequifier.config.train_config import ResolvedSequifierConfig, SequifierConfig
    from sequifier.config.training_resolution import resolve_training_run
    from sequifier.training.coordinator import run_policy_plan

    if isinstance(config, SequifierConfig):
        config = resolve_training_run(config)
    if not isinstance(config, ResolvedSequifierConfig) or any(
        phase.algorithm == "supervised"
        for phase in (
            config._rollout_plan.ordered_phases
            if config._rollout_plan
            else config.training_plan
        )
    ):
        raise TypeError("policy training requires a resolved policy-only training plan")
    return run_policy_plan(config)


def execute_policy(
    config: ResolvedPolicyRun,
    prepared: PreparedTrainingInputs,
    *,
    identity=None,
    publication: PhasePublication = PhasePublication(),
    preparation=None,
    backbone_revision=None,
    environment=None,
    previous_commit=None,
):
    from sequifier.training.distributed_strategy import (
        LocalStrategy,
        on_writer,
        strategy_for,
    )

    device = environment.device if environment else torch.device(config.parent.device)
    settings = config.parent.run.execution
    evaluation_execution = {
        "device": device.type,
        "precision": settings.precision.model_dump(mode="json"),
        "distribution": settings.distribution_settings.model_dump(mode="json"),
    }
    precision = PrecisionPolicy.from_settings(settings, device)
    strategy = (
        strategy_for(
            environment,
            settings.distribution_settings,
            find_unused=True,
            mixed_precision_dtype=precision.autocast_dtype,
            preserve_io_dtype=True,
        )
        if environment
        else LocalStrategy(device=device)
    )
    writer = strategy.rank == 0
    configure_determinism(
        config.parent.seed, config.parent.run.reproducibility.enforce_determinism
    )
    for index, phase in enumerate(config.phases):
        validate_continuation(
            config.phases[index - 1] if index else None, phase, resolved=True
        )
    phase_identities = tuple(
        PolicyPhaseIdentity.resolve(index, config.parent.seed)
        for index, _ in enumerate(config.phases, config.phase_offset)
    )
    plan = _plan_contract(config)
    checkpoint = Path(config.checkpoint_path)
    envelope = publication.native_resume
    extending = False
    if envelope is None:
        envelope = select_policy_checkpoint(checkpoint, config)
        if envelope is not None:
            extending = bool(extension_size(config.parent, envelope))
    recovery = None
    if envelope is not None:
        recovery = RunCheckpoint.load(
            checkpoint,
            config,
            plan,
            run_id=identity.run_id if identity is not None else None,
            previous_commit=previous_commit,
            envelope=envelope,
        )
    resuming = recovery is not None
    terminal = recovery is not None and (
        recovery.phase_index == len(config.phases) or recovery.stopped
    )
    if publication.standalone and not config.initialize_from:
        if recovery is None:
            backbone_revision = on_writer(
                strategy,
                lambda: select_revision(
                    config.parent.execution.backbone,
                    config.parent.backbone_repository_path,
                ),
            )
        elif pinned := recovery.initialization.get("backbone_parent_revision_id"):
            backbone_revision = select_revision(
                config.parent.execution.backbone,
                config.parent.backbone_repository_path,
                revision_id=pinned,
            )
    parent_revision_id = backbone_revision["revision_id"] if backbone_revision else None
    if preparation is None:
        preparation = PolicyGroupPreparation.build(
            config,
            prepared,
            backbone_revision_id=parent_revision_id,
            saved=recovery.data_identity if recovery is not None else None,
            known_adapters=recovery.adapter_contract if recovery and terminal else None,
            committed_reference_count=(
                recovery.phase_index + int(recovery.phase_state is not None)
                if recovery is not None
                else 0
            ),
        )
    else:
        # The selected handoff only exists once the preceding group has committed.
        add_initialization(preparation.dependencies, config)
        add_backbone_revision(
            preparation.dependencies, config.parent, parent_revision_id
        )
        validate_training_destinations(
            config,
            config.checkpoint_path,
            preparation.dependencies.protected_paths,
            group=True,
        )
    dependencies = preparation.dependencies
    data_identity = dependencies.identity
    adapter_contract = preparation.adapters
    data = preparation.data
    identity = strategy.broadcast(
        identity or RunIdentity.start(recovery.run_id if recovery else None)
    )
    data_contract = [item.contract if item is not None else None for item in data]
    if recovery is not None:
        recovery.restore_inputs(dependencies, adapter_contract, data_contract)
        representation = recovery.representation
        actor = build_actor(config, initialize=False)
        recovery.validate_actor(actor)
        if extending:
            pin_extension(config.parent, envelope, strategy)
        actor.transfer_report = recovery.initialization["transfer"]
        restore_policy_versions(
            actor, config.phases, [commit.result for commit in recovery.completed]
        )
    else:
        actor = _initialize_actor(config)
        if backbone_revision and not config.initialize_from:
            load_revision(actor.backbone, backbone_revision)
            validate_policy_weights(actor)
        representation = ActorRepresentation.from_actor(actor)
    normalization = config.parent.normalization_by_interface.get(
        config.policy.interface_name
    )
    if normalization is not None:
        actor.interface.validate_normalization(
            normalization,
            required_columns=actor.config.observation_columns
            + actor.config.static_columns,
        )
    prepared.measure()
    publication_checkpoint = checkpoint
    if recovery is not None and publication.standalone and terminal:
        publication_checkpoint = Path(config.resume.checkpoint_path or checkpoint)
        report = on_writer(
            strategy,
            partial(
                completed_run_report,
                config.parent,
                publication_checkpoint,
                recovery.run_id,
                recovery.completed,
            ),
        )
        if report is not None:
            return PolicyRunResult(
                actor.eval(),
                tuple(PhaseResult.model_validate(phase) for phase in report["phases"]),
                representation,
                config.outputs.model_path,
                str(run_manifest_path(config)),
                report["checkpoint_path"],
            )
    logger = configure_logger(
        config.project_root,
        config.model_name,
        strategy.rank,
        study_name=config.study_name,
        rank_specific=strategy.world_size > 1,
    )
    logger.info(f"Starting training for {config.model_name}, run {identity.run_id}")
    if recovery is None:
        incoming_actor = LocalStrategy(device=device).capture_model_state(actor.network)
        recovery = RunCheckpoint(
            plan,
            representation,
            data_identity,
            data_contract,
            adapter_contract,
            {
                "path": config.initialize_from,
                "transfer": actor.transfer_report,
                "backbone_parent_revision_id": parent_revision_id,
            },
            incoming_actor,
            random_by_rank=[],
            completed=CommittedPhases(config.phases, config.phase_offset),
            run_id=identity.run_id,
            command_identity=config.parent._command_identity,
            input_selection=dependencies.selection(),
        )
    from sequifier.rl.metrics import PolicyMetrics

    metrics = PolicyMetrics(config, identity) if writer else None
    references = PolicyReferences(config, recovery, resuming=resuming)
    if resuming:
        if len(recovery.random_by_rank) != strategy.world_size:
            raise ValueError("Policy recovery requires its original world size")
        random = recovery.random_by_rank[strategy.rank]
    else:
        random = capture_rng_state(strategy.device)
    optimizations = preflight_optimization(config, actor, data)
    restore_rng_state(strategy.device, random)

    final_models = None
    final_state = None

    def save_checkpoint(
        state=None,
        *,
        commit=None,
        retained=None,
        execution=None,
        terminal=False,
    ):
        portable_only = (
            terminal and not config.parent.run.recovery.save_final_checkpoint
        )
        random = (
            None
            if portable_only
            else strategy.gather_for_writer(capture_rng_state(strategy.device))
        )

        def publish():
            nonlocal final_models
            assert metrics is not None
            model = None
            if commit is not None:
                model = policy_model_artifact(
                    actor,
                    weights=recovery.incoming_actor,
                    metadata=portable_settings(
                        {
                            "run_id": identity.run_id,
                            "handoff": commit.model_identity,
                            "initialize_from": recovery.initialization["path"],
                            "transfer": recovery.initialization["transfer"],
                        },
                        dependencies.project,
                    ),
                )
                assert execution is not None
                if execution.collection is not None:
                    execution.collection.publish()
                if portable_only:
                    final_models = model_selections(
                        model.state_dict(),
                        commit.model_identity,
                        execution.last,
                        execution.best,
                    )
                    if publication.publish_models is not None:
                        publication.publish_models(commit, final_models)
                    return
            payload = recovery.payload(state, random, model=model)
            if terminal:
                payload["recovery"]["final_state"] = final_state
            elif (
                commit
                and commit.policy_selection
                and commit.policy_selection["separate_weights"]
            ):
                assert execution is not None
                payload["candidate_weights"] = execution.best.require_weights()
            publication.checkpoint(
                payload,
                checkpoint,
                config,
                commit=commit,
                retained=retained,
            )

        on_writer(strategy, publish)

    if not resuming and config.phases[0].latest_checkpoints.enabled:
        # Persist the complete fitted representation before the first update.
        save_checkpoint()

    def run_phase(transition):
        position, phase = transition.index, transition.phase
        phase_identity = phase_identities[position]
        phase_index = phase_identity.index
        logger.info(f"Starting phase {phase.name} ({phase.algorithm})")
        current_state = recovery.phase_state
        step_offset = progress_after(
            recovery.completed,
            publication.global_step_offset,
        )
        if current_state:
            step_offset = current_state["global_step_offset"]

        dependencies.revalidate()
        incoming_binding = recovery.incoming_binding(previous_commit)
        initialization = {}
        if phase.uses_actor_history:
            from sequifier.model.history_transfer import history_components

            initialization["history_initialization"] = {
                "source": "phase_start_actor",
                "source_binding": incoming_binding,
                "transferred_components": list(
                    history_components(actor.network, actor.interface_name)
                ),
                "fresh_components": optimizations[position].fresh_history_components,
            }
        if phase_index == 0 and config.actor_initialization == "history_only":
            initialization["actor_initialization"] = recovery.initialization
        actor.eval()
        reference, reference_identity, evaluation_reference = references.resolve(
            actor, phase_index, incoming_binding
        )
        evaluation = policy_evaluation_identity(
            phase,
            {
                "interface": representation.interface,
                "execution": representation.execution.contract(),
            },
            evaluation_execution,
            validation=(
                data_contract[position][1]
                if data_contract[position] is not None
                else None
            ),
            adapter=adapter_contract.get(f"{phase_index}.evaluation"),
            reference=evaluation_reference,
        )
        incoming_best = HandoffCandidate()
        if (
            current_state is None
            and evaluation is not None
            and phase.model_selection.scope == "compatible_phases"
        ):
            previous = recovery.completed[-1] if recovery.completed else previous_commit
            incoming_best = load_candidate(
                previous, evaluation, config.project_root, identity.run_id
            )

        def commit(state, *, terminal=False):
            nonlocal final_state
            representation.validate_actor(actor, f"phases.{phase.name}.actor")
            iteration = state["transaction"]
            retained = artifacts.snapshot(
                "iteration", iteration, phase.checkpoints.keep.iterations
            )
            if phase.checkpoints.keep.epochs and state["batch_order"]["position"] == 0:
                retained = artifacts.snapshot(
                    "epoch",
                    state["batch_order"]["epoch"],
                    phase.checkpoints.keep.epochs,
                )
            state = {**state, "global_step_offset": step_offset}
            if terminal:
                final_state = state
                if retained is None:
                    return
            save_checkpoint(state, retained=retained)

        artifacts = PhaseArtifacts.for_phase(config, phase.name, identity.run_id)
        context = PhaseContext(
            config,
            identity.run_id,
            phase_identity,
            phase,
            actor,
            data[position] if data else None,
            reference,
            reference_identity,
            current_state,
            commit,
            optimizations[position],
            adapter_contract,
            metrics=metrics,
            strategy=strategy,
            precision=precision,
            global_step_offset=step_offset,
            continuation=recovery.continuation
            if transition.continues_optimizer
            else None,
            preserve_optimizer=transition.preserves_optimizer,
            incoming_best=incoming_best,
            final_phase=(
                position == len(config.phases) - 1
                and publication.following_phase is None
            ),
        )
        with context.resources, compiled_policies(
            config.parent.run.execution.policy_compile_mode, actor, reference
        ):
            execution = BUILTIN_ALGORITHMS[phase.algorithm].runtime(context)
        representation.validate_actor(
            execution.actor, f"phases.{phase.name}.selected_actor"
        )
        result = execution.result
        distribution = {}
        if strategy.world_size > 1:
            distribution = {
                "distributed_execution": {
                    "strategy": config.parent.run.execution.distribution_settings.strategy,
                    "world_size": strategy.world_size,
                    "ranks": strategy.gather_for_writer(
                        {
                            "host": gethostname(),
                            "rank": strategy.rank,
                            "local_rank": strategy.local_rank,
                            "device": str(strategy.device),
                            "working_storage": prepared.accounting.snapshot(),
                            "process_peak_cuda_bytes": torch.cuda.max_memory_allocated(
                                strategy.device
                            )
                            if strategy.device.type == "cuda"
                            else None,
                        }
                    ),
                }
            }
        result = result.model_copy(
            update={
                "provenance": {
                    **result.provenance,
                    **distribution,
                    "incoming_binding": incoming_binding,
                    "session_id": identity.session_id,
                    **initialization,
                    "resource_accounting": prepared.accounting.snapshot(),
                }
            }
        )
        execution = replace(execution, result=result)
        return PhaseOutcome((execution, evaluation, artifacts), result.stop_scope)

    def commit_phase(transition, outcome):
        nonlocal actor, final_state
        execution, evaluation, artifacts = outcome.result
        actor = execution.actor
        following = publication.successor(config.phases, transition.index, outcome)
        destination = publication.destination(
            config.parent, artifacts, identity.session_id, following, checkpoint
        )
        if following is None and config.parent.run.recovery.save_final_checkpoint:
            # Resuming a retained final transaction may have no updates left.
            if final_state is None:
                final_state = recovery.phase_state
            if (
                final_state is not None
                and transition.phase.reference_config is not None
                and transition.phase.reference_config.source == "phase_start"
            ):
                final_state["reference"] = recovery.incoming_actor
        commit = on_writer(
            strategy,
            lambda: recovery.finish_phase(
                execution, evaluation, destination, following
            ),
        )
        save_checkpoint(commit=commit, execution=execution, terminal=following is None)
        if strategy.world_size > 1:
            continuation = strategy.broadcast(
                (recovery.incoming_actor, recovery.continuation, recovery.stopped)
                if writer
                else None
            )
            if not writer:
                recovery.completed.append(commit)
                recovery.incoming_actor, recovery.continuation, recovery.stopped = (
                    continuation
                )
                recovery.phase_state = None
                actor.network.load_state_dict(recovery.incoming_actor)
        if publication.standalone and transition.index == last_data_phase:
            release_phase_data()

    last_data_phase = max(
        (index for index, part in enumerate(data) if part is not None), default=-1
    )

    def release_phase_data():
        data.clear()
        prepared.release_data()

    if publication.standalone and last_data_phase < recovery.phase_index:
        release_phase_data()
    completion_reason = run_phases(
        config.phases,
        run_phase,
        commit_phase,
        start=recovery.phase_index,
        stopped=recovery.stopped,
        optimizer_continues=lambda phase: phase.optimizer_state == "continue",
    )

    def publish_final():
        data.clear()
        prepared.close()
        report = run_report(
            config.outputs,
            publication_checkpoint,
            identity,
            recovery.completed,
            resume=config.resume,
            completion_reason=completion_reason,
            input_selection=dependencies.selection(),
            source_provenance=data_identity,
            reference_provenance=recovery.reference_contract,
            initialization=recovery.initialization,
            backbone_parent_revision_id=parent_revision_id,
            **publish_training_outputs(
                config.parent,
                publication_checkpoint,
                parent_revision_id,
                identity.run_id,
                recovery.completed,
                selections=final_models,
            ),
            resource_accounting=prepared.accounting.snapshot(),
        )
        results = tuple(PhaseResult.model_validate(phase) for phase in report["phases"])
        publish_run_report(report, config)
        return results

    results = on_writer(strategy, publish_final) if publication.standalone else ()
    logger.info(f"Training complete ({completion_reason})")
    return PolicyRunResult(
        actor,
        results,
        representation,
        config.outputs.model_path,
        str(run_manifest_path(config)),
        str(publication_checkpoint)
        if terminal or config.parent.run.recovery.save_final_checkpoint
        else None,
    )
