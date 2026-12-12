"""Comparable policy evaluations and durable best candidates."""

from sequifier.artifacts.phase import PhaseCommit
from sequifier.artifacts.reports import HandoffCandidate
from sequifier.config.policy_plan import (
    DPOPhaseConfig,
    GRPOPhaseConfig,
    PolicyImitationPhaseConfig,
    PolicyPhase,
    PPOPhaseConfig,
)


def policy_evaluation_identity(
    phase: PolicyPhase,
    representation: dict,
    execution: dict,
    *,
    validation,
    adapter,
    reference: dict | None,
) -> dict | None:
    if phase.evaluation is None:
        return None
    evaluation = phase.evaluation.model_dump(
        mode="json", exclude={"cadence", "before_phase", "on_snapshot", "sources"}
    )
    contract = {
        "representation": representation,
        "execution": execution,
        "evaluation": evaluation,
    }
    if isinstance(phase, (PPOPhaseConfig, GRPOPhaseConfig)):
        # PPO and GRPO use the same rollout evaluator. Only GRPO's score monitor
        # rescales its reported return.
        contract["adapter"] = adapter
        if (
            isinstance(phase, GRPOPhaseConfig)
            and phase.evaluation.monitor.metric == "score_mean"
        ):
            contract["score_scale"] = phase.reward_scale
    else:
        contract.update(
            algorithm=phase.algorithm,
            validation=validation,
            sources=[ref.source for ref in phase.evaluation.sources],
        )
        if isinstance(phase, PolicyImitationPhaseConfig):
            contract["loss"] = phase.loss.model_dump(mode="json")
        if isinstance(phase, DPOPhaseConfig):
            contract.update(
                reference=reference,
                beta=phase.beta,
                chunk_size=phase.scoring_chunk_size,
            )
    return contract


def load_candidate(
    commit: PhaseCommit | None, evaluation_identity: dict, project_root, run_id
) -> HandoffCandidate:
    if commit is None or not commit.policy_selection:
        return HandoffCandidate()
    selection = commit.policy_selection
    if selection["evaluation"] != evaluation_identity:
        return HandoffCandidate()
    from sequifier.artifacts.run_checkpoint import load_checkpoint_for_plan

    payload = load_checkpoint_for_plan(commit.model_path, project_root)
    boundary = payload["phase_boundary"]
    if boundary["run_id"] != run_id or boundary["selected"] != commit.model_identity:
        raise ValueError(f"Policy handoff changed: {commit.model_path}")
    weights = (
        payload["candidate_weights"]
        if selection["separate_weights"]
        else payload["model"]["model_state_dict"]
    )
    return HandoffCandidate(
        metric=selection["metric"],
        transaction=selection["transaction"],
        weights=weights,
        phase_index=selection["phase_index"],
    )


def candidate_record(candidate, evaluation, result, following):
    if (
        candidate.metric is None
        or following is None
        or following.algorithm == "supervised"
        or following.model_selection.scope != "compatible_phases"
        or following.model_interface not in (None, result.provenance["model_interface"])
    ):
        return None
    # Resolved data, environment and reference identities are checked at consumption.
    expected = policy_evaluation_identity(
        following,
        evaluation["representation"],
        evaluation["execution"],
        validation=evaluation.get("validation"),
        adapter=evaluation.get("adapter"),
        reference=evaluation.get("reference"),
    )
    if expected != evaluation:
        return None
    selected = (result.selected_phase_index, result.selected_transaction)
    return {
        "evaluation": evaluation,
        "metric": candidate.metric,
        "transaction": candidate.transaction,
        "phase_index": candidate.phase_index,
        "separate_weights": (candidate.phase_index, candidate.transaction) != selected,
    }
