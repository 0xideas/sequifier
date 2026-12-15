"""Extend a completed run from its selected, immutable phase boundary."""

from sequifier.artifacts.phase import PhaseArtifacts
from sequifier.artifacts.run_checkpoint import (
    load_checkpoint_for_plan,
    write_checkpoint,
)


def extends_plan(previous, current):
    """A longer request can append phases, never revise the completed prefix."""
    if (
        not previous
        or not current
        or previous.get("config_path") != current.get("config_path")
    ):
        return False
    saved = previous["effective"]
    requested = current["effective"]
    prefix = saved.get("plan", ())
    return bool(
        prefix
        and len(requested.get("plan", ())) > len(prefix)
        and requested["plan"][: len(prefix)] == prefix
        and all(saved["phases"][name] == requested["phases"][name] for name in prefix)
    )


def prefix_items(saved, current):
    """Only new phases can introduce new data sources."""
    return {name: value for name, value in current.items() if name in saved}


def prefix_settings(saved, current):
    """Compare the inputs of existing phases, leaving new bindings to preflight."""
    prefix = dict(current)
    if "dataset_training" in saved:
        prefix["dataset_training"] = prefix_items(
            saved["dataset_training"], current["dataset_training"]
        )
    if "deferred" in saved and "deferred" in current:
        prefix["deferred"]["datasets"] = prefix_items(
            saved["deferred"]["datasets"], current["deferred"]["datasets"]
        )
    if saved.get("policy_data") and current.get("policy_data"):
        policy = dict(current["policy_data"])
        for key in ("sources", "preferences", "partitions"):
            policy[key] = prefix_items(saved["policy_data"][key], policy[key])
        prefix["policy_data"] = policy
    return prefix


def _commits(envelope):
    recovery = envelope["recovery"]
    if envelope["recovery_type"] == "supervised":
        return recovery["run_state"]["phase_commits"]
    return recovery["completed"]


def extension_size(config, envelope):
    """Return the number of completed phases only when appending to a terminal save."""
    recovery = envelope["recovery"]
    kind = envelope["recovery_type"]
    if kind == "supervised":
        saved = recovery["training_config"]["training_plan"]
    elif kind == "policy":
        saved = recovery["plan"]["phases"]
    else:
        saved = recovery["phase_budgets"]
    phases = (
        config._rollout_plan.ordered_phases
        if config._rollout_plan
        else config.training_plan
    )
    if len(phases) <= len(saved):
        return 0
    completed = _commits(envelope)
    if (
        not completed
        or len(completed) != len(saved)
        or envelope["phase_boundary"]["active"] is not None
    ):
        raise ValueError(
            "Appending phases requires a completed plan's final checkpoint"
        )
    identity = recovery["command_identity"]
    if (
        identity
        and config._command_identity
        and not extends_plan(identity, config._command_identity)
    ):
        raise ValueError("Cannot change completed phases when extending a run")
    # Appending epochs would change the entire learning-rate curve, including
    # steps already taken. Check before pinning or publishing any handoffs.
    first = phases[len(completed)]
    if first.algorithm == "supervised" and first.optimizer_state == "continue":
        role = first.optimization.get("model")
        if (
            role is not None
            and role.scheduler.name == "OneCycleLR"
            and role.scheduler_step_on == "epoch"
        ):
            raise ValueError(
                f"{first.name}: cannot extend a completed epoch-based OneCycleLR "
                "schedule. Use optimizer_state: reset for the appended phase."
            )
    return len(completed)


def _pin_terminal(config, envelope, path):
    from sequifier.planning.artifacts import ProjectFiles

    _commits(envelope)[-1]["result"]["model_path"] = str(path)
    envelope["phase_boundary"]["selected"]["path"] = str(path)
    handoff = envelope["model"]["metadata"]["provenance"].get("handoff")
    if handoff:
        handoff["path"] = ProjectFiles(config.project_root).name(path)
    if child := envelope["recovery"].get("final_checkpoint"):
        _pin_terminal(config, child, path)


def load_for_execution(path, config, strategy):
    """A former terminal selection needs its own path before latest advances."""
    from sequifier.training.distributed_strategy import on_writer

    envelope = load_checkpoint_for_plan(path, config.project_root)
    if extension_size(config, envelope):
        commits = _commits(envelope)
        if config._rollout_plan is not None:
            from sequifier.training.rollout_sources import pin_appended_sources

            pin_appended_sources(config._rollout_plan, commits, strategy)
        last = commits[-1]["result"]
        artifacts = PhaseArtifacts.for_phase(
            config, last["name"], envelope["phase_boundary"]["run_id"]
        )
        handoff = artifacts.handoff(last["provenance"]["session_id"])
        if last["model_path"] != str(handoff):
            _pin_terminal(config, envelope, handoff)

            def pin():
                if not handoff.exists():
                    write_checkpoint(envelope, handoff, config)

            on_writer(strategy, pin)
    return envelope


def coordinated_prefix(config, envelope):
    """Lift a completed native plan into the coordinator when the suffix needs it."""
    from sequifier.artifacts.run_checkpoint import phase_contract, read_training_plan
    from sequifier.planning.artifacts import setting_difference

    saved = envelope["recovery"]
    if envelope["recovery_type"] == "supervised":
        training = read_training_plan(saved["training_config"])
        phases = [phase_contract(phase) for phase in training.training_plan]
        revision = saved["run_state"]["backbone_parent_revision_id"]
        seed = training.seed
        dependencies = saved["dependencies"]
    else:
        phases = saved["plan"]["phases"]
        revision = saved["initialization"].get("backbone_parent_revision_id")
        seed = saved["plan"]["seed"]
        dependencies = saved["data_identity"]
    requested = [phase_contract(p) for p in config.training_plan[: len(phases)]]
    for phase in [*phases, *requested]:
        phase.pop("trainability_summary", None)
    if diff := setting_difference(phases, requested, "completed phases"):
        raise ValueError(f"Cannot change completed phases on append: {diff}")
    if config.seed != seed:
        raise ValueError("Cannot change run seed on append")
    state = {
        "completed": _commits(envelope),
        "dependencies": dependencies,
        "deferred_dependencies": {},
        "run_id": envelope["phase_boundary"]["run_id"],
        "input_selection": saved["input_selection"],
        "active": None,
        "native_checkpoint": None,
        "backbone_revision": revision,
        "final_checkpoint": envelope,
    }
    if "integration_state" in saved:
        state["supervised_integrations"] = saved["integration_state"]["values"]
    return state
