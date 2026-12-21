"""Extend a completed run from its selected, immutable phase boundary."""

from dataclasses import replace

from sequifier.artifacts.phase import PhaseArtifacts
from sequifier.artifacts.run_checkpoint import write_checkpoint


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


def prefix_config(config, count, saved_datasets, *, inherited=False):
    """Reconstruct the loader bindings the current request assigns to its prefix."""
    from sequifier.config.train_config import (
        ordered_parts,
        supervised_interface_input,
        supervised_part_usage,
    )
    from sequifier.planning.artifacts import ProjectFiles

    phases = config.training_plan[:count]
    roles, _ = supervised_part_usage(phases)
    if inherited:
        # A native group sees only its own phases, but its datasets also carry
        # roles from earlier groups already checked by the coordinator.
        for name, dataset in saved_datasets.items():
            for key, part in dataset.parts.items():
                roles.setdefault((name, key), set()).update(part.split_paths)

    project = ProjectFiles(config.project_root)
    datasets = {}
    storage = {}
    for name, dataset in prefix_items(saved_datasets, config.dataset_training).items():
        # Native recovery carries resolved datasets, coordinated recovery their
        # serialized settings. Only the suffix may introduce new view members.
        saved = saved_datasets[name]
        if isinstance(saved, dict):
            saved_parts, saved_views = saved["parts"], saved["views"]
        else:
            saved_parts, saved_views = saved.parts, saved.views
        # The suffix may have promoted a previously unused part. Start from
        # view order before applying the prefix's training/validation priority.
        declared = dataset._declared_parts or dataset.parts
        parts = {}
        for key in ordered_parts(name, declared, roles):
            required = roles.get((name, key), set())
            if key not in saved_parts and not required:
                continue
            part = dataset.parts[key]
            if required - part.split_paths.keys():
                raise ValueError(f"Missing completed phase split for {name}.{key}")
            paths = {role: part.split_paths[role] for role in sorted(required)}
            parts[key] = part.model_copy(update={"split_paths": paths})
        # A refit can promote an earlier, wider validation view to training.
        # Resolve the original default from the prefix's own first active part.
        _, default = supervised_interface_input(parts)
        storage.setdefault(dataset.model_interface, default.portable(project))
        datasets[name] = dataset.model_copy(
            update={
                "parts": parts,
                "views": prefix_items(saved_views, dataset.views),
                "storage": default,
            }
        )
    execution = replace(
        config.execution, interface_storage=config.execution.interface_storage | storage
    )
    return config.model_copy(
        update={
            "training_plan": phases,
            "dataset_training": datasets,
            "execution": execution,
        }
    )


def prefix_settings(saved, current):
    """Compare the inputs of existing phases, leaving new bindings to preflight."""
    prefix = dict(current)
    if "dataset_training" in saved:
        prefix["dataset_training"] = prefix_items(
            saved["dataset_training"], current["dataset_training"]
        )
    if "deferred" in saved and "deferred" in current:
        prefix["deferred"] = {
            **current["deferred"],
            "datasets": prefix_items(
                saved["deferred"]["datasets"], current["deferred"]["datasets"]
            ),
        }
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


def pin_extension(config, envelope, strategy):
    """Pin a validated terminal selection before the extended run advances latest."""
    from sequifier.training.distributed_strategy import on_writer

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


def coordinated_prefix(config, envelope):
    """Lift a completed native plan into the coordinator when the suffix needs it."""
    from sequifier.artifacts.run_checkpoint import phase_contract, read_training_plan
    from sequifier.planning.artifacts import setting_difference

    saved = envelope["recovery"]
    if envelope["recovery_type"] == "supervised":
        from sequifier.training.checkpoint_service import supervised_dataset_settings

        training = read_training_plan(saved["training_config"])
        phases = [phase_contract(phase) for phase in training.training_plan]
        prefix = prefix_config(config, len(phases), training.dataset_training)
        if diff := setting_difference(
            supervised_dataset_settings(training),
            supervised_dataset_settings(prefix),
            "datasets",
        ):
            raise ValueError(f"Cannot change completed datasets on append: {diff}")
        revision = saved["run_state"]["backbone_parent_revision_id"]
        seed = training.seed
        dependencies = saved["dependencies"]
    else:
        phases = [dict(phase) for phase in saved["plan"]["phases"]]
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
