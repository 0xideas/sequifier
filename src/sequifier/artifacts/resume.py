"""Settings that determine the next training update during exact recovery."""

from sequifier.diagnostics import InputError


def normalize_loader_settings(execution, *, folder_inputs):
    offline = execution.get("offline")
    if offline is not None:
        offline.pop("episode_cache_size", None)
        if not offline:
            execution["offline"] = None
    supervised = execution.get("supervised")
    if supervised:
        loading = supervised["data_loading"]
        loading.pop("max_ram_gb", None)
        if not folder_inputs:
            loading.pop("load_full_data_to_ram", None)
        # Both zero subprocesses and one subprocess yield worker partition zero.
        loading["num_workers"] = max(1, loading["num_workers"])


def has_folder_inputs(config):
    return any(
        part.storage_form == "folder"
        for dataset in config.dataset_training.values()
        for part in dataset.parts.values()
    )


def normalize_phases(phases, *, callbacks=False):
    """Remove operational fields from fresh phase dictionaries, never live config."""
    carry_best = False
    for phase in reversed(phases):
        selection = phase["model_selection"]
        best = selection["handoff"] == "best" or carry_best
        carry_best = best and selection["scope"] == "compatible_phases"
        schedulers = {
            role["scheduler"]["name"] for role in phase["optimization"].values()
        }
        supervised = phase["algorithm"] == "supervised"
        evaluation = phase.get("evaluation")
        observes_only = not (
            callbacks
            or best
            or phase.get("stopping")
            or "ReduceLROnPlateau" in schedulers
        )
        if not callbacks:
            phase.pop("checkpoints", None)
        if evaluation and observes_only:
            evaluation.pop("cadence", None)
        if evaluation and (observes_only or (supervised and not callbacks)):
            evaluation.pop("interval_batches", None)
            evaluation.pop("before_phase", None)
        # Compare active-phase limits separately against committed progress. Other
        # budget fields (e.g. the GRPO environment-step cap) remain contractual.
        if "OneCycleLR" not in schedulers:
            for clock in ("epochs", "iterations", "env_steps", "groups"):
                phase["budget"].pop(clock, None)


def normalize_run(values, *, folder_inputs):
    run = values["run"]
    run.pop("logging", None)
    run.pop("export", None)
    if "recovery" in run:
        run["recovery"].pop("save_final_checkpoint", None)
    normalize_loader_settings(run["execution"], folder_inputs=folder_inputs)
    if values.get("policy_data") is not None:
        values["policy_data"].pop("episode_cache_size", None)
    if "execution" in values:
        values["execution"].pop("embedding_layer_names", None)


def validate_budget_changes(saved, current, active, progress=0):
    """Only an unfinished active phase can move its end to a future boundary."""
    if len(saved) != len(current):
        raise InputError(
            f"Phase count changed on resume: checkpoint has {len(saved)}, requested {len(current)}"
        )
    for index, (previous, requested) in enumerate(zip(saved, current)):
        if previous == requested:
            continue
        if index != active:
            raise ValueError(f"Only the active phase budget may change (phase {index})")
        for clock in ("epochs", "iterations", "env_steps", "groups"):
            if clock in previous and clock in requested:
                if min(previous[clock], requested[clock]) <= progress:
                    raise ValueError(
                        f"Active phase {index} budget must end after its saved "
                        f"progress ({progress} {clock})"
                    )
                break
