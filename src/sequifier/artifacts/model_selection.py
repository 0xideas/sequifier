"""Resolve the selected, last and best weights at a completed phase boundary."""

from dataclasses import replace

from sequifier.artifacts.model_artifact import ModelArtifact
from sequifier.artifacts.reports import HandoffCandidate


def checkpoint_exports(checkpoint):
    """Return phase/transaction identities and a lazy portable-model reader."""
    selected = checkpoint["phase_boundary"]["selected"]
    if selected is None or checkpoint["phase_boundary"]["active"] is not None:
        raise ValueError("Model export requires a completed phase checkpoint")
    recovery = checkpoint["recovery"]
    if checkpoint["recovery_type"] == "learning":
        return checkpoint_exports(recovery["final_checkpoint"])
    if checkpoint["recovery_type"] == "supervised":
        state = recovery["run_state"]
        last = (state["phase_offset"] + state["phase_index"], state["optimizer_step"])
        weights = recovery["last_weights"]
        best = state["selection"]
    else:
        state = recovery["final_state"]
        last = (recovery["completed"][-1]["result"]["index"], state["transaction"])
        weights = state["networks"]["actor"]
        best = state["selection"]["best"]
    return model_selections(
        checkpoint["model"],
        selected,
        HandoffCandidate(phase_index=last[0], transaction=last[1], weights=weights),
        HandoffCandidate(**best),
    )


def model_selections(model, selected, last, best):
    """Expose each distinct selection from a live capture or a saved checkpoint."""
    candidates = {"last": last}
    if best.metric is not None:
        candidates["best"] = best
    identities = {
        "selected": (selected["phase"], selected["transaction"]),
        **{
            name: (value.phase_index, value.transaction)
            for name, value in candidates.items()
        },
    }

    def artifact_for(name):
        if name not in identities:
            if name == "best":
                raise ValueError("Best weights require a finite evaluation")
            raise ValueError(f"No {name} weights available in this checkpoint")
        artifact = ModelArtifact.from_state_dict(model)
        identity = identities[name]
        if identity == identities["selected"]:
            return artifact
        provenance = dict(artifact.metadata.provenance)
        provenance.pop("handoff", None)
        provenance["weight_selection"] = {
            "name": name,
            "phase": identity[0],
            "transaction": identity[1],
        }
        return replace(
            artifact,
            model_state_dict=candidates[name].require_weights(),
            metadata=replace(artifact.metadata, provenance=provenance),
        )

    return identities, artifact_for
