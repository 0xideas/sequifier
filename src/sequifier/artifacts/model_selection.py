"""Resolve the selected, last and best weights at a completed phase boundary."""

from dataclasses import replace

from sequifier.artifacts.model_artifact import ModelArtifact


def retained_exports(identities, requested, weights):
    """Keep one snapshot for each requested alternative to the selected weights."""
    seen = {identities["selected"]}
    retained = {}
    for name in requested:
        identity = identities.get(name)
        if identity is not None and identity not in seen:
            retained[name] = weights(name)
            seen.add(identity)
    return {
        "export_selections": {
            name: value for name, value in identities.items() if name != "selected"
        },
        **({"export_weights": retained} if retained else {}),
    }


def checkpoint_exports(checkpoint):
    """Return phase/transaction identities and a lazy portable-model reader."""
    selected = checkpoint["phase_boundary"]["selected"]
    if selected is None or checkpoint["phase_boundary"]["active"] is not None:
        raise ValueError("Model export requires a completed phase checkpoint")
    identities = {"selected": (selected["phase"], selected["transaction"])}
    if checkpoint["recovery_type"] == "supervised":
        recovery = checkpoint["recovery"]
        state = recovery["run_state"]
        identities["last"] = (
            state["phase_offset"] + state["phase_index"],
            state["optimizer_step"],
        )
        weights = {"last": recovery["last_weights"]}
        best = state["selection"]
        if best["metric"] is not None:
            identities["best"] = (best["phase_index"], best["transaction"])
            weights["best"] = best["weights"]
    else:
        identities.update(
            (name, tuple(identity))
            for name, identity in checkpoint["export_selections"].items()
        )
        weights = checkpoint.get("export_weights", {})

    def artifact_for(name):
        if name not in identities:
            if name == "best":
                raise ValueError("Best weights require a finite evaluation")
            raise ValueError(f"No {name} weights available in this checkpoint")
        artifact = ModelArtifact.from_state_dict(checkpoint["model"])
        identity = identities[name]
        if identity == identities["selected"]:
            return artifact
        for stored, snapshot in weights.items():
            if identities[stored] == identity:
                provenance = dict(artifact.metadata.provenance)
                provenance.pop("handoff", None)
                provenance["weight_selection"] = {
                    "name": name,
                    "phase": identity[0],
                    "transaction": identity[1],
                }
                return replace(
                    artifact,
                    model_state_dict=snapshot,
                    metadata=replace(artifact.metadata, provenance=provenance),
                )
        raise ValueError(
            f"The terminal checkpoint did not retain {name} weights. "
            "Request this selection when training."
        )

    return identities, artifact_for
