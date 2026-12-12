"""Recovery sources for published phase datasets and backbone revisions."""

import json
from pathlib import Path

from sequifier.io.atomic import atomic_save, write_json_atomic
from sequifier.trajectory.manifest import sequence_members


def auxiliary_outputs(report):
    """Record small publication metadata. Tensor and trajectory data stay in native artifacts."""
    outputs = {}
    backbone = report.get("backbone_publication") or {}
    if backbone.get("success"):
        path = backbone["manifest_path"]
        outputs[path] = {"json": json.loads(Path(path).read_bytes())}
        outputs[backbone["weights_path"]] = {"backbone": True}
    for phase in report["phases"]:
        provenance = phase["provenance"]
        for field in ("sequence_manifest", "committed_sequence_manifest"):
            path = provenance.get(field)
            if path:
                manifest = json.loads(Path(path).read_bytes())
                outputs[path] = {"json": manifest}
                if field == "committed_sequence_manifest":
                    for member in sequence_members(manifest):
                        outputs[str(Path(path).parent / member)] = {"trajectory": True}
    return outputs


def repair_auxiliary(report, paths, checkpoint, project):
    from sequifier.artifacts.model_artifact import ModelArtifact

    saved = report["computation"]["auxiliary"]
    for path in paths:
        entry = saved[project.name(path)]
        if "json" in entry:
            write_json_atomic(path, entry["json"])
        elif entry.get("backbone"):
            weights = (
                checkpoint["recovery"]["last_weights"]
                if checkpoint["recovery_type"] == "supervised"
                else ModelArtifact.from_state_dict(checkpoint["model"]).model_state_dict
            )
            atomic_save(
                path,
                {
                    k.removeprefix("backbone."): v.detach().cpu().clone()
                    for k, v in weights.items()
                    if k.startswith("backbone.")
                },
            )
        else:
            raise ValueError(f"Missing trajectory data requires training: {path}")
