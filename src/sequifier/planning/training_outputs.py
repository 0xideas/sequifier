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
        outputs[path] = {"json": json.loads(Path(path).read_bytes()), "backbone": True}
        outputs[backbone["weights_path"]] = {"backbone": True}
    for phase in report["phases"]:
        if path := phase["provenance"].get("sequence_manifest"):
            manifest = json.loads(Path(path).read_bytes())
            outputs[path] = {"json": manifest}
            for member in sequence_members(manifest):
                outputs[str(Path(path).parent / member)] = {"trajectory": True}
    return outputs


def repair_auxiliary(report, paths, artifact_for, project):
    saved = report["computation"]["auxiliary"]
    for path in paths:
        entry = saved[project.name(path)]
        if "json" in entry:
            write_json_atomic(path, entry["json"], track=not entry.get("backbone"))
        elif entry.get("backbone"):
            weights = artifact_for("selected").model_state_dict
            atomic_save(
                path,
                {
                    k.removeprefix("backbone."): v.detach().cpu().clone()
                    for k, v in weights.items()
                    if k.startswith("backbone.")
                },
                track=False,
            )
        else:
            raise ValueError(f"Missing trajectory data requires training: {path}")
