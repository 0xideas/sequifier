"""Recovery sources for published phase datasets and backbone revisions."""

import json
from pathlib import Path

from sequifier.io.atomic import atomic_save, write_json_atomic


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
        if path := provenance.get("sequence_manifest"):
            manifest = json.loads(Path(path).read_bytes())
            outputs[path] = {"json": manifest}
            entries = [manifest["sequence_metadata"], *manifest["shards"]]
            for entry in entries:
                outputs[str(Path(path).parent / entry["path"])] = {
                    "sha256": entry["sha256"]
                }
    return outputs


def repair_auxiliary(report, paths, checkpoint):
    from sequifier.artifacts.state_dict import canonicalize_state_dict

    saved = report["computation"]["auxiliary"]
    for path in paths:
        entry = saved[str(path)]
        if "json" in entry:
            write_json_atomic(path, entry["json"])
        elif entry.get("backbone"):
            weights = canonicalize_state_dict(checkpoint["model"]["model_state_dict"])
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
