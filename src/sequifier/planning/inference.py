"""Describe a resolved inference request without opening an execution backend."""

from pathlib import Path

from sequifier.helpers import normalize_path
from sequifier.planning.artifacts import Decision, brief


def show_inference_preview(config, decision):
    from sequifier.infer import _inference_destination

    source = config.data_path
    scope = source
    if config.split:
        scope = f"{config.split} ({source})"
    details = [f"Models {brief(config.model_paths)}", f"Input {scope}"]
    if config.rollout:
        details.append(f"Roll out up to {config.rollout.max_steps} steps")
        outputs = [
            normalize_path(config.rollout.output.manifest_path, config.project_root)
        ]
        details.append(
            f"Rollout members in {outputs[0]}.parts/<generation>/ "
            "(decisions.parquet and optional sequence-metadata.parquet)"
        )
    else:
        purpose = "embeddings" if config.task == "embedding" else "predictions"
        outputs = [
            _inference_destination(
                config.project_root,
                config.write_format,
                purpose,
                Path(path).stem,
                0,
                output_path=config.output_path,
                inference_name=config.run.inference_name,
            )[0]
            for path in config.model_paths
        ]
        if getattr(config, "output_probabilities", False):
            details.append(
                "Write one probabilities/<target>/ table per categorical target and output part"
            )
    if not config.rollout and config.shard_size:
        details.append(
            f"Up to {config.shard_size} rows per part, starting at {brief(outputs)}"
        )
    else:
        details.append(f"Output {brief(outputs)}")
    Decision(decision.action, decision.reason, tuple(details), decision.warnings).show(
        "infer"
    )
    from sequifier.planning.dependencies import publication_notice

    publication_notice(config.project_root, outputs)
