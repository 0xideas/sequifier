"""Read the typed inputs and outputs preserved in Sequifier run records."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Artefact:
    path: Path
    kind: str = "file"
    publication: str | None = None
    observation: dict | None = field(default=None, compare=False, repr=False)


@dataclass
class Computation:
    command: str
    destination: Path
    inputs: list[Artefact]
    outputs: list[Artefact]
    output_models: dict[Path, Path] = field(default_factory=dict)

    publication: str | None = None
    config: str | None = None
    current: bool = True

    def affected_outputs(self, inputs):
        if not self.output_models or any(item.kind != "model" for item in inputs):
            return self.outputs
        models = {item.path for item in inputs}
        return [
            item
            for item in self.outputs
            if item.path not in self.output_models
            or self.output_models[item.path] in models
        ]


def computation(record, destination, project):
    """Project a completed receipt onto the input and output relations."""
    stage = record["stage"]
    inputs, outputs = record["inputs"], record["outputs"]
    input_roles, output_roles, models = {}, {}, {}
    config_files = record.get("config_files", {})
    if stage == "train":
        config_files = record["settings"].get("config_files", {})
        saved = record["computation"]
        outputs = {**outputs, **saved["checkpoint"], **saved.get("report", {})}
        output_roles = dict.fromkeys(record["exports"], "model export")
        output_roles.update({p["model_path"]: "phase model" for p in record["phases"]})
        output_roles[record["checkpoint_path"]] = "checkpoint"
    elif stage == "preprocess":
        output_roles = dict.fromkeys(record.get("splits", ()), "prepared split")
    elif stage == "infer":
        request = record["settings"]["effective"]
        input_roles = dict.fromkeys(request["artifact"]["paths"], "model")
        output_roles[project.name(destination)] = (
            "rollout manifest"
            if "rollout" in request
            else "embeddings"
            if request["task"] == "embedding"
            else "predictions"
        )
        models = {
            project.path(path): project.path(entry["part"][0])
            for path, entry in outputs.items()
            if entry.get("part")
        }
        outputs = {path: entry["published"] for path, entry in outputs.items()}

    inputs = {**config_files, **inputs}
    input_roles.update(dict.fromkeys(config_files, "config"))
    if stamp := record.get("destination_observation"):
        outputs = {project.name(destination): stamp, **outputs}

    def entries(observations, roles):
        return [
            Artefact(project.path(name), roles.get(name, "file"), observation=stamp)
            for name, stamp in observations.items()
        ]

    return Computation(
        stage,
        Path(destination),
        entries(inputs, input_roles),
        entries(outputs, output_roles),
        models,
    )
