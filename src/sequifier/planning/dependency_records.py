"""Read the typed inputs and outputs preserved in Sequifier run records."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from sequifier.io.preprocessing_workspace import WORKSPACE_DIR
from sequifier.planning.artifacts import ProjectFiles, read_receipt


@dataclass(frozen=True)
class Artefact:
    path: Path
    kind: str = "file"


@dataclass
class Computation:
    command: str
    destination: Path
    inputs: list[Artefact]
    outputs: list[Artefact]
    output_models: dict[Path, Path] = field(default_factory=dict)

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


def _computation(kind, path, record, project):
    output_models = {}
    input_roles, output_roles = {}, {}
    if kind == "train":
        if record["status"] != "complete":
            return None
        saved = record["computation"]
        dest = project.path(record["model_path"])
        inputs = record["inputs"]
        outputs = {
            **record["outputs"],
            **saved["checkpoint"],
            **saved.get("report", {}),
        }
        output_roles = {name: "model export" for name in record["exports"]}
        output_roles.update({p["model_path"]: "phase model" for p in record["phases"]})
        output_roles[record["checkpoint_path"]] = "checkpoint"
    elif kind == "preprocess":
        if "outputs" not in record:
            return None
        dest = path.parent.parent / path.name.removesuffix(".run.json")
        inputs = record["inputs"].keys() - set(record.get("validation_only", ()))
        outputs = record["outputs"]
        output_roles = dict.fromkeys(record.get("splits", ()), "prepared split")
    else:
        if record["state"] != "complete":
            return None
        dest = path.parents[3] / path.parent.name
        inputs, outputs = record["inputs"], record["outputs"]
        request = record["settings"]["effective"]
        input_roles = {p: "model" for p in request["artifact"]["paths"]}
        output_roles[project.name(dest)] = (
            "rollout manifest"
            if "rollout" in request
            else "embeddings"
            if request["task"] == "embedding"
            else "predictions"
        )
        output_models = {
            project.path(p): project.path(entry["part"][0])
            for p, entry in outputs.items()
            if entry.get("part")
        }

    def entries(names, roles):
        if any(Path(name).is_absolute() for name in names):
            raise ValueError("Expected project-relative file bindings")
        return [Artefact(project.path(p), roles.get(p, "file")) for p in names]

    return Computation(
        kind,
        dest,
        entries(inputs, input_roles),
        entries(outputs, output_roles),
        output_models,
    )


def _records(root, errors):
    """Inspect native discovery locations. Never enter tensor or rollout staging trees."""

    def inaccessible(error):
        errors.append(str(error.filename))

    for directory, dirs, files in os.walk(root, onerror=inaccessible):
        base = Path(directory)
        dirs[:] = sorted(
            d for d in dirs if d not in {".git", ".hg", ".venv", "__pycache__"}
        )
        if base.name == WORKSPACE_DIR:
            dirs.clear()
            yield from (
                ("preprocess", base / f)
                for f in sorted(files)
                if f.endswith(".run.json")
            )
        elif base.name == ".sequifier-inference":
            dirs[:] = [d for d in dirs if d == "files"]
        elif (
            base.parent.parent.name == ".sequifier-inference"
            and base.parent.name == "files"
        ):
            dirs.clear()
            if "run.json" in files:
                yield "infer", base / "run.json"
        elif base == root / "checkpoints" or base.parent == root / "checkpoints":
            yield from (
                ("train", base / f) for f in sorted(files) if f.endswith(".json")
            )


def recorded_computations(root, errors):
    project = ProjectFiles(root)
    for kind, path in _records(root, errors):
        try:
            if path.is_symlink() and not path.resolve().is_relative_to(root):
                raise ValueError("Receipt outside project")
            record = read_receipt(path, kind)
            if record and (
                kind != "train"
                or record.get("artifact_type") == "sequifier_run_manifest"
                and "computation" in record
            ):
                run = _computation(kind, path, record, project)
                if run:
                    yield run
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            errors.append(str(path))
