"""Read the typed inputs and outputs preserved in Sequifier run records."""

import hashlib
import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from sequifier.contract_versions import ContractVersions, require_contract_version
from sequifier.io.preprocessing_workspace import WORKSPACE_DIR


@dataclass(frozen=True)
class Artefact:
    path: Path
    sha256: str | None
    stamp: tuple[int, ...] = ()
    kind: str = "file"

    def matches(self, other):
        if self.path != other.path:
            return False
        if self.sha256 and other.sha256:
            return self.sha256 == other.sha256
        return bool(self.stamp and self.stamp == other.stamp)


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


def _artefacts(entries, excluded=(), *, kinds=None):
    result = []
    kinds = kinds or {}
    excluded = set(excluded)
    for name, value in entries.items():
        if value is None or name in excluded:
            continue
        digest = value if isinstance(value, str) else value["sha256"]
        stamp = () if isinstance(value, str) else tuple(value.get("stat", ()))
        if (
            not Path(name).is_absolute()
            or not isinstance(digest, str)
            or not digest
            or any(not isinstance(n, int) for n in stamp)
        ):
            raise ValueError("Invalid recorded file identity")
        result.append(Artefact(Path(name), digest, stamp, kinds.get(name, "file")))
    return result


def _inputs(entries, selection, kinds=None):
    if "validation_only" in selection:
        return _artefacts(entries, selection["validation_only"], kinds=kinds)
    # Older receipts fingerprinted entire indexed stores without identifying
    # which split was selected. Preserve that uncertainty on member queries.
    kinds = dict(kinds or {})
    stores = {
        Path(p).parent
        for p in entries
        if p.endswith(".split.json")
        and str(Path(p).with_name("dataset.json")) in entries
        and str(Path(p).with_name("metadata.json")) in entries
    }
    for p in entries:
        path = Path(p)
        if path.parent in stores and (
            p.endswith((".split.json", "-windows.parquet"))
            or path.match("items-*.parquet")
        ):
            kinds[p] = "unconfirmed split member"
    return _artefacts(entries, kinds=kinds)


def _computation(kind, path, record, content):
    if kind == "indexed":
        if record.get("format") != "sequifier.indexed-sequences":
            return None
        require_contract_version(
            "indexed dataset", record["version"], ContractVersions.INDEXED_SEQUENCES
        )
        provenance = record.get("provenance") or {}
        if "preparation" not in provenance:
            return None
        dest = path.parent
        sources = {entry["path"]: entry["sha256"] for entry in provenance["files"]}
        outputs = {
            str(dest / name): digest for name, digest in record["checksums"].items()
        }
        outputs[str(path)] = hashlib.sha256(content).hexdigest()
        kinds = {
            name: "prepared split" for name in outputs if name.endswith(".split.json")
        }
        return ("preprocess", dest), Computation(
            "preprocess", dest, _artefacts(sources), _artefacts(outputs, kinds=kinds)
        )
    if kind == "train":
        if record.get("artifact_type") != "sequifier_run_manifest":
            return None
        require_contract_version(
            "run manifest", record["format_version"], ContractVersions.RUN_MANIFEST
        )
        if record["status"] != "complete":
            return None
        saved = record.get("computation", {})
        # Source provenance is what the run consumed. Input observations supply
        # cached stat information only when their bytes agree with that evidence.
        sources = dict(record["source_provenance"])
        for name, observed in saved.get("inputs", {}).items():
            if observed and observed["sha256"] == sources.get(name):
                sources[name] = observed
        inputs = _inputs(sources, saved)
        kinds = {p: "model export" for p in record["exports"]}
        for phase in record.get("phases", ()):
            kinds[phase["model_path"]] = "phase model"
        outputs = _artefacts(
            saved.get("outputs", record.get("export_checksums", {})), kinds=kinds
        )
        if stamp := saved.get("checkpoint"):
            outputs.append(
                Artefact(
                    Path(record["checkpoint_path"]), None, tuple(stamp), "checkpoint"
                )
            )
        if not isinstance(record["run_id"], str) or not isinstance(
            record["checkpoint_path"], str
        ):
            raise ValueError("Invalid training run identity")
        return (kind, record["run_id"], record["checkpoint_path"]), Computation(
            kind, Path(record["model_path"]), inputs, outputs
        )
    input_kinds, output_kinds, output_models = {}, {}, {}
    if kind == "preprocess":
        if "outputs" not in record and "owned" in record:
            return None  # Pending publication.
        dest = path.parent.parent / path.name.removesuffix(".run.json")
        inputs, outputs = record["inputs"], record["outputs"]
        output_kinds = {
            p: "prepared split" for p in outputs if p.endswith(".split.json")
        }
    else:
        require_contract_version(
            "inference workspace",
            record["version"],
            ContractVersions.INFERENCE_WORKSPACE,
        )
        if record["state"] != "complete":
            return None
        dest = path.parents[3] / path.parent.name
        inputs, outputs = record["input_files"], record["output_files"]
        request = record["request"]
        root = Path(request["run"]["project_root"])
        input_kinds = {str(root / p): "model" for p in request["artifact"]["paths"]}
        models = defaultdict(list)
        for name in input_kinds:
            models[Path(name).stem].append(Path(name))
        for output, (stem, _part) in record.get("parts", {}).items():
            if len(models[stem]) == 1:
                output_models[Path(output)] = models[stem][0]
        task = request["task"]
        primary_kind = (
            "rollout manifest"
            if "rollout" in request
            else "embeddings"
            if task == "embedding"
            else "predictions"
        )
        output_kinds[str(dest)] = primary_kind
    return (kind, dest), Computation(
        kind,
        dest,
        _inputs(inputs, record, kinds=input_kinds),
        _artefacts(outputs, kinds=output_kinds),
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
        if (
            "dataset.json" in files
            and "metadata.json" in files
            and not (base.parent / WORKSPACE_DIR / f"{base.name}.run.json").exists()
        ):
            yield "indexed", base / "dataset.json"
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
        elif base.name == "checkpoints":
            yield from (
                ("train", base / f) for f in sorted(files) if f.endswith(".json")
            )
        elif (
            base.parent.name == "training"
            and base.parent.parent.name == "outputs"
            and "report.json" in files
        ):
            yield "train", base / "report.json"
        elif (
            base.parent.name == "runs"
            and base.parent.parent.name == "checkpoints"
            and "manifest.json" in files
        ):
            yield "train", base / "manifest.json"


def recorded_computations(root, errors):
    seen = set()
    for kind, path in _records(root, errors):
        try:
            if not path.is_file() or (
                path.is_symlink() and not path.resolve().is_relative_to(root)
            ):
                raise ValueError("Record is outside this project or unavailable")
            content = path.read_bytes()
            parsed = _computation(kind, path, json.loads(content), content)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            errors.append(str(path))
            continue
        if parsed is not None:
            key, run = parsed
            if key not in seen:
                seen.add(key)
                yield run
