"""Destination-scoped execution and publication for the inference command."""

import json
import shutil
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from uuid import UUID, uuid4

from loguru import logger

from sequifier.contract_versions import ContractVersions, require_contract_version
from sequifier.fingerprints import setting_difference
from sequifier.helpers import normalize_path
from sequifier.io.atomic import atomic_path, file_lock, write_json_atomic
from sequifier.io.output_paths import (
    require_file_destinations,
    validate_inference_destination,
)
from sequifier.planning.artifacts import (
    Decision,
    brief,
    differences,
    files_under,
    observe,
    verified_file,
)

_DIRECTORY = ".sequifier-inference"


def _entry(path):
    path = Path(path)
    path = path.parent.resolve() / path.name
    if _DIRECTORY in path.parts or path.name in {"", ".", ".."}:
        raise ValueError(f"Reserved inference destination: {path}")
    require_file_destinations([path])
    return path


def _control(path):
    return path.parent / _DIRECTORY / "files" / path.name


def _read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _primary(request):
    root = request.run.project_root
    rollout = getattr(request, "rollout", None)
    if rollout:
        return normalize_path(rollout.output.manifest_path, root)
    from sequifier.infer import _inference_destination

    output = request.output
    path = output.path if output else None
    destination, _ = _inference_destination(
        root,
        output.format if output else "csv",
        "embeddings" if request.task == "embedding" else "predictions",
        Path(request.artifact.paths[0]).stem,
        0,
        output_path=path,
    )
    return destination


def observed_inputs(record):
    patterns = record.get("input_globs", {})

    def files():
        for name in record["inputs"]:
            if name in patterns:
                directory = Path(name)
                for pattern in patterns[name]:
                    yield from sorted(p for p in directory.glob(pattern) if p.is_file())
            else:
                yield from files_under([name])

    return observe(files(), record.get("input_files"))


class InferenceWorkspace:
    def __init__(self, directory, record, previous=None):
        self.directory = directory
        self.record = record
        self.outputs = {}
        self.previous = previous
        self.repair = set()
        self.decision: Decision | None = None
        self.previous_outputs = ()
        self.pending_parts: set[tuple[str, int]] | None = None
        self.parts = {}
        self.observations_changed = False

    @property
    def work(self):
        return self.directory / UUID(self.record["id"]).hex

    def save(self):
        write_json_atomic(self.directory / "run.json", self.record)

    def begin(self, inputs):
        self.work.mkdir(exist_ok=True)
        self.record.update(
            state="running", inputs=[str(Path(path).absolute()) for path in inputs]
        )
        self.record["input_files"] = observed_inputs(self.record)
        self.save()
        if self.previous is not None and self.previous.is_dir():
            shutil.rmtree(self.previous)

    def missing_outputs(self):
        saved = self.record.get("output_files", {})
        if self.record["state"] == "ready":
            staged = self.record.get("staged_files", {})
            saved = {
                name: staged.get(str(self.work / f"output-{i}")) or saved.get(name)
                for i, name in enumerate(self.record["outputs"])
            }
        current = observe(self.record["outputs"], saved)
        missing = [
            Path(name)
            for name, value in current.items()
            if not verified_file(saved.get(name), value)
            or _read(_control(Path(name)) / "owner.json") != self.record["id"]
        ]

        if not missing and self.record["state"] == "complete" and current != saved:
            self.record["output_files"] = current
            self.observations_changed = True
        return missing

    def staged(self, index):
        path = self.work / f"output-{index}"
        expected = self.record.get("staged_files", {}).get(str(path))
        current = observe([path], self.record.get("staged_files"))[str(path)]
        return verified_file(expected, current)

    def clean_staging(self):
        if "rollout" not in self.record["request"] and self.work.exists():
            shutil.rmtree(self.work)

    def publish(self):
        """Serialize overlapping output sets, including another run's sidecars."""
        outputs = self.record["outputs"]
        paths = [Path(name) for name in outputs]
        with ExitStack() as locks:
            for parent in sorted({path.parent for path in paths}):
                locks.enter_context(file_lock(parent / _DIRECTORY / "publish.lock"))
            missing = set(self.missing_outputs())
            for index, path in enumerate(paths):
                owner_path = _control(path) / "owner.json"
                if path not in missing:
                    continue
                staged = self.work / f"output-{index}"
                if not self.staged(index):
                    return False
                validate_inference_destination(
                    path, self.record["inputs"], label="output"
                )
                with atomic_path(path, durable=True) as temporary:
                    shutil.copyfile(staged, temporary)
                    # Invalidate the previous publication before replacing the file.
                    write_json_atomic(owner_path, None)
                write_json_atomic(owner_path, self.record["id"])
            self.record["output_files"] = observe(
                paths, self.record.get("output_files")
            )
            self.record["state"] = "complete"
            if "rollout" not in self.record["request"]:
                self.record.pop("staged_files", None)
            self.save()
            self.clean_staging()
        return True


_active: ContextVar[InferenceWorkspace | None] = ContextVar(
    "inference_workspace", default=None
)


def _request_identity(request, random_seed, skip_metadata):
    identity = request.model_dump(mode="json", exclude_none=True)
    identity["run"]["project_root"] = str(Path(request.run.project_root).resolve())
    if not getattr(request, "rollout", None) and request.output is None:
        from sequifier.config.inference_request import (
            ForecastOutput,
            PolicyOutput,
            TableOutput,
        )

        default = {
            "forecast": ForecastOutput,
            "policy": PolicyOutput,
            "embedding": TableOutput,
        }
        identity["output"] = default[request.task]().model_dump(exclude_none=True)
    if rollout := getattr(request, "rollout", None):
        if rollout.seed is not None:
            identity["seed_layout_version"] = ContractVersions.ROLLOUT_SEED_LAYOUT
        identity["sequence_data_version"] = ContractVersions.SEQUENCE_DATA_MANIFEST
    if random_seed:
        identity["run"]["reproducibility"]["seed"] = "random"
    if request.task == "policy":
        identity["policy_input_layout_version"] = ContractVersions.POLICY_INPUT_LAYOUT
    if request.task in {"policy", "forecast"} and not request.rollout:
        identity["prediction_table_version"] = ContractVersions.PREDICTION_TABLE
    if getattr(request.output, "output_probabilities", False):
        identity["probability_table_version"] = ContractVersions.PROBABILITY_TABLE
    identity["skip_metadata"] = skip_metadata
    return identity


def _plan_inference(request, primary, directory, identity):
    record = _read(directory / "run.json")
    if record is not None:
        require_contract_version(
            "inference workspace",
            record.get("version"),
            ContractVersions.INFERENCE_WORKSPACE,
        )
    previous = None
    previous_outputs = ()
    reason = "no previous execution"
    refreshed = False
    if record is not None:
        if diff := setting_difference(record["request"], identity, ordered=True):
            reason = f"inference settings changed: {diff}"
        elif "input_files" not in record:
            reason = (
                "previous inputs were not fingerprinted"
                if record["state"] != "running"
                else ""
            )
        else:
            saved = record["input_files"]
            current = observed_inputs(record)
            changes = differences(saved, current)
            reason = f"input changed: {brief(changes)}" if changes else ""
            if not changes and current != saved:
                record["input_files"] = current
                refreshed = True
        if reason:
            previous = InferenceWorkspace(directory, record).work
            previous_request = record["request"]
            if "rollout" not in identity and all(
                previous_request.get(k) == identity.get(k)
                for k in ("task", "artifact", "output")
            ):
                previous_outputs = record.get("outputs", ())
            if record["state"] != "complete" and (previous / "reset.json").exists():
                raise RuntimeError(
                    f"Finish the interrupted rollout at {primary} before replacing it"
                )
            record = None
    if record is None:
        record = {
            "version": ContractVersions.INFERENCE_WORKSPACE,
            "id": uuid4().hex,
            "state": "running",
            "request": identity,
            "seed": request.run.reproducibility.seed,
        }
    work = InferenceWorkspace(directory, record, previous)
    work.observations_changed = refreshed
    work.previous_outputs = previous_outputs
    decision = Decision("run " + request.task, reason or "interrupted execution")
    if record["state"] in {"complete", "ready"}:
        missing = work.missing_outputs()
        if not missing and record["state"] == "complete":
            decision = Decision("skip")
        elif all(
            work.staged(i)
            for i, name in enumerate(record["outputs"])
            if Path(name) in missing
        ):
            decision = Decision(
                "publish", "restore staged outputs", (brief(missing) or str(primary),)
            )
        else:
            decision = Decision(
                "run " + request.task, f"output missing or changed: {brief(missing)}"
            )
            if "rollout" not in identity:
                work.repair = set(map(str, missing))
                parts = record.get("parts", {})
                if work.repair <= parts.keys():
                    work.pending_parts = {
                        (parts[name][0], parts[name][1]) for name in work.repair
                    }
    reset = _read(work.work / "reset.json")
    if (
        decision.action not in {"skip", "publish"}
        and reset
        and reset["recovery"] == "manual"
    ):
        raise RuntimeError(
            f"Interrupted inference episode {record['id']} at {primary} requires manual adapter recovery"
        )
    return work, decision


@contextmanager
def inference_workspace(request, *, random_seed, skip_metadata, preview=False):
    primary = _entry(_primary(request))
    # Check declared sources before creating the destination's lock directory.
    declared = [
        *request.artifact.paths,
        request.input.path,
        request.input.static_data_path,
        request.input.metadata_config_path,
    ]
    validate_inference_destination(
        primary,
        [normalize_path(path, request.run.project_root) for path in declared if path],
        label="inference output",
    )
    directory = _control(primary)
    identity = _request_identity(request, random_seed, skip_metadata)
    with nullcontext() if preview else file_lock(directory / "run.lock"):
        work, decision = _plan_inference(request, primary, directory, identity)
        record = work.record
        if preview:
            from sequifier.planning.dependencies import publication_notice

            if decision.action in {"skip", "publish"}:
                decision.show("infer")
                if decision.action == "publish":
                    missing = work.missing_outputs()
                    publication_notice(
                        request.run.project_root, missing, recorded=missing
                    )
                yield None
            else:
                work.decision = decision
                yield work
            return
        if decision.action in {"skip", "publish"}:
            if decision.action == "publish" and not work.publish():
                raise RuntimeError("Missing staged inference output")
            if decision.action == "skip":
                if work.observations_changed:
                    work.save()
                work.clean_staging()
            logger.info(f"Reusing inference at '{primary}'")
            yield None
            return
        token = _active.set(work)
        try:
            yield work
            if work.repair:
                if not work.repair <= work.outputs.keys():
                    raise RuntimeError(
                        "Inference did not restore the requested outputs"
                    )
            else:
                record["outputs"] = list(work.outputs)
                record.pop("output_files", None)
            record.update(
                state="ready",
                parts={
                    **(record.get("parts", {}) if work.repair else {}),
                    **work.parts,
                },
            )
            if differences(record["input_files"], observed_inputs(record)):
                raise ValueError("Inference inputs changed during execution")
            record["staged_files"] = observe(
                work.work / f"output-{i}" for i in work.outputs.values()
            )
            work.save()
            if not work.publish():
                raise RuntimeError("Missing staged inference output")
        finally:
            _active.reset(token)


@contextmanager
def inference_output(path):
    work = _active.get()
    if work is None:
        yield path
        return
    path = str(_entry(path))
    index = work.record["outputs"].index(path) if work.repair else len(work.outputs)
    name = f"output-{index}"
    if path in work.outputs:
        raise ValueError(f"Multiple inference outputs target {path}")
    with atomic_path(work.work / name, durable=True) as temporary:
        yield str(temporary)
    work.outputs[path] = index


def note_output_part(destination, model, part):
    work = _active.get()
    if work is not None:
        work.parts[str(_entry(destination))] = [model, part]


def needs_part(config, model, part=None):
    """Independent deterministic batches can be repaired without replaying their peers."""
    work = _active.get()
    if (
        work is None
        or work.pending_parts is None
        or config.infer_with_dropout
        or config.sample_from_distribution_columns
    ):
        return True
    if part is None:
        return any(name == model for name, _ in work.pending_parts)
    return (model, part) in work.pending_parts


def rollout_journal():
    work = _active.get()
    if work is not None:
        from sequifier.rollout.inference_journal import InferenceJournal

        return InferenceJournal(work.work, work.record["id"])
    return None


def bind_inference_inputs(config):
    work = _active.get()
    if work is not None:
        inputs = config.input_paths()
        for paths in (config.image_paths, config.preconditioning_image_paths):
            inputs.extend(
                normalize_path(p, config.project_root) for p in (paths or {}).values()
            )
        for model in getattr(config, "_models", ()):
            inputs.extend(model.external_files)
        if model := getattr(config, "_model", None):
            inputs.extend(model.external_files)
        source = getattr(config, "_prepared_source", None)
        checked = set(source.dependencies.validation_only) if source else set()
        metadata = getattr(config, "dataset_metadata", None)
        if indexed := getattr(config, "_indexed_view", None):
            metadata = indexed.metadata()
            checked.update(str(p) for p in indexed.validation_only_files())
        work.record["validation_only"] = sorted(checked)
        if metadata:
            for source in metadata.image_sources.values():
                paths = (
                    source.path,
                    source.time_index_path,
                    *source.video_index_paths.values(),
                )
                inputs.extend(
                    normalize_path(p, config.project_root) for p in paths if p
                )
            if prefix := metadata.preconditioning_image:
                inputs.extend(
                    normalize_path(p, config.project_root)
                    for p in (prefix.paths or {}).values()
                )
        if config.training_config_path:
            from sequifier.config.composition import load_composed_yaml_config

            load_composed_yaml_config(config.training_config_path, input_paths=inputs)
        if config.data_path:
            source = Path(
                normalize_path(config.data_path, config.project_root)
            ).absolute()
            if source.is_dir() and config.read_format in {"parquet", "csv", "pt"}:
                patterns = (
                    [f"**/*.{config.read_format}"]
                    if config.input_layout == "raw"
                    else [f"*.{config.read_format}", "metadata.json"]
                )
                work.record["input_globs"] = {str(source): patterns}
        work.begin(inputs)


def probability_table(columns, probabilities):
    """Build the public class-probability table in decision and decoder order."""
    import polars as pl

    schema = [(str(label), pl.Float64) for label in columns]
    return pl.DataFrame(probabilities, schema=schema, orient="row")


def write_inference_data(data, path, write_format):
    from sequifier.helpers import write_data

    work = _active.get()
    if work and work.repair and str(_entry(path)) not in work.repair:
        return
    with inference_output(path) as destination:
        write_data(data, destination, write_format)
