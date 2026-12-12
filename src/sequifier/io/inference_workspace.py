"""Destination-scoped execution and publication for the inference command."""

import json
import re
import shutil
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from itertools import count
from pathlib import Path
from uuid import UUID, uuid4

from loguru import logger

from sequifier.helpers import normalize_path
from sequifier.io.atomic import atomic_path, destination_lock, file_lock
from sequifier.io.output_paths import (
    require_file_destinations,
    validate_inference_destination,
)
from sequifier.planning.artifacts import (
    RECEIPT_FORMAT,
    Decision,
    FinishedOutputExistsError,
    ProjectFiles,
    brief,
    compare_settings,
    differences,
    matches,
    settings_snapshot,
)
from sequifier.planning.catalog import (
    current_receipt,
    input_changes,
    publish,
    write_journal,
)
from sequifier.planning.ownership import capture_outputs
from sequifier.planning.settings import portable_settings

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


def _primary(request, model_path=None):
    root = request.run.project_root
    rollout = getattr(request, "rollout", None)
    if rollout:
        return normalize_path(rollout.output.manifest_path, root)
    from sequifier.infer import _inference_destination

    output = request.output
    path = output.path if output else None
    destination, _ = _inference_destination(
        root,
        output.write_format if output else "csv",
        "embeddings" if request.task == "embedding" else "predictions",
        Path(model_path or request.artifact.paths[0]).stem,
        0,
        output_path=path,
        inference_name=request.run.inference_name,
    )
    return destination


def _existing_parts(first):
    """Find numbered siblings, including later parts when part zero is absent."""
    prefix = first.stem.removesuffix("000")
    pattern = re.compile(
        re.escape(prefix) + r"(?:[0-9]{3}|[1-9][0-9]{3,})" + re.escape(first.suffix)
    )
    for path in first.parent.glob("*"):
        if pattern.fullmatch(path.name):
            yield path


def _finished_outputs(request, project, record):
    """Find published destinations while allowing an interrupted writer to resume."""
    candidates = set()
    if getattr(request, "rollout", None):
        candidates.add(Path(_primary(request)))
    else:
        from sequifier.infer import _inference_destination

        for model in request.artifact.paths:
            candidates.update(_existing_parts(_primary(request, model)))
            if getattr(request.output, "output_probabilities", False):
                first, _ = _inference_destination(
                    request.run.project_root,
                    request.output.write_format,
                    "probabilities",
                    Path(model).stem,
                    0,
                    inference_name=request.run.inference_name,
                )
                for target in first.parent.glob("*"):
                    candidates.update(_existing_parts(target / first.name))

    if record:
        outputs = record.get("outputs", {})
        if record["state"] == "complete":
            candidates.update(project.path(name) for name in outputs)
        else:
            # A ready journal records ownership before publishing each staged file.
            recovering = set(record.get("owned", ()))
            recovering.update(
                name for name, entry in outputs.items() if entry.get("owned")
            )
            candidates = {
                p
                for p in candidates
                if project.name(p.parent.resolve() / p.name) not in recovering
            }
    return sorted({p.parent.resolve() / p.name for p in candidates if p.is_file()})


def _finished_output_error(path):
    return FinishedOutputExistsError(
        f"Finished inference output already exists at {path}. "
        "Use --replace to purge this config's outputs before inference."
    )


def table_members(directory, extension):
    return sorted(p for p in Path(directory).glob(f"*.{extension}") if p.is_file())


def observed_inputs(project, record):
    paths = list(record["bindings"])
    if manifest := record.get("sequence_manifest"):
        from sequifier.trajectory.manifest import sequence_files

        paths.extend(sequence_files(project.path(manifest)))
    if view := record.get("view"):
        from sequifier.io.indexed_sequences import IndexedView

        selected = IndexedView.load(project.path(view))
        paths.extend(selected.root / name for name in selected.selected_members())
    for directory, selection in record.get("folders", {}).items():
        path = project.path(directory)
        if not path.is_dir():
            raise FileNotFoundError(f"Missing input directory: {path}")
        if selection["reader"] == "raw":
            from sequifier.preprocess import _folder_input_files

            static = selection.get("static")
            paths.extend(
                _folder_input_files(
                    str(path),
                    selection["format"],
                    (project.path(static) if static else None,),
                )
            )
        elif selection["reader"] == "media":
            from sequifier.io.images import media_files

            paths.extend(media_files(str(path), str(project.root)))
        else:
            paths.extend(table_members(path, selection["format"]))
            if selection["format"] == "pt" and (path / "metadata.json").is_file():
                paths.append(path / "metadata.json")
    return project.require(paths)


class InferenceWorkspace:
    def __init__(self, directory, record, project, previous=None):
        self.directory = directory
        self.project = project
        self.record = record
        self.outputs = {}
        self.slots = count()
        self.fresh = False
        self.previous = previous
        self.repair = set()
        self.decision: Decision | None = None
        self.previous_outputs: list[Path] = []
        self.starting_inputs = {}
        self.pending_parts: set[tuple[str, int]] | None = None
        self.parts = {}

    @property
    def work(self):
        return self.directory / UUID(self.record["id"]).hex

    def save(self):
        write_journal(self.project.root, self.directory / "run.json", self.record)

    def begin(self, inputs):
        self.work.mkdir(parents=True, exist_ok=True)
        if not self.repair:
            self.record["state"] = "running"
            self.record["bindings"] = sorted(
                {self.project.name(Path(p).absolute()) for p in inputs}
            )
            self.record["inputs"] = observed_inputs(self.project, self.record)
            self.save()
        self.starting_inputs = (
            observed_inputs(self.project, self.record)
            if self.repair
            else self.record["inputs"]
        )
        if self.previous is not None and self.previous.is_dir():
            shutil.rmtree(self.previous)

    def missing_outputs(self):
        outputs = self.record["outputs"]
        current = self.project.inventory(outputs)
        return [
            self.project.path(name)
            for name, entry in outputs.items()
            if not matches(entry.get("published"), current[name])
        ]

    def staged(self, entry):
        path = self.work / f"output-{entry['slot']}"
        stamp = self.project.inventory([path])[self.project.name(path)]
        return matches(entry.get("staged"), stamp, strict=True)

    def clean_staging(self):
        if self.record["state"] != "complete":
            return
        directory = self.work
        if "rollout" in self.record["settings"]["effective"]:
            directory = directory / "operations"
        if directory.exists():
            shutil.rmtree(directory)

    def publish(self, primary):
        """Serialize overlapping output sets, including another run's sidecars."""
        outputs = self.record["outputs"]
        paths = [self.project.path(name) for name in outputs]
        bindings = (
            self.record["inputs"]
            if self.record.get("sequence_manifest")
            else self.record["bindings"]
        )
        inputs = [self.project.path(p) for p in bindings]
        with ExitStack() as locks:
            for parent in sorted({path.parent for path in paths}):
                locks.enter_context(file_lock(parent / _DIRECTORY / "publish.lock"))
            for name, entry in outputs.items():
                path = self.project.path(name)
                if (
                    entry.get("pending")
                    and path.exists()
                    and not entry.get("owned")
                    and "published" not in entry
                ):
                    raise FinishedOutputExistsError(
                        f"Inference publication would overwrite another output: {path}. "
                        "Use --replace to purge this config's outputs before inference."
                    )
            for name, entry in outputs.items():
                if not entry.get("pending"):
                    continue
                path = self.project.path(name)
                if not self.staged(entry):
                    return False
                validate_inference_destination(
                    path,
                    inputs,
                    label="output",
                )
                if not entry.get("owned"):
                    entry["owned"] = True
                    self.save()
                with atomic_path(path, durable=True) as temporary:
                    shutil.copyfile(self.work / f"output-{entry['slot']}", temporary)
                entry["published"] = self.project.inventory([path])[name]
                del entry["pending"]
                if "rollout" not in self.record["settings"]["effective"]:
                    del entry["staged"]
            self.record["state"] = "complete"
            self.record.pop("owned", None)
            publish(
                self.project.root,
                self.directory / "run.json",
                primary,
                self.record,
            )
            self.clean_staging()
        return True


_active: ContextVar[InferenceWorkspace | None] = ContextVar(
    "inference_workspace", default=None
)


def _settings(request, authored, project, skip_metadata):
    effective = request.effective_request()
    if authored.get("run", {}).get("reproducibility", {}).get("seed") == "random":
        effective["run"]["reproducibility"]["seed"] = "random"
    inputs = effective["input"]
    inline = inputs.get("inline_metadata") is not None
    if inline and not skip_metadata:
        raise ValueError("input.inline_metadata requires --skip-metadata")
    if skip_metadata and (
        request.task == "policy" or inputs.get("layout") in {"raw", "indexed"}
    ):
        raise ValueError("This inference route requires its metadata")
    if inline:
        effective["metadata_source"] = "inline"
    elif inputs.get("metadata_config_path") or inputs.get("training_route"):
        effective["metadata_source"] = "embedded" if skip_metadata else "configured"
    else:
        effective["metadata_source"] = "inferred"
    return settings_snapshot(
        portable_settings(authored, project), portable_settings(effective, project)
    )


def _plan_inference(request, primary, directory, settings, project, record):
    previous = None
    previous_outputs = []
    reason = "no previous execution"
    warnings = ()
    if not record and primary.exists():
        raise FileExistsError(f"Inference output has no owning receipt: {primary}")
    if record:
        previous_outputs = [project.path(p) for p in record.get("owned", ())]
        baseline = record

        def replay(authored):
            from sequifier.config.inference_request import REQUESTS

            values = {
                **authored,
                "run": {**authored.get("run", {}), "project_root": str(project.root)},
            }
            if values["run"].get("reproducibility", {}).get("seed") == "random":
                values["run"]["reproducibility"] = {
                    **values["run"]["reproducibility"],
                    "seed": baseline["seed"],
                }
            return _settings(
                REQUESTS.validate_python(values),
                authored,
                project,
                baseline["settings"]["effective"]["metadata_source"]
                in {"inline", "embedded"},
            )["effective"]

        reason, warnings = compare_settings(record["settings"], settings, replay)
        if not reason:
            current = observed_inputs(project, record)
            if changes := input_changes(project, record["inputs"], current):
                reason = f"input changed: {brief(changes)}"
        if reason:
            previous = directory / UUID(record["id"]).hex
            previous_outputs.extend(project.path(p) for p in record.get("outputs", {}))
            if (
                record["state"] != "complete"
                and (previous / "operations" / "reset.json").exists()
            ):
                raise RuntimeError(
                    f"Finish the interrupted rollout at {primary} before replacing it"
                )
            record = None
    fresh = record is None
    if record is None:
        record = {
            "format": RECEIPT_FORMAT,
            "stage": "infer",
            "id": uuid4().hex,
            "state": "running",
            "settings": settings,
            "seed": request.run.reproducibility.seed,
        }
    work = InferenceWorkspace(directory, record, project, previous)
    work.fresh = fresh
    work.previous_outputs = previous_outputs
    if previous_outputs:
        record["owned"] = sorted({project.name(path) for path in previous_outputs})
    decision = Decision(
        "run " + request.task, reason or "interrupted execution", warnings=warnings
    )
    if record["state"] in {"complete", "ready"}:
        missing = work.missing_outputs()
        outputs = record["outputs"]
        if record["state"] == "ready":
            missing = list(
                dict.fromkeys(
                    [
                        *missing,
                        *(
                            project.path(n)
                            for n, e in outputs.items()
                            if e.get("pending")
                        ),
                    ]
                )
            )
        if not missing:
            decision = Decision("skip", warnings=warnings)
        elif all(work.staged(outputs[project.name(path)]) for path in missing):
            for path in missing:
                outputs[project.name(path)]["pending"] = True
            decision = Decision(
                "publish", "restore staged outputs", (brief(missing),), warnings
            )
        elif record["state"] == "complete" and "rollout" in settings["effective"]:
            lost = [
                path for path in missing if not work.staged(outputs[project.name(path)])
            ]
            raise RuntimeError(
                f"Completed rollout lost its recovery copy for: {brief(lost)}"
            )
        else:
            decision = Decision(
                "run " + request.task,
                f"output missing or changed: {brief(missing)}",
                warnings=warnings,
            )
            if "rollout" not in settings["effective"]:
                work.repair = set(map(str, missing))
                parts = [outputs[project.name(path)].get("part") for path in missing]
                if all(parts):
                    work.pending_parts = {
                        (Path(model).stem, part) for model, part in parts
                    }
    reset = _read(work.work / "operations" / "reset.json")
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
def inference_workspace(
    request,
    *,
    authored,
    skip_metadata,
    preview=False,
    config_path=None,
    config_files=(),
    replace=False,
    lineage=None,
):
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
    project = ProjectFiles(request.run.project_root)
    settings = _settings(request, authored, project, skip_metadata)
    receipt = directory / "run.json"
    record = current_receipt(project.root, receipt, "infer", recover=not preview)
    finished = _finished_outputs(request, project, record) if config_path else []
    replacing = (
        replace
        and config_path
        and (finished or (record and record["state"] == "complete"))
    )
    if preview and lineage:
        lineage.bind(
            project,
            project.require(config_files),
            record,
            destination=primary,
            declared=declared,
        )
        if replacing:
            work = InferenceWorkspace(directory, {}, project)
            decision = Decision("replace", f"prior publication at {primary}")
        else:
            if finished and not (record and record["state"] == "complete"):
                raise _finished_output_error(finished[0])
            work, decision = _plan_inference(
                request, primary, directory, settings, project, record
            )
        if "bindings" in work.record:
            inputs = observed_inputs(project, work.record)
        else:
            from sequifier.config.infer_config import _resolve_inference_request

            config = _resolve_inference_request(request, skip_metadata, config_path)
            inputs = bind_inference_inputs(config, preview_workspace=work)
        decision = lineage.check(inputs, decision)
        lineage.show(
            decision,
            "Use --replace to rerun inference with existing outputs."
            if finished and not (work.repair or decision.action == "publish")
            else "",
        )
        yield None
        return
    if replacing:
        if preview:
            print(
                f"Would replace outputs owned by {config_path} and run inference, preserving checkpoint history."
            )
            yield None
            return
        from sequifier.purge import purge

        purge(config_path, project_root=request.run.project_root, replacement=True)
        for path in finished:
            if path.is_file():
                raise FinishedOutputExistsError(
                    f"Finished inference output still exists at {path} after "
                    f"purging outputs owned by {config_path}."
                )
    with (
        nullcontext()
        if preview
        else capture_outputs(
            project.root, config_path, [directory], lock=destination_lock(primary)
        )
    ):
        if not preview:
            record = current_receipt(
                project.root, receipt, "infer", recover=not preview
            )
            finished = (
                _finished_outputs(request, project, record) if config_path else []
            )
        if finished and (
            not record
            or record["state"] != "complete"
            or config_path is None
            or project.name(Path(config_path).absolute()) not in record["config_files"]
            or any(project.name(path) not in record["outputs"] for path in finished)
        ):
            raise _finished_output_error(finished[0])
        work, decision = _plan_inference(
            request, primary, directory, settings, project, record
        )
        if finished:
            if not (work.repair or decision.action == "publish"):
                if decision.action == "skip" and not preview:
                    work.clean_staging()
                raise _finished_output_error(finished[0])
            # Existing peers can stay in place while missing files are repaired.
            for path in finished:
                if str(path) in work.repair or work.record["outputs"][
                    project.name(path)
                ].get("pending"):
                    raise _finished_output_error(path)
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
        decision.show("infer")
        if decision.action in {"skip", "publish"}:
            if decision.action == "publish" and not work.publish(primary):
                raise RuntimeError("Missing staged inference output")
            if decision.action == "skip":
                work.clean_staging()
            logger.info(f"Reusing inference at '{primary}'")
            yield None
            return
        if (
            work.fresh
            and settings["effective"]["run"]["reproducibility"]["seed"] == "random"
        ):
            from sequifier.config.naming import resolve_run_seed

            record["seed"] = resolve_run_seed("random")
        if work.fresh:
            record["config_files"] = project.require(config_files)
        token = _active.set(work)
        try:
            yield work
            if work.repair:
                if not work.repair <= work.outputs.keys():
                    raise RuntimeError(
                        "Inference did not restore the requested outputs"
                    )
            outputs = record.setdefault("outputs", {})
            models = {
                Path(p).stem: p for p in settings["effective"]["artifact"]["paths"]
            }
            for path, slot in work.outputs.items():
                staged = work.work / f"output-{slot}"
                part = work.parts.get(path)
                outputs[project.name(path)] = {
                    "slot": slot,
                    "owned": project.name(path) in outputs
                    or Path(path) in work.previous_outputs,
                    "pending": True,
                    "part": [models[part[0]], part[1]] if part else None,
                    "staged": project.inventory([staged])[project.name(staged)],
                }
            record["state"] = "ready"
            if differences(
                work.starting_inputs, observed_inputs(project, record), strict=True
            ):
                raise ValueError("Inference inputs changed during execution")
            work.save()
            if not work.publish(primary):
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
    if work.repair and path not in work.repair:
        # Sampling may need earlier batches to advance its RNG, but only missing
        # publications receive new observations.
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(dir=work.work) as scratch:
            yield str(Path(scratch) / Path(path).name)
        return
    index = (
        work.record["outputs"][work.project.name(path)]["slot"]
        if work.repair
        else next(work.slots)
    )
    name = f"output-{index}"
    if path in work.outputs:
        raise ValueError(f"Multiple inference outputs target {path}")
    work.outputs[path] = index
    try:
        with atomic_path(work.work / name, durable=True) as temporary:
            yield str(temporary)
    except BaseException:
        del work.outputs[path]
        raise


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
        or (
            config.task != "policy"
            and (config.infer_with_dropout or config.sample_from_distribution_columns)
        )
    ):
        return True
    if part is None:
        return any(name == model for name, _ in work.pending_parts)
    return (model, part) in work.pending_parts


def rollout_journal():
    work = _active.get()
    if work is not None:
        from sequifier.rollout.inference_journal import InferenceJournal

        return InferenceJournal(work.work / "operations", work.record["id"])
    return None


def bind_inference_inputs(config, *, preview_workspace=None):
    work = preview_workspace or _active.get()
    if work is not None:
        if not work.repair:
            work.record["resolved"] = portable_settings(
                config.model_dump(mode="json"), work.project
            )
        inputs = config.input_paths()
        for paths in (config.image_paths, config.preconditioning_image_paths):
            inputs.extend(
                normalize_path(p, config.project_root) for p in (paths or {}).values()
            )
        for model in getattr(config, "_models", ()):
            inputs.extend(model.external_files)
        if model := getattr(config, "_model", None):
            inputs.extend(model.external_files)
        metadata = getattr(config, "dataset_metadata", None)
        if indexed := getattr(config, "_indexed_view", None):
            metadata = indexed.metadata()
            if not work.repair:
                work.record["view"] = work.project.name(indexed.path)
            checked = {str(p) for p in indexed.dependencies() if p != indexed.path}
            inputs = [p for p in inputs if str(p) not in checked]
        if metadata:
            media_root = (
                str(indexed.root)
                if indexed and not config.image_paths
                else config.project_root
            )
            index_root = str(indexed.root) if indexed else config.project_root
            for name, source in metadata.image_sources.items():
                if path := (config.image_paths or {}).get(name, source.path):
                    inputs.append(normalize_path(path, media_root))
                inputs.extend(
                    normalize_path(p, index_root)
                    for p in (
                        source.time_index_path,
                        *source.video_index_paths.values(),
                    )
                    if p
                )
            if prefix := metadata.preconditioning_image:
                prefix_root = (
                    str(indexed.root)
                    if indexed and not config.preconditioning_image_paths
                    else config.project_root
                )
                inputs.extend(
                    normalize_path(p, prefix_root)
                    for p in (
                        config.preconditioning_image_paths or prefix.paths or {}
                    ).values()
                )
        if config.training_config_path:
            from sequifier.config.composition import load_composed_yaml_config

            load_composed_yaml_config(config.training_config_path, input_paths=inputs)
        source = (
            Path(normalize_path(config.data_path, config.project_root)).absolute()
            if config.data_path
            else None
        )
        if source is not None and config._sequence_dependencies:
            if not work.repair:
                work.record["sequence_manifest"] = work.project.name(source)
            members = set(config._sequence_dependencies) - {str(source)}
            inputs = [p for p in inputs if str(p) not in members]
        folders = {}
        for path in map(Path, inputs):
            if not path.is_dir():
                continue
            if path.absolute() == source:
                if indexed:
                    continue
                selection = {
                    "reader": "raw" if config.input_layout == "raw" else "prepared",
                    "format": config.read_format,
                }
                if config.static_data_path:
                    selection["static"] = work.project.name(config.static_data_path)
            else:
                selection = {"reader": "media"}
            folders[work.project.name(path.absolute())] = selection
        if not work.repair:
            work.record["folders"] = folders
        if preview_workspace is not None:
            return observed_inputs(
                work.project,
                {**work.record, "bindings": [work.project.name(p) for p in inputs]},
            )
        work.begin(inputs)


def probability_table(columns, probabilities):
    """Build the public class-probability table in decision and decoder order."""
    import polars as pl

    schema = [(str(label), pl.Float64) for label in columns]
    return pl.DataFrame(probabilities, schema=schema, orient="row")


def needs_output(path):
    work = _active.get()
    return work is None or not work.repair or str(_entry(path)) in work.repair


@contextmanager
def inference_table_writer(path, write_format):
    """Append frames to a staged output, publishing only on successful close."""
    import pyarrow.parquet as pq

    if not needs_output(path):
        yield None
        return
    destination = inference_output(path) if _active.get() else atomic_path(path)
    with destination as staged, ExitStack() as stack:
        if write_format == "csv":
            stream = stack.enter_context(open(staged, "wb"))

            def append(frame):
                frame.write_csv(stream, include_header=stream.tell() == 0)
        else:
            writer = None

            def append(frame):
                nonlocal writer
                table = frame.to_arrow()
                if writer is None:
                    writer = stack.enter_context(
                        pq.ParquetWriter(staged, table.schema, compression="zstd")
                    )
                writer.write_table(table)

        yield append


def write_inference_data(data, path, write_format):
    from sequifier.helpers import write_data

    if not needs_output(path):
        return
    with inference_output(path) as destination:
        write_data(data, destination, write_format)
