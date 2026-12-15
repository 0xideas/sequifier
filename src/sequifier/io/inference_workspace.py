"""Destination-scoped execution and publication for the inference command."""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path

from sequifier.helpers import normalize_path
from sequifier.io.atomic import atomic_path
from sequifier.io.output_paths import (
    require_directory_destinations,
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
    settings_snapshot,
)
from sequifier.planning.catalog import current_receipt, input_changes, publish
from sequifier.planning.ownership import (
    capture_outputs,
    output_directory,
    publication_workspace,
    published,
)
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
        output.write_format if output else "csv",
        "embeddings" if request.task == "embedding" else "predictions",
        Path(request.artifact.paths[0]).stem,
        0,
        output_path=path,
        inference_name=request.run.inference_name,
    )
    return destination


def _finished_output_error(path):
    return FinishedOutputExistsError(
        f"Finished inference output already exists at {path}. "
        "Use --replace to replace this inference result."
    )


def table_members(directory, extension):
    return sorted(p for p in Path(directory).glob(f"*.{extension}") if p.is_file())


def observed_inputs(project, record):
    paths = list(record["bindings"])
    if manifest := record.get("sequence_manifest"):
        from sequifier.trajectory.manifest import sequence_files

        paths.extend(
            sequence_files(
                project.path(manifest["path"]),
                include_static=manifest["include_static"],
            )
        )
    if view := record.get("view"):
        from sequifier.io.indexed_sequences import IndexedView

        selected = IndexedView.load(project.path(view))
        paths.extend(selected.dependencies())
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
    """One attempt's private staging area. Only complete results are published."""

    def __init__(self, directory, record, project):
        self.work = directory
        self.project = project
        self.record = record
        self.table_sets: dict[Path, Path] = {}
        self.outputs: dict[Path, Path] = {}
        self.decision: Decision | None = None

    def begin(self, inputs):
        self.record["bindings"] = sorted(
            {self.project.name(Path(p).absolute()) for p in inputs}
        )
        self.record["inputs"] = observed_inputs(self.project, self.record)

    def stage_table_sets(self, directories):
        for root in directories:
            staged = self.work / "tables"
            staged.mkdir()
            self.table_sets[root] = staged

    def staged_path(self, path):
        if self.table_sets:
            for root, staged in self.table_sets.items():
                if path.is_relative_to(root):
                    destination = staged / path.relative_to(root)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    return destination
            raise ValueError(
                f"Inference output is outside its result directory: {path}"
            )
        return self.work / f"output-{len(self.outputs)}"

    def publish_tables(self, replace):
        from sequifier.io.atomic import publish_directory

        for root, staged in self.table_sets.items():
            publish_directory(staged, root, replace=replace)

    def publish_rollout(self, primary, previous, replace):
        """Install the new immutable members, then switch the public manifest."""
        root = primary.with_name(primary.name + ".parts")
        manifest = self.outputs[primary]
        members = {p: source for p, source in self.outputs.items() if p != primary}
        for path in members:
            if not path.is_relative_to(root) or path.exists():
                raise FileExistsError(f"Expected a fresh rollout member: {path}")
        installed = []
        try:
            for path, staged in members.items():
                output_directory(path.parent)
                staged.rename(path)
                installed.append(path)
            if replace:
                manifest.replace(primary)
            else:
                primary.hardlink_to(manifest)
        except BaseException:
            _remove_rollout_members(installed, root)
            raise
        published([primary, *members])
        if previous:
            obsolete = {
                self.project.path(name) for name in previous["outputs"]
            } - members.keys()
            _remove_rollout_members(
                (p for p in obsolete if p.is_relative_to(root)), root
            )


def _remove_rollout_members(paths, root):
    for path in paths:
        path.unlink(missing_ok=True)
        directory = path.parent
        while directory.is_relative_to(root) and directory.is_dir():
            if any(directory.iterdir()):
                break
            directory.rmdir()
            directory = directory.parent


_active: ContextVar[InferenceWorkspace | None] = ContextVar(
    "inference_workspace", default=None
)


def _settings(request, authored, project):
    effective = request.effective_request()
    if authored.get("run", {}).get("reproducibility", {}).get("seed") == "random":
        effective["run"]["reproducibility"]["seed"] = "random"
    return settings_snapshot(
        portable_settings(authored, project), portable_settings(effective, project)
    )


def _validate_replacement(paths, previous, project, config_path):
    owned = previous["destinations"] if previous else ()
    if (
        config_path
        and previous
        and project.name(Path(config_path).absolute()) not in previous["config_files"]
    ):
        owned = ()
    for path in paths:
        if project.name(path) not in owned:
            raise FinishedOutputExistsError(
                f"Inference replacement would overwrite an unowned output: {path}"
            )


@contextmanager
def inference_workspace(
    request,
    *,
    authored,
    preview=False,
    config_path=None,
    config_files=(),
    replace=False,
    lineage=None,
    resolved_seed=None,
):
    """Stage one invocation. A table directory or rollout manifest commits its result."""
    primary = _entry(_primary(request))
    rollout = getattr(request, "rollout", None)
    manifest = primary if rollout else None
    directories = [] if rollout else [primary.parent]
    declared = [
        *request.artifact.paths,
        request.input.path,
        request.input.static_data_path,
    ]
    project = ProjectFiles(request.run.project_root)
    targets = [manifest] if manifest else directories
    for dest in targets:
        validate_inference_destination(
            dest,
            [
                normalize_path(path, request.run.project_root)
                for path in declared
                if path
            ],
            label="inference output",
        )
    if directories:
        require_directory_destinations(directories)
    key = _control(primary if manifest else directories[0]) / "run.json"
    previous = current_receipt(project.root, key, "infer")
    existing = [path for path in targets if path.exists()]
    settings = _settings(request, authored, project)
    reason = "no previous execution"
    warnings = ()
    if previous and preview:
        from sequifier.config.command_ownership import bind_request_seed
        from sequifier.config.inference_request import REQUESTS

        def replay(values):
            values = {
                **values,
                "run": {**values["run"], "project_root": str(project.root)},
            }
            parsed = REQUESTS.validate_python(
                bind_request_seed(values, previous["seed"])
            )
            return _settings(parsed, values, project)["effective"]

        reason, warnings = compare_settings(previous["settings"], settings, replay)
        if not reason:
            changes = input_changes(
                project, previous["inputs"], observed_inputs(project, previous)
            )
            if changes:
                reason = f"input changed: {brief(changes)}"
        reason = reason or "explicit inference invocation"
    decision = Decision("run " + request.task, reason, warnings=warnings)
    if replace and existing:
        decision = Decision(
            "replace", f"replace outputs owned by {config_path} and run inference"
        )
    record = {
        "format": RECEIPT_FORMAT,
        "stage": "infer",
        "settings": settings,
        "inputs": {},
        "bindings": [],
        "destinations": [project.name(path) for path in targets],
        "seed": request.run.reproducibility.seed,
        "config_files": project.require(
            config_files or ([config_path] if config_path else [])
        ),
    }
    if resolved_seed is not None:
        record["seed"] = resolved_seed
    elif (
        not preview
        and settings["effective"]["run"]["reproducibility"]["seed"] == "random"
    ):
        from sequifier.config.naming import resolve_run_seed

        record["seed"] = resolve_run_seed("random")
    if preview and lineage:
        lineage.bind(
            project,
            record["config_files"],
            previous,
            destination=primary,
            declared=declared,
        )
        if (
            previous
            and existing
            and not replace
            and reason == "explicit inference invocation"
        ):
            decision = Decision("skip", warnings=warnings)
        if previous and "bindings" in previous:
            inputs = observed_inputs(project, previous)
        else:
            from sequifier.config.infer_config import _resolve_inference_request

            config = _resolve_inference_request(request, config_path)
            inputs = bind_inference_inputs(
                config, preview_workspace=InferenceWorkspace(None, record, project)
            )
        lineage.show(
            lineage.check(inputs, decision),
            "Use --replace to rerun inference with existing outputs."
            if existing
            else "",
        )
        yield None
        return
    if existing and not replace:
        raise _finished_output_error(existing[0])
    _validate_replacement(existing, previous, project, config_path)
    if preview:
        if replace and existing:
            decision.show("infer")
            yield None
            return
        work = InferenceWorkspace(None, record, project)
        work.decision = decision
        yield work
        return
    decision.show("infer")
    parent = primary.parent if manifest else directories[0].parent
    with capture_outputs(project.root, config_path, targets):
        output_directory(parent)
        with publication_workspace(targets[0], ".inference") as scratch:
            work = InferenceWorkspace(scratch, record, project)
            work.stage_table_sets(directories)
            token = _active.set(work)
            try:
                yield work
                for dest in targets:
                    validate_inference_destination(
                        dest,
                        [project.path(p) for p in record["inputs"]],
                        label="inference output",
                    )
                current = [path for path in targets if path.exists()]
                if current and not replace:
                    raise _finished_output_error(current[0])
                _validate_replacement(current, previous, project, config_path)
                if manifest:
                    work.publish_rollout(manifest, previous, replace)
                else:
                    work.publish_tables(replace)
                record["outputs"] = project.inventory(work.outputs)
                publish(project.root, key, primary, record)
            finally:
                _active.reset(token)


def publish_inference(worker):
    """Calls using a resolved request replace their previous complete result."""

    @wraps(worker)
    def execute(config):
        publication = getattr(config, "_publication", None)
        if _active.get() is not None or not publication:
            return worker(config)
        with inference_workspace(
            **publication, replace=True, resolved_seed=config.seed
        ):
            bind_inference_inputs(config)
            return worker(config)

    return execute


@contextmanager
def inference_output(path):
    work = _active.get()
    if work is None:
        with atomic_path(path) as staged:
            yield str(staged)
        return
    path = _entry(path)
    if path in work.outputs:
        raise ValueError(f"Multiple inference outputs target {path}")
    staged = work.staged_path(path)
    work.outputs[path] = staged
    yield str(staged)


def bind_inference_inputs(config, *, preview_workspace=None):
    work = preview_workspace or _active.get()
    if work is not None:
        work.record["resolved"] = portable_settings(
            config.model_dump(mode="json"), work.project
        )
        inputs = config.input_paths()
        for paths in (config.image_paths, config.preconditioning_image_paths):
            inputs.extend(
                normalize_path(p, config.project_root) for p in (paths or {}).values()
            )
        if model := getattr(config, "_model", None):
            inputs.extend(model.external_files)
        metadata = getattr(config, "dataset_metadata", None)
        if indexed := getattr(config, "_indexed_view", None):
            metadata = indexed.metadata()
            work.record["view"] = work.project.name(indexed.path)
            bound = {str(p) for p in [indexed.path, *indexed.dependencies()]}
            inputs = [p for p in inputs if str(p) not in bound]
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
            from sequifier.io.prepare_inference import prediction_static_fields

            work.record["sequence_manifest"] = {
                "path": work.project.name(source),
                "include_static": not config.static_data_path
                and bool(prediction_static_fields(config, metadata, recorded=True)),
            }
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


@contextmanager
def _parquet_writer(path):
    import pyarrow.parquet as pq

    with ExitStack() as stack:
        writer = None

        def append(frame):
            nonlocal writer
            table = frame.to_arrow()
            if writer is None:
                writer = stack.enter_context(
                    pq.ParquetWriter(path, table.schema, compression="zstd")
                )
            writer.write_table(table)

        yield append


@contextmanager
def inference_table_writer(path, write_format):
    """Append frames to a staged output, publishing only on successful close."""
    with inference_output(path) as staged:
        if write_format == "csv":
            with open(staged, "wb") as stream:

                def append(frame):
                    frame.write_csv(stream, include_header=stream.tell() == 0)

                yield append
        else:
            with _parquet_writer(staged) as append:
                yield append


def _redundant_window_columns(rows):
    """Choose one minimal key across all parts, preferring the stored window ID."""
    import polars as pl

    base = ["sequenceId", "itemPosition"]
    candidates = [[], ["subsequenceId"]]
    if "windowStartOffset" in rows.collect_schema():
        candidates.extend(
            [["windowStartOffset"], ["subsequenceId", "windowStartOffset"]]
        )

    # The first key with as many distinct values as the full key loses no identity.
    counts = (
        rows.select(
            pl.struct(base + extra).n_unique().alias(str(index))
            for index, extra in enumerate(candidates)
        )
        .collect(engine="streaming")
        .row(0)
    )
    keep = candidates[counts.index(counts[-1])]
    return set(candidates[-1]).difference(keep)


@contextmanager
def prediction_table_writers(write_format):
    """Stage only potentially overlapping windows until the last part is known."""
    from shutil import move
    from tempfile import TemporaryDirectory

    import polars as pl
    import pyarrow.parquet as pq

    parts = {}
    directory = None
    with ExitStack() as stack:

        def open_part(path, frame):
            nonlocal directory
            if "subsequenceId" not in frame.columns:
                return inference_table_writer(path, write_format)
            if directory is None:
                work = _active.get()
                directory = stack.enter_context(
                    TemporaryDirectory(dir=work.work if work else None)
                )
            parts[path] = Path(directory) / f"{len(parts)}.parquet"
            return _parquet_writer(parts[path])

        yield open_part
        if not parts:
            return

        drop = _redundant_window_columns(pl.scan_parquet(list(parts.values())))
        for path, staged in parts.items():
            if write_format == "parquet" and not drop:
                with inference_output(path) as output:
                    move(staged, output)
                continue
            with (
                pq.ParquetFile(staged) as source,
                inference_table_writer(path, write_format) as append,
            ):
                columns = [c for c in source.schema_arrow.names if c not in drop]
                for batch in source.iter_batches(columns=columns):
                    append(pl.from_arrow(batch))
