"""One spawned inference process per configured device slot, with parent-owned publication."""

import shutil
import tempfile
from functools import partial
from itertools import chain
from pathlib import Path
from uuid import uuid4

from sequifier.io.inference_workspace import (
    InferenceWorkspace,
    _active,
    inference_output,
    note_output_part,
    table_members,
)
from sequifier.io.preprocess_pool import ordered_worker_results
from sequifier.planning.artifacts import ProjectFiles


def assignments(models, devices, sharded):
    """Prefer separate models, then partition each model's independent input parts."""
    count = len(devices) if sharded else min(len(devices), len(models))
    for slot in range(count):
        jobs = []
        if count <= len(models):
            jobs.extend((model, (0, 1)) for model in models[slot::count])
        else:
            width = len(range(slot % len(models), count, len(models)))
            jobs.append((models[slot % len(models)], (slot // len(models), width)))
        yield devices[slot], jobs


def _run_slot(slot, *, config, limits, directory, repair, pending):
    device, jobs = slot
    from sequifier.config.inference_common import ResolvedInferenceModel
    from sequifier.infer import _seed_inference, infer_worker
    from sequifier.rl.collection import stream_seed

    config.run.execution.parallel = None
    config.run.execution.device = device
    original_seed = config.seed
    result = []
    work = InferenceWorkspace(
        Path(directory), {"id": uuid4().hex}, ProjectFiles(config.project_root)
    )
    work.work.mkdir()
    work.pending_parts = pending
    token = _active.set(work)
    try:
        for path, partition in jobs:
            model = ResolvedInferenceModel.load(
                path, interface_name=config.model_interface, task=config.task
            )
            config._models = [model]
            config.run.reproducibility.seed = stream_seed(
                original_seed, Path(path).stem, partition[0]
            ) % (2**32)
            _seed_inference(config)
            infer_worker(config, limits, partition=partition)
        for path, index in work.outputs.items():
            if not repair or path in repair:
                result.append((path, work.work / f"output-{index}", work.parts[path]))
        return result
    finally:
        _active.reset(token)


def run_parallel_inference(config, limits):
    devices = config.run.execution.parallel.devices
    models = [m.path for m in config._models]
    if len({Path(p).stem for p in models}) != len(models):
        raise ValueError("parallel inference requires distinct model output names")
    if (
        config.output_path
        and config.output_probabilities
        and config._indexed_view is None
        and Path(config.data_path).is_dir()
    ):
        from sequifier.infer import validate_probability_destinations

        validate_probability_destinations(
            config,
            Path(models[0]).stem,
            config.target_column_types,
            len(table_members(config.data_path, config.read_format)),
        )
    sharded = config._indexed_view is not None or Path(config.data_path).is_dir()
    slots = list(assignments(models, devices, sharded))
    child_config = config.model_copy()
    child_config._models = ()
    child_config._image_store = None
    parent = _active.get()
    with tempfile.TemporaryDirectory(dir=parent.work if parent else None) as directory:
        worker = partial(
            _run_slot,
            config=child_config,
            limits=limits,
            directory=directory,
            repair=parent.repair if parent else (),
            pending=parent.pending_parts if parent else None,
        )
        outputs = sorted(
            chain.from_iterable(ordered_worker_results(len(slots), worker, slots))
        )
        if len({name for name, _, _ in outputs}) != len(outputs):
            raise ValueError("Multiple inference workers targeted the same output")
        for path, source, (model, part) in outputs:
            note_output_part(path, model, part)
            with inference_output(path) as destination:
                shutil.move(source, destination)
