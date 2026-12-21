"""Score bounded input batches on persistent device slots in source order."""

from sequifier.config.inference_common import ResolvedInferenceModel
from sequifier.io.preprocess_pool import ordered_slot_results


def _load_slot(config, path, device, slot):
    from sequifier.infer import Inferer, _torch_column_types, seed_inference
    from sequifier.rl.collection import stream_seed

    global _runtime
    config.run.execution.device = device
    config.run.execution.parallel = None
    config.run.reproducibility.seed = stream_seed(config.seed, path, slot) % (2**32)
    seed_inference(config.seed, config.enforce_determinism)
    model = ResolvedInferenceModel.load(
        path, interface_name=config.model_interface, task=config.task
    )
    _runtime = config, Inferer(config, model), _torch_column_types(config)


def _score(data):
    from sequifier.infer import infer_embedding, infer_generative

    config, inferer, types = _runtime
    score = infer_embedding if config.task == "embedding" else infer_generative
    return score(config, inferer, data, types)


def parallel_results(config, dataset):
    worker = config.model_copy()
    metadata = config.dataset_metadata
    if not metadata.image_sources and metadata.preconditioning_image is None:
        worker._indexed_view = None
    worker._image_store = None
    del worker._model
    slots = [
        (worker, config._model.path, device, index)
        for index, device in enumerate(config.run.execution.parallel.devices)
    ]
    yield from ordered_slot_results(_load_slot, slots, _score, dataset)
