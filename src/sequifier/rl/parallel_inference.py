"""Offline policy batches scored in order by persistent per-device actors."""

from functools import partial
from operator import itemgetter

from sequifier.config.inference_common import ResolvedInferenceModel
from sequifier.helpers import configure_determinism
from sequifier.io.preprocess_pool import ordered_slot_results

_policy = None


def _load_slot(path, interface, device, seed, strict, storage):
    from sequifier.rl.inference import load_inference_policy

    global _policy
    configure_determinism(seed, strict)
    model = ResolvedInferenceModel.load(path, interface_name=interface, task="policy")
    assert model.execution is not None
    model.execution.interface_storage[interface] = storage
    _policy = load_inference_policy(model, device)


def _score(job, deterministic, probabilities):
    from sequifier.rl.inference import score_policy_batch

    index, batch = job
    return index, score_policy_batch(_policy, batch, deterministic, probabilities)


def parallel_prediction_batches(config, batches):
    """Score bounded batches on their original device slots, including during repair."""
    devices = config.run.execution.parallel.devices
    model = config._model
    slots = [
        (
            model.path,
            model.interface_name,
            device,
            config.seed,
            config.enforce_determinism,
            model.execution.interface_storage[model.interface_name],
        )
        for device in devices
    ]
    score = partial(
        _score,
        deterministic=config.action_selection == "deterministic",
        probabilities=config.output_probabilities,
    )
    yield from ordered_slot_results(
        _load_slot, slots, score, batches, job_index=itemgetter(0)
    )
