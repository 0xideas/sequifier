"""Bounded differentiable scores for causal action sequences."""

import torch

from sequifier.io.actions import action_batch
from sequifier.io.policy_window import PolicyWindowView
from sequifier.rl.window_storage import device_batch


def sequence_batches(actor, episode, start, end, chunk_size, *, rounds=None):
    """Yield bounded input chunks, including aligned padding rounds for distributed scoring."""
    actor.eval()
    view = PolicyWindowView(actor.config)
    returns = None
    if view.config.return_conditioned:
        from sequifier.io.episode_features import return_labels

        length = episode.return_length(view.config.returns.finite_horizon)
        if length is None:
            raise ValueError("conditioned likelihood requires a known reward tail")
        returns = return_labels(episode, length, view.config.returns.gamma)
    chunks = (end - start + chunk_size - 1) // chunk_size
    for slot in range(chunks if rounds is None else rounds):
        offset = start + (slot if slot < chunks else 0) * chunk_size
        positions = range(offset, min(offset + chunk_size, end))
        with device_batch(
            view.batch(view.episode_rows(episode, t, returns) for t in positions),
            actor.device,
        ) as inputs:
            actions = action_batch(
                [episode.decision(t).action for t in positions],
                actor.config,
                device=actor.device,
                encoded=False,
                omit_missing=True,
            )
            yield inputs, actions, slot < chunks


def score_chunk(actor, inputs, actions, active):
    if actor.role_call is None:
        scores = actor.distribution(inputs).action_log_probs(actions)
    else:
        scores = actor.role_call(inputs, actions, per_field=True)
    # MPS lacks float64. Real-valued replay already runs on CPU there.
    if scores.device.type == "mps":
        scores = scores.cpu()
    scores = scores.double()
    if not torch.isfinite(scores).all():
        raise ValueError("non-finite sequence action log likelihood")
    return scores if active else scores * 0
