"""Prediction feedback and seed values for generation."""

import torch
from torch import Tensor

from sequifier.io.image_feature_cache import IMAGE_CACHE_PREFIX
from sequifier.io.tensors import gather_tensor
from sequifier.special_tokens import SPECIAL_TOKEN_IDS

HISTORY_MEMORY = "__observed_history"
GROUP_DRAWS = "__group_draws"
GROUP_CHOICES = "__group_choices"


def feedback_value(value: Tensor, link: str | None) -> Tensor:
    """Convert a model score to the units of its teacher, retaining gradients."""
    if link is None:
        return value
    if value.dtype in (torch.float16, torch.bfloat16):
        value = value.float()
    if link == "log":
        return value.exp()
    if link == "logit":
        return value.sigmoid()
    if link == "signed_logit":
        # E[Y] for Y in {-1, +1} is 2 * sigmoid(score) - 1.
        return torch.tanh(value * 0.5)
    raise ValueError(f"Unknown prediction link {link!r}")


def held_seed_values(
    names: tuple[str, ...],
    features: dict[str, Tensor],
    metadata: dict[str, Tensor],
    *,
    origins: tuple[Tensor, Tensor] | None = None,
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    values, masks = {}, {}
    if not names:
        return values, masks
    valid = metadata["attention_valid_mask"]
    positions = torch.arange(valid.size(1), device=valid.device)
    if origins is None:
        rows = torch.arange(valid.size(0), device=valid.device)
    else:
        rows, steps = origins
        valid = valid.index_select(0, rows) & (positions <= steps[:, None])
    for name in names:
        key = name if name in features else f"__image:{name}"
        observed = valid
        if key == name:
            mask_key = f"input_observation_mask:{name}"
            hidden = metadata.get(mask_key)
            if hidden is not None:
                observed = valid & ~hidden[rows]
        else:
            mask_key = f"__image_mask:{name}"
            observed = valid & metadata[mask_key].any(dim=-1)[rows]
        last = positions.masked_fill(~observed, -1).amax(dim=1)
        missing = last[:, None] < 0
        last = last.clamp_min(0)
        value = gather_tensor(features[key], (rows, last)).unsqueeze(1)
        if key == name and (origins is not None or mask_key in metadata):
            if value.is_floating_point():
                value = value.masked_fill(missing, 0)
            else:
                # Masked categorical observations retain the mask token. An
                # origin that contains only padding has no physical item yet.
                fill = valid.any(dim=1, keepdim=True).long() * SPECIAL_TOKEN_IDS.mask
                value = torch.where(missing, fill, value.long()).to(value.dtype)
            if mask_key in metadata:
                masks[mask_key] = missing
        values[key] = value
        if key != name:
            masks[mask_key] = (metadata[mask_key][rows, last] & ~missing).unsqueeze(1)
            cache_key = IMAGE_CACHE_PREFIX + name
            if cache_key in metadata:
                masks[cache_key] = metadata[cache_key][rows, last].unsqueeze(1)
    return values, masks
