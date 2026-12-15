"""Seed values reused when advancing a temporal generation window."""

import torch
from torch import Tensor

from sequifier.io.image_feature_cache import IMAGE_CACHE_PREFIX
from sequifier.io.tensors import gather_tensor

HISTORY_MEMORY = "__observed_history"
GROUP_DRAWS = "__group_draws"
GROUP_CHOICES = "__group_choices"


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
        mask_key = f"__image_mask:{name}"
        if key != name:
            observed = valid & metadata[mask_key].any(dim=-1)[rows]
        last = positions.masked_fill(~observed, -1).amax(dim=1).clamp_min(0)
        value = gather_tensor(features[key], (rows, last)).unsqueeze(1)
        if origins is not None and key == name:
            if not value.is_floating_point():
                value = value.long()
            value = value.masked_fill(~observed.any(dim=1, keepdim=True), 0)
        values[key] = value
        if key != name:
            masks[mask_key] = (
                metadata[mask_key][rows, last] & observed.any(dim=1, keepdim=True)
            ).unsqueeze(1)
            cache_key = IMAGE_CACHE_PREFIX + name
            if cache_key in metadata:
                masks[cache_key] = metadata[cache_key][rows, last].unsqueeze(1)
    return values, masks
