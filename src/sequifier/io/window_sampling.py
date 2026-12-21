from collections.abc import Sequence

import torch
from torch import Tensor

from sequifier.config.depth_layout import depth_mask_metadata_key
from sequifier.helpers import ModelWindowSamplingPlan
from sequifier.io.batch import SequifierBatch
from sequifier.io.images import ImageStore
from sequifier.io.indexed_sequences import IndexedImageStore
from sequifier.io.pt_payload import StoredTensorBatch


def temporal_columns(config):
    if hasattr(config, "interface"):
        static = set(config.interface.static_target_columns)
    else:
        static = set()
    return list(
        dict.fromkeys(
            config.input_columns
            + [name for name in config.target_columns if name not in static]
        )
    )


def target_valid_from_offsets(
    left_pad_lengths: Tensor,
    start_item_positions: Tensor,
    split_start_item_positions: Tensor,
) -> Tensor:
    """Return the first stored offset whose target belongs to this split."""
    relative_split_starts = split_start_item_positions - start_item_positions
    return torch.maximum(
        left_pad_lengths.to(dtype=torch.int64, device="cpu"),
        relative_split_starts.to(dtype=torch.int64, device="cpu"),
    )


def index_from_coordinates(plan, padding, starts, lows, highs):
    return plan.build_index(
        padding, target_valid_from_offsets(padding, starts, lows), highs - starts
    )


def gather_window_inputs(
    batch: StoredTensorBatch,
    columns: Sequence[str],
    plan: ModelWindowSamplingPlan,
    rows: Tensor,
    offsets: Tensor,
    image_store: ImageStore | IndexedImageStore | None,
    mask_exempt_columns: Sequence[str] = (),
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Gather model inputs and masks for an already selected set of windows."""
    inputs = {
        name: plan.gather(batch.sequences[name], rows, offsets) for name in columns
    }
    metadata = plan.build_masks(batch.left_pad_lengths[rows], offsets)
    starts = batch.start_item_positions[rows, None] + offsets[:, None]
    targets = starts + plan.target_positions
    metadata["target_valid_mask"] &= (
        targets >= batch.split_start_item_positions[rows, None]
    ) & (targets < batch.split_end_item_positions[rows, None])
    visible = metadata["attention_valid_mask"]
    if batch.observation_mask is not None:
        hidden = plan.gather(batch.observation_mask, rows, offsets)
        metadata["observation_mask"] = hidden
        for name in columns:
            if name not in mask_exempt_columns:
                metadata[f"input_observation_mask:{name}"] = hidden
        visible = visible & ~hidden
    if image_store is not None:
        positions = starts + torch.arange(plan.resolved_view.view.context_length)
        images, masks = image_store.gather(batch.sequence_ids[rows], positions, visible)
        inputs.update(images)
        metadata.update(masks)
    for name, mask in batch.depth_valid_masks.items():
        slots = plan.gather(mask, rows, offsets)
        metadata[depth_mask_metadata_key(name)] = slots & visible.unsqueeze(-1)
    return inputs, metadata


def build_window_batch(
    chunk,
    input_columns,
    target_columns,
    indices,
    sample_is_real,
    static_table,
    image_store,
    mask_exempt_columns=(),
    arrival_action_columns=(),
):
    batch = chunk.payload
    plan = chunk.sample_index.plan
    rows, offsets = chunk.sample_index.resolve(indices)
    inputs, metadata = gather_window_inputs(
        batch, input_columns, plan, rows, offsets, image_store, mask_exempt_columns
    )
    static = (
        static_table.lookup(batch.sequence_ids[rows])
        if static_table is not None
        else {}
    )
    inputs.update(
        {name: value for name, value in static.items() if name not in target_columns}
    )
    targets = {
        name: static[name][:, None].expand_as(metadata["target_valid_mask"])
        if name in static
        else plan.gather(batch.sequences[name], rows, offsets, target=True)
        for name in target_columns
    }
    if batch.observation_mask is not None:
        # A hidden measurement still occupies a timestep. Do not mask an
        # independently recorded action or a window's static label with it.
        hidden = plan.gather(batch.observation_mask, rows, offsets, target=True)
        for name in target_columns:
            if name not in static and name not in mask_exempt_columns:
                metadata[f"target_observation_mask:{name}"] = hidden
    if actions := targets.keys() & set(arrival_action_columns):
        # A seeded reset can contain feedback, but no decision produced row zero.
        starts = batch.start_item_positions[rows, None] + offsets[:, None]
        reset = starts + plan.target_positions == 0
        for name in actions:
            metadata[f"target_observation_mask:{name}"] = reset
    if any(value.ndim == 3 for value in targets.values()):
        for name, mask in batch.depth_valid_masks.items():
            metadata[f"target_depth_valid_mask:{name}"] = plan.gather(
                mask, rows, offsets, target=True
            )
    if sample_is_real is not None:
        metadata["sample_valid_mask"] = torch.as_tensor(
            sample_is_real, dtype=torch.bool
        )
    return SequifierBatch(inputs=inputs, targets=targets, metadata=metadata)
