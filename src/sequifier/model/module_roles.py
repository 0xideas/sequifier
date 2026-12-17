"""Structural module roles shared by initialization and parameter selection."""

from torch import nn

from sequifier.model.decoders import (
    AutoregressiveTransformerDecoderBranch,
    HashTargetHead,
    TargetDecoderBranch,
    TargetDecoding,
)
from sequifier.model.images import ImageFeatureIngestion
from sequifier.model.ingestions import IngestionOutputProjection

_POSITION_MODULES = {
    "pos_encoder",
    "position_embedding",
    "global_position_encoder",
    "axis_embedding_layers",
}
_INGESTION_PROJECTION_MODULES = {
    "output_projection_layer",
    "input_projection",
    "concat_projection",
    "branch_projections",
}


def decoder_modules(model: nn.Module):
    for module in model.modules():
        if isinstance(
            module,
            (
                TargetDecoding,
                TargetDecoderBranch,
                AutoregressiveTransformerDecoderBranch,
            ),
        ):
            yield module


def position_embedding_ids(model: nn.Module) -> set[int]:
    positions = {
        id(module)
        for name, module in model.named_modules(remove_duplicate=False)
        if isinstance(module, nn.Embedding)
        and _POSITION_MODULES.intersection(name.split("."))
    }
    # "position" can also be the name of an ordinary categorical feature.
    positions.update(
        id(module.position)
        for module in model.modules()
        if isinstance(module, ImageFeatureIngestion) and module.position is not None
    )
    return positions


def ingestion_projection_ids(model: nn.Module) -> set[int]:
    return {
        id(module)
        for name, module in model.named_modules(remove_duplicate=False)
        if isinstance(module, nn.Linear)
        and (
            isinstance(module, IngestionOutputProjection)
            or _INGESTION_PROJECTION_MODULES.intersection(name.split("."))
        )
    }


def decoder_output_ids(decoder: nn.Module | None) -> set[int]:
    if decoder is None:
        return set()
    ids = {
        id(output)
        for branch in decoder.modules()
        if isinstance(
            branch, (TargetDecoderBranch, AutoregressiveTransformerDecoderBranch)
        )
        for output in branch.output_layers.values()
        if isinstance(output, nn.Linear)
    }
    ids.update(
        id(layer)
        for head in decoder.modules()
        if isinstance(head, HashTargetHead)
        for layer in head.layers
    )
    return ids
