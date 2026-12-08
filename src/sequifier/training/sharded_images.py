"""Gradient participation for sparsely evaluated FSDP image encoders."""

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor, nn

from sequifier.model.images import ImageEncoder


@dataclass
class _FrameUse:
    # Local during this forward, global by the time backward reads it.
    encoded: bool = False
    skipped: bool = False


class _EmptyFrames(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, use, *parameters):
        ctx.use = use
        # FSDP can release the full weights as soon as the forward finishes.
        ctx.specs = [(p.shape, p.dtype, p.device) for p in parameters]
        return features

    @staticmethod
    def backward(ctx, *grad_outputs):
        if not ctx.use.encoded:
            return (None,) * (2 + len(ctx.specs))
        (feature_grad,) = grad_outputs
        zero = feature_grad.new_zeros(())
        zeros = (
            zero.to(device=device, dtype=dtype).expand(shape)
            for shape, dtype, device in ctx.specs
        )
        return None, None, *zeros


def align_image_gradients(
    network: nn.Module, group: dist.ProcessGroup, device: torch.device
) -> None:
    """Match image gradients across ranks while preserving globally absent grads."""
    encoders = [
        module
        for module in network.modules()
        if isinstance(module, ImageEncoder)
        and any(p.requires_grad for p in module.parameters())
    ]
    if not encoders:
        return

    uses: dict[ImageEncoder, _FrameUse] = {}

    # Keep the mutable decision outside compiled graphs: it is resolved after
    # the encoder returns, and the same compiled forward can see different masks.
    @torch.compiler.disable
    def begin_forward(module, args):
        uses.clear()
        if torch.is_grad_enabled():
            # Each outstanding forward keeps its own decisions through backward.
            uses.update((encoder, _FrameUse()) for encoder in encoders)

    @torch.compiler.disable
    def observe_frames(encoder: ImageEncoder, args, features: Tensor):
        if not torch.is_grad_enabled() or encoder not in uses:
            return
        use = uses[encoder]
        if features.requires_grad:
            # Valid frames pass through every trainable part of this encoder,
            # including the projection when the frozen backbone is cached.
            use.encoded = True
            return
        use.skipped = True
        trainable = (p for p in encoder.parameters() if p.requires_grad)
        return _EmptyFrames.apply(features, use, *trainable)

    @torch.compiler.disable
    def finish_forward(module, args, output):
        if not uses:
            return
        # Views, cache misses and CNN microbatches may differ between ranks.
        # Match this collective only at the enclosing FSDP forward boundary.
        flags = torch.tensor(
            [use.encoded for use in uses.values()], device=device, dtype=torch.int32
        )
        dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=group)
        if any(use.skipped and not use.encoded for use in uses.values()):
            for use, active in zip(uses.values(), flags.tolist(), strict=True):
                use.encoded = bool(active)
        uses.clear()

    network.register_forward_pre_hook(begin_forward)
    for encoder in encoders:
        encoder.register_forward_hook(observe_frames)
    network.register_forward_hook(finish_forward)
