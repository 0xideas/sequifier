"""Expand backbone support windows into output feature representations."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from sequifier.model.dtypes import cast_floating_to_module_dtype
from sequifier.model.encoder_stack import TransformerEncoderStack


class FeatureReadout(nn.Module):
    """Condition learned feature tokens on the same temporal context."""

    def __init__(self, input_dim: int, width: int, targets: list[str]):
        super().__init__()
        self.context = nn.Linear(input_dim, width)
        self.feature_tokens = nn.Embedding(len(targets), width)
        self.target_indices = {name: i for i, name in enumerate(targets)}

    def forward(self, x: Tensor, targets):
        context = self.context(cast_floating_to_module_dtype(x, self.context))
        return {
            name: F.gelu(
                context
                + self.feature_tokens.weight[self.target_indices[name]].to(
                    context.dtype
                )
            )
            for name in targets
        }


class GroupedReadout(nn.Module):
    def __init__(self, input_dim, width, groups):
        super().__init__()
        self.groups = groups
        self.readouts = nn.ModuleDict(
            {
                name: FeatureReadout(input_dim, width, targets)
                for name, targets in groups.items()
            }
        )

    def forward(self, x, targets):
        result = {}
        for group, members in self.groups.items():
            selected = [target for target in members if target in targets]
            if selected:
                result.update(self.readouts[group](x, selected))
        return result


class TemporalConvReadout(nn.Module):
    """Convolve within each causal support window, ending at its prediction."""

    def __init__(self, model_dim, support_length, config):
        super().__init__()
        self.support_length = support_length
        self.model_dim = model_dim
        self.conv = nn.Conv1d(
            model_dim, config.channels, config.kernel_size, dilation=config.dilation
        )
        self.receptive_field = 1 + (config.kernel_size - 1) * config.dilation
        if self.receptive_field > support_length:
            raise ValueError(
                "temporal_conv decoder receptive field exceeds support_length"
            )

    def forward(self, x, targets):
        history = x.reshape(-1, self.support_length, self.model_dim).transpose(1, 2)
        history = history[:, :, -self.receptive_field :]
        token = F.gelu(self.conv(cast_floating_to_module_dtype(history, self.conv)))
        token = token.reshape(*x.shape[:-1], self.conv.out_channels)
        return dict.fromkeys(targets, token)


class StaticReadout(nn.Module):
    """Project the sequence summary back into per-attribute embedding blocks."""

    def __init__(self, input_dim, width, targets):
        super().__init__()
        self.width = width
        self.projection = nn.Linear(input_dim, width * len(targets))
        self.target_indices = {name: i for i, name in enumerate(targets)}

    def forward(self, x, targets):
        summary = x[:, -1:]
        features = self.projection(
            cast_floating_to_module_dtype(summary, self.projection)
        )
        blocks = F.gelu(features).split(self.width, dim=-1)
        return {name: blocks[self.target_indices[name]] for name in targets}


class JointTargetsReadout(nn.Module):
    """Parallel slot queries cross-attend to the observation tokens."""

    def __init__(self, width, support, config):
        super().__init__()
        from sequifier.model.backbone import TransformerBackbone

        self.width = width
        self.support = support
        self.memory_prefix = (
            nn.Parameter(torch.randn(1, config.memory_prefix_tokens, width))
            if config.memory_prefix_tokens
            else None
        )
        self.axes = tuple(zip(*config.slots, strict=True))
        self.slot_index = {
            name: index for index, slot in enumerate(config.slots) for name in slot
        }
        self.register_buffer(
            "queries",
            TransformerBackbone._sinusoidal_positions(
                len(config.slots), width, 10000.0
            ),
            persistent=False,
        )
        layer = nn.TransformerDecoderLayer(
            width,
            config.num_heads,
            config.feedforward_dim,
            config.dropout,
            activation="relu",
            norm_first=True,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            layer, config.num_layers, norm=nn.LayerNorm(width)
        )

    def forward(self, x: Tensor) -> Tensor:
        memory = cast_floating_to_module_dtype(x, self.decoder)
        memory = memory.reshape(-1, self.support, self.width)
        if self.memory_prefix is not None:
            prefix = self.memory_prefix.to(memory.dtype).expand(memory.size(0), -1, -1)
            memory = torch.cat((prefix, memory), dim=1)
        queries = self.queries.to(memory.dtype).expand(memory.shape[0], -1, -1)
        return self.decoder(queries, memory).reshape(
            *x.shape[:-1], len(self.queries), self.width
        )


def _prefix_logsumexp(scores: Tensor) -> Tensor:
    if not torch.onnx.is_in_onnx_export():
        return scores.logcumsumexp(dim=-2)
    # ONNX lowers logcumsumexp using one global maximum. A large later score
    # can underflow an entire earlier prefix. Reduce each prefix independently.
    slots = torch.arange(scores.size(-2), device=scores.device)
    prefix = slots[:, None] >= slots
    masked = torch.where(prefix, scores.transpose(-1, -2), -torch.inf)
    return masked.logsumexp(dim=-1, keepdim=True)


class DepthReadout(nn.Module):
    """Seed one learned query per physical slot and jointly refine the children."""

    def __init__(self, input_dim, layout, config):
        super().__init__()
        width = config.architecture.model_dim
        self.context = nn.Linear(input_dim, width)
        if config.architecture.position_encoding.type == "sinusoidal":
            from sequifier.model.backbone import TransformerBackbone

            self.slot_queries = None
            self.register_buffer(
                "slot_positions",
                TransformerBackbone._sinusoidal_positions(
                    layout.max_depth_length,
                    width,
                    config.architecture.position_encoding.theta,
                ),
                persistent=False,
            )
        else:
            self.slot_queries = nn.Embedding(layout.max_depth_length, width)
        self.stack = TransformerEncoderStack(
            config.architecture, layout.max_depth_length
        )
        self.occupancy = nn.Linear(width, 1)
        self.allow_gaps = layout.allow_gaps
        self.occupancy_key = f"depth_occupancy:{config.layout}"

    def forward(self, x, targets):
        context = self.context(cast_floating_to_module_dtype(x, self.context))
        positions = (
            self.slot_positions
            if self.slot_queries is None
            else self.slot_queries.weight
        )
        slots = context.unsqueeze(-2) + positions.to(context.dtype)
        hidden = self.stack(slots.flatten(0, 1)).reshape_as(slots)
        result = dict.fromkeys(targets, hidden)
        scores = self.occupancy(
            cast_floating_to_module_dtype(hidden, self.occupancy)
        ).float()
        if not self.allow_gaps:
            # Predict a distribution over lengths 0..capacity. The last length
            # is the reference category, so each slot supplies one free logit.
            reference = torch.zeros_like(scores[..., :1, :])
            suffix = torch.cat((scores[..., 1:, :], reference), dim=-2)
            # Slot i is occupied iff length > i. The log normalizer cancels.
            absent = _prefix_logsumexp(scores)
            present = _prefix_logsumexp(suffix.flip((-2,))).flip((-2,))
            scores = present - absent
        result[self.occupancy_key] = scores
        return result
