from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from sequifier.model.embedding import (
    embedding_layer_trace_site,
    parse_embedding_layer_name,
)
from sequifier.model.horizontal import predict_groups
from sequifier.model.tracing import CaptureRequest, TraceContext


class EmbeddingNetwork(nn.Module):
    """Stateless view that concatenates explicitly selected network activations."""

    def __init__(
        self, network: Any, interface_name: str, layer_names: tuple[str, ...]
    ) -> None:
        super().__init__()
        self.network = network
        self.interface_name = interface_name
        self.layer_names = layer_names

    def forward(
        self, features: dict[str, Tensor], metadata: dict[str, Tensor]
    ) -> Tensor:
        selectors = tuple(parse_embedding_layer_name(name) for name in self.layer_names)
        route = self.network.resolve_interface(self.interface_name)
        if route.horizontal and any(
            s.source == "decoder_hidden_block" for s in selectors
        ):
            return self._group_activations(route, selectors, features, metadata)
        hidden, attention, valid, prefix = self.network.backbone_inputs(
            features, metadata, interface_name=self.interface_name
        )
        final, captures = self.network.backbone.forward_with_activations(
            hidden,
            attention,
            tuple(
                selector.index
                for selector in selectors
                if selector.source == "backbone_layer"
            ),
            any(selector.source == "backbone_final_norm" for selector in selectors),
            prefix=prefix,
        )
        if prefix is not None:
            final = final[:, 1:]
            captures = {key: value[:, 1:] for key, value in captures.items()}
        decoder_input = None
        decoder_captures = {}
        for selector in selectors:
            if selector.source == "decoder_hidden_block":
                if decoder_input is None:
                    decoder_input = route.decoder_input(
                        final.masked_fill(~valid[:, :, None], 0.0)
                    )
                branch = route.decoder.branches[selector.branch]
                if selector.branch not in decoder_captures:
                    indices = tuple(
                        s.index
                        for s in selectors
                        if s.source == "decoder_hidden_block"
                        and s.branch == selector.branch
                    )
                    decoder_captures[selector.branch] = (
                        branch.project_hidden_with_activations(decoder_input, indices)
                    )
        activations = []
        for selector in selectors:
            if selector.source == "backbone_layer":
                value = captures[selector.index]
            elif selector.source == "backbone_final_norm":
                value = captures["final_norm"]
            else:
                value = decoder_captures[selector.branch][selector.index]
            if route.horizontal:
                length = self.network.context_length
                value = value[:, : length * route.group_count].reshape(
                    value.size(0), length, -1
                )
            activations.append(value[:, -route.prediction_length :])
        return torch.cat(activations, dim=-1).float().transpose(0, 1)

    def _group_activations(self, route, selectors, features, metadata):
        """Capture exactly the dropout draws that conditioned each later group."""
        layout = route.horizontal
        sites = []
        for selector in selectors:
            site = embedding_layer_trace_site(selector.name)
            if selector.source == "decoder_hidden_block":
                sites.append(
                    tuple(
                        f"group.{i}.{site}"
                        for i, targets in enumerate(layout.target_groups)
                        if any(
                            route.decoder.target_to_branch[name] == selector.branch
                            for name in targets
                        )
                    )
                )
            else:
                sites.append((site,))
        trace = TraceContext(
            CaptureRequest(
                sites=tuple(name for group in sites for name in group), detach=False
            )
        )
        count = route.prediction_length
        predict_groups(
            self.network,
            features,
            metadata,
            self.interface_name,
            count=count,
            trace=trace,
        )
        activations = []
        length, groups = self.network.context_length, route.group_count
        prefix = int(
            route.static_condition_encoder is not None
            or route.preconditioning_image_encoder is not None
        )
        for selector, names in zip(selectors, sites):
            if selector.source == "decoder_hidden_block":
                value = torch.cat([trace.captures[name] for name in names], dim=-1)
            else:
                hidden = trace.captures[names[0]][:, prefix : prefix + length * groups]
                if not layout.bert:
                    # Each forecast origin has its own copy of the masked history.
                    slots = torch.arange(
                        (length - count) * groups, length * groups, device=hidden.device
                    ).reshape(count, groups)
                    read = slots.expand(
                        metadata["attention_valid_mask"].size(0), -1, -1
                    ).reshape(-1, groups)
                    hidden = hidden.gather(
                        1, read[:, :, None].expand(-1, -1, hidden.size(-1))
                    )
                value = hidden.reshape(-1, count, groups * hidden.size(-1))
            activations.append(value)
        return torch.cat(activations, dim=-1).float().transpose(0, 1)


class EmbeddingModelExporter:
    def build(self, network: Any, interface_name: str, config: Any) -> EmbeddingNetwork:
        return EmbeddingNetwork(
            network, interface_name, tuple(config.embedding_layer_names)
        )
