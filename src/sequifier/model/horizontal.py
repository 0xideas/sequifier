"""Item-major group layout and conditional prediction on the shared backbone."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from sequifier.config.image_config import image_views, ingestion_leaves
from sequifier.config.model_interface import PredictionLink, ResolvedModelInterface
from sequifier.io.preprocessing import denormalize_values, normalize_input_values
from sequifier.io.tensors import gather_tensor
from sequifier.model.decoders import resolve_decoding_plan
from sequifier.model.generation import (
    GROUP_CHOICES,
    GROUP_DRAWS,
    feedback_value,
    held_seed_values,
)
from sequifier.model.ingestion_compiler import horizontal_group_columns
from sequifier.special_tokens import SPECIAL_TOKEN_IDS

if TYPE_CHECKING:
    from sequifier.model.network import ModelInterfaceModule
    from sequifier.model.tracing import TraceContext


@dataclass(frozen=True)
class HorizontalLayout:
    groups: tuple[tuple[str, ...], ...]
    views: tuple[tuple[str, ...], ...]
    target_groups: tuple[tuple[str, ...], ...]
    feedback: dict[str, str]
    last: int
    bert: bool
    contiguous: bool
    all_groups: bool
    temporal_groups: tuple[int, ...]
    decoder_ids: dict[str, list[int]]
    prediction_links: dict[str, PredictionLink]
    alias_ids: dict[str, tuple[int, ...]]
    statistics: dict
    sampled_prefix: tuple[str, ...]
    held_prefix: tuple[str, ...]

    @property
    def tail(self) -> int:
        return 0 if self.bert else len(self.groups) - 1

    @property
    def inputs(self) -> tuple[tuple[str, ...], ...]:
        return tuple(
            columns + views
            for columns, views in zip(self.groups, self.views, strict=True)
        )

    def history(self, encoded: Tensor, index: int, length: int) -> Tensor:
        """Return one vector per item before applying the decoder support window."""
        groups = len(self.groups)
        if not self.all_groups:
            return encoded[:, self.tail + index :: groups]
        # Causal blocks slide with the prefix. BERT keeps corrupted rows intact.
        start = 0 if self.bert else index
        return encoded[:, start : start + length * groups].reshape(
            encoded.size(0), length, -1
        )


def horizontal_layout(
    interface: ResolvedModelInterface, storage=None
) -> HorizontalLayout | None:
    """Assign each prediction to its input token, independent of target order."""
    ingestion = interface.ingestion
    if ingestion.type != "horizontal" or len(ingestion.groups) == 1:
        return None

    groups = horizontal_group_columns(interface)
    views = tuple(
        () if isinstance(group, list) else tuple(sorted(image_views(group)))
        for group in ingestion.groups
    )
    bert = interface.window_view.objective == "bert"
    policy = interface.policy
    aliases = policy.previous_action_inputs if policy else {}
    feedback = {}
    owners = {}
    for index, group in enumerate(groups):
        for column in group:
            name = aliases.get(column, column)
            if name in interface.target_columns:
                if owners.setdefault(name, index) != index:
                    raise ValueError(f"{name}: ambiguous horizontal feedback groups")
                feedback[column] = name

    targets: list[list[str]] = [[] for _ in groups]
    for name in interface.target_columns:
        if name in interface.static_target_columns:
            owners[name] = len(groups) - 1 if bert else 0
        elif name not in owners:
            if not policy or name not in policy.actions:
                raise ValueError(f"Horizontal target {name!r} has no input group")
            owners[name] = 0  # An action without feedback can only use history.
        targets[owners[name]].append(name)
    for branch in resolve_decoding_plan(interface).branches:
        # A depth branch emits one occupancy prediction for its entire layout.
        if branch.config.type in {
            "autoregressive_transformer",
            "depth_layout",
            "joint_targets",
        }:
            if len({owners[name] for name in branch.target_columns}) != 1:
                raise ValueError(
                    f"Decoder branch {branch.name!r} must fit in one horizontal group"
                )

    last = max(owners.values())
    contiguous = (
        interface.window_view.target_offset == 1
        and interface.window_view.objective in {"causal", "policy"}
    )
    alias_ids = {}
    sampled_prefix = []
    held_prefix = []
    temporal_groups = set()
    if not bert:
        for index, group in enumerate(groups[:last]):
            component = ingestion.groups[index]
            if not isinstance(component, list):
                for leaf in ingestion_leaves(component):
                    if leaf.type not in {"depth_transformer", "temporal_conv"}:
                        continue
                    if (
                        interface.generation_inputs.get(leaf.columns[0])
                        == "observed_history"
                    ):
                        continue
                    if leaf.type == "depth_transformer":
                        raise ValueError(
                            "A depth_transformer needs slot masks and cannot be "
                            "generated as a horizontal prefix"
                        )
                    temporal_groups.add(index)
            for view in views[index]:
                if interface.generation_inputs.get(view) not in {
                    "hold_last",
                    "observed_history",
                }:
                    raise ValueError(
                        f"Horizontal prefix requires hold_last or observed_history for image view {view!r}"
                    )
                contiguous = False
            for column in group:
                behavior = interface.generation_inputs.get(column, "prediction")
                if behavior == "hold_last":
                    held_prefix.append(column)
                if behavior != "prediction":
                    contiguous = False
                    continue
                if column not in feedback:
                    raise ValueError(
                        f"Horizontal prefix requires a prediction or generation_inputs behavior for {column!r}"
                    )
                target = feedback[column]
                if (
                    target in interface.target_decoder_ids
                    and target not in sampled_prefix
                ):
                    sampled_prefix.append(target)
                if (
                    column != target
                    and target in interface.target_decoder_ids
                    and storage is not None
                ):
                    from sequifier.io.policy_materialization import target_feedback_ids

                    alias_ids[column] = target_feedback_ids(
                        interface, column, target, storage=storage
                    )
    return HorizontalLayout(
        groups=groups,
        views=views,
        target_groups=tuple(tuple(group) for group in targets),
        feedback=feedback,
        last=last,
        bert=bert,
        contiguous=contiguous,
        all_groups=interface.decoder.support_groups == "all",
        temporal_groups=tuple(sorted(temporal_groups)),
        decoder_ids=interface.target_decoder_ids,
        prediction_links=interface.prediction_links,
        alias_ids=alias_ids,
        statistics=interface.selected_columns_statistics
        if interface.normalize_real_columns
        else {},
        sampled_prefix=tuple(sampled_prefix),
        held_prefix=tuple(held_prefix),
    )


@dataclass(frozen=True)
class GroupState:
    """One history per requested origin, with fixed slots for its next item."""

    route: ModelInterfaceModule
    hidden: Tensor
    valid: Tensor
    prefix: Tensor | None
    ends: Tensor
    history: tuple[dict[str, Tensor], dict[str, Tensor], Tensor | None] | None = None
    trace: TraceContext | None = None

    def _temporal_token(self, index, values, positions, masks):
        """Replay a causal convolution with the new item at each forecast origin."""
        assert self.history is not None
        features, metadata, rows = self.history
        valid = metadata["attention_valid_mask"]
        if rows is not None:
            valid = valid.index_select(0, rows)
        slots = torch.arange(valid.size(1) + 1, device=valid.device)
        current = slots == positions

        def append(history, value):
            if rows is not None:
                history = gather_tensor(history, rows)
            if history.ndim == 2 and not history.is_floating_point():
                history, value = history.long(), value.long()
            expanded = torch.cat((history, value), dim=1)
            mask = current
            while mask.ndim < value.ndim:
                mask = mask.unsqueeze(-1)
            return torch.where(mask, value, expanded)

        inputs = {k: append(features[k], v) for k, v in values.items()}
        mask = torch.nn.functional.pad(valid, (0, 1)) & (slots < positions)
        context = {k: append(metadata[k], v) for k, v in masks.items()}
        context["attention_valid_mask"] = mask | current
        tokens = self.route.ingestion.groups[index](inputs, context)
        return tokens.gather(1, positions[:, :, None].expand(-1, -1, tokens.size(-1)))

    def append(self, index, values, valid=None, metadata=None):
        positions = self.ends // self.route.group_count
        inputs = {
            name: v.unsqueeze(1) if v.ndim == 1 else v for name, v in values.items()
        }
        if self.history is not None and index in self.route.horizontal.temporal_groups:
            token = self._temporal_token(index, inputs, positions, metadata or {})
        else:
            token = self.route.ingestion.embed_group(
                index,
                inputs,
                positions,
                exclude=self.route.observed_inputs,
                metadata=metadata,
            )
        token = self.route.adapt(token)
        slots = torch.arange(self.hidden.size(1), device=self.hidden.device)
        mark = slots == self.ends + index
        if valid is not None:
            mark = mark & valid.reshape(-1, 1)
        return replace(
            self,
            hidden=torch.where(
                mark[:, :, None], token.to(self.hidden.dtype), self.hidden
            ),
            valid=self.valid | mark,
        )

    def encode(self, network):
        return network._encode_tokens(
            self.route, self.hidden, self.valid, self.prefix, self.trace
        )

    def context(self, network, index):
        return self.read(self.encode(network), index)

    def read(self, hidden, index):
        """End immediately before the target, reading every token or one per item."""
        layout = self.route.horizontal
        assert layout is not None
        stride = 1 if layout.all_groups else self.route.group_count
        count = self.route.decoding_support * self.route.group_count // stride
        offsets = torch.arange(1 - count, 1, device=hidden.device)
        read = self.ends + index - 1 + offsets * stride
        return hidden.gather(
            1, read[:, :, None].expand(-1, -1, hidden.size(-1))
        ).flatten(1)


def group_state(network, features, metadata, interface_name, rows, steps, trace=None):
    route = network.resolve_interface(interface_name)
    hidden, valid, prefix = network._history_inputs(route, features, metadata, trace)
    ends = (steps[:, None] + 1) * route.group_count
    if rows is not None:
        hidden = hidden.index_select(0, rows)
        valid = valid.index_select(0, rows) & (
            torch.arange(hidden.size(1), device=hidden.device) < ends
        )
        if prefix is not None:
            prefix = prefix.index_select(0, rows)
    history = (features, metadata, rows) if route.horizontal.temporal_groups else None
    return GroupState(route, hidden, valid, prefix, ends, history, trace)


def _choose(layout, logits, draws, choices):
    """Select each predicted field once, keeping continuous feedback differentiable."""
    values = {}
    for name, output in logits.items():
        if name not in layout.decoder_ids:
            values[name] = feedback_value(
                output.squeeze(-1), layout.prediction_links.get(name)
            )
        elif name in layout.sampled_prefix:
            selection = output.argmax(-1)
            if draws is not None:
                draw = draws[:, :, layout.sampled_prefix.index(name)]
                dtype = torch.float32 if output.device.type == "mps" else torch.float64
                cdf = output.float().softmax(-1).cumsum(-1, dtype=dtype)
                cdf = cdf / cdf[..., -1:]
                sample = (
                    (cdf <= draw[:, :, None]).sum(-1).clamp_max(output.size(-1) - 1)
                )
                selection = torch.where(draw < 0, selection, sample)
            ids = torch.tensor(layout.decoder_ids[name], device=output.device)
            values[name] = ids[selection]
            if choices is not None:
                choices[name] = values[name]
    return values


def _prefix_inputs(route, index, features, seeds, values, valid=None):
    """Translate recorded or generated target values into input-column units."""
    layout = route.horizontal
    inputs = {}
    for view in layout.views[index]:
        key = f"__image:{view}"
        if key in seeds:
            inputs[key] = seeds[key]
    for column in layout.groups[index]:
        if column in seeds:
            inputs[column] = seeds[column]
            continue
        name = layout.feedback[column]
        value = values[name].flatten()
        if name in layout.decoder_ids:
            value = value.long()
        if valid is not None:
            value = value.masked_fill(~valid.flatten(), 0)
        if column in layout.alias_ids:
            value = torch.tensor(layout.alias_ids[column], device=value.device)[value]
        elif column != name:
            if name in layout.statistics:
                value = denormalize_values(value, layout.statistics[name])
            if column in layout.statistics:
                dtype = str(features[column].dtype).removeprefix("torch.")
                value = cast(
                    Tensor,
                    normalize_input_values(value, layout.statistics[column], dtype),
                )
        hidden = values.get(f"target_observation_mask:{name}")
        if hidden is not None:
            # A change of units or vocabulary must not turn a missing prefix
            # into an observed value.
            fill = SPECIAL_TOKEN_IDS.mask if name in layout.decoder_ids else 0.0
            value = value.masked_fill(hidden.flatten().to(value.device), fill)
        # Mask categorical IDs while signed, before restoring unsigned storage.
        inputs[column] = value.to(features[column])
    return inputs


def _seed_inputs(route, features, metadata, rows, steps):
    """Hold only observations available at the selected origin."""
    layout = route.horizontal
    prefix = {name for group in layout.inputs[: layout.last] for name in group}
    seeds, masks = held_seed_values(
        tuple(c for c in route.held_inputs if c in prefix),
        features,
        metadata,
        origins=(rows, steps),
    )
    for column in route.observed_inputs:
        if column in prefix and column in features:
            seeds[column] = features[column].new_zeros(steps.shape)
    return seeds, masks


def predict_groups(
    network,
    features,
    metadata,
    interface_name,
    *,
    count,
    teacher_targets=None,
    teacher_valid_mask=None,
    independent_targets=False,
    trace=None,
    choices=None,
):
    """Decode each target from its predecessor, or its own corrupted BERT slot.

    Ordinary shifted rows already contain all but the final target prefix. For
    generated or non-overlapping labels, branch at each origin before appending
    anything, so no recorded future group can enter a conditional forecast.
    """
    route = network.resolve_interface(interface_name)
    layout = route.horizontal
    mask = metadata["attention_valid_mask"]
    batch, length = mask.shape
    teachers = (
        None
        if teacher_targets is None
        else {k: v[:, -count:] for k, v in teacher_targets.items()}
    )
    valid = teacher_valid_mask[:, -count:] if teacher_valid_mask is not None else None
    shared = layout.bert or (
        teachers is not None and layout.contiguous and not independent_targets
    )
    if shared:
        rows = None
        steps = torch.full((batch,), length - 1, dtype=torch.long, device=mask.device)
    else:
        rows = (
            torch.arange(batch, device=mask.device)[:, None]
            .expand(-1, count)
            .reshape(-1)
        )
        steps = (
            torch.arange(length - count, length, device=mask.device)
            .expand(batch, -1)
            .reshape(-1)
        )
    state = group_state(network, features, metadata, interface_name, rows, steps, trace)
    seeds, masks = (
        ({}, {}) if shared else _seed_inputs(route, features, metadata, rows, steps)
    )

    # All teacher prefixes are known. Encode them together under the causal mask.
    if teachers is not None and not layout.bert:
        prefix = {k: v[:, -1:] for k, v in teachers.items()} if shared else teachers
        prefix_valid = valid[:, -1:] if shared and valid is not None else valid
        for index in range(layout.last):
            values = _prefix_inputs(route, index, features, seeds, prefix, prefix_valid)
            state = state.append(index, values, prefix_valid, masks)

    encoded = state.encode(network) if layout.bert or teachers is not None else None
    outputs, auxiliary = {}, {}
    for index, targets in enumerate(layout.target_groups[: layout.last + 1]):
        group_trace = trace.for_group(index) if trace is not None else None
        logits = {}
        if targets:
            if encoded is None:
                context = (
                    replace(state, trace=group_trace)
                    .context(network, index)
                    .reshape(batch, count, -1)
                )
            elif shared:
                history = layout.history(encoded, index, length)
                context = route.decoder_input(history)[:, -count:]
            else:
                context = state.read(encoded, index).reshape(batch, count, -1)
            if group_trace is not None:
                context = group_trace.emit(
                    "decoder.input",
                    context,
                    axes=("batch", "time", "channel"),
                    width=route.decoder_input_width,
                )
            logits, components = route.require_decoder()(
                context,
                targets=targets,
                teacher_targets=teachers,
                teacher_valid_mask=valid,
                trace=group_trace,
                return_auxiliary=True,
            )
            outputs.update(logits)
            auxiliary.update(components)
        if encoded is None and index < layout.last:
            chosen = _choose(layout, logits, metadata.get(GROUP_DRAWS), choices)
            values = _prefix_inputs(route, index, features, seeds, chosen)
            state = state.append(index, values, metadata=masks)
    ordered = {name: outputs[name] for name in route.target_columns}
    ordered.update(
        {k: v for k, v in outputs.items() if k.startswith("depth_occupancy:")}
    )
    return ordered, auxiliary


def forecast_groups(network, features, metadata, interface_name):
    """Return conditional logits and the actual categorical prefix used to obtain them."""
    route = network.resolve_interface(interface_name)
    choices = {}
    logits, _ = predict_groups(
        network,
        features,
        metadata,
        interface_name,
        count=route.prediction_length,
        choices=choices,
    )
    if choices:
        logits[GROUP_CHOICES] = torch.stack(
            [choices[name] for name in route.horizontal.sampled_prefix], -1
        )
    return logits
