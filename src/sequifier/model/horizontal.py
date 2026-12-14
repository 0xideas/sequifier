"""Item-major group layout and conditional prediction on the shared backbone."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from sequifier.config.model_interface import ResolvedModelInterface
from sequifier.io.preprocessing import denormalize_values, normalize_input_values
from sequifier.model.decoders import resolve_decoding_plan
from sequifier.model.generation import GROUP_CHOICES, GROUP_DRAWS

if TYPE_CHECKING:
    from sequifier.model.network import ModelInterfaceModule
    from sequifier.model.tracing import TraceContext


@dataclass(frozen=True)
class HorizontalLayout:
    groups: tuple[tuple[str, ...], ...]
    target_groups: tuple[tuple[str, ...], ...]
    feedback: dict[str, str]
    last: int
    bert: bool
    contiguous: bool
    decoder_ids: dict[str, list[int]]
    alias_ids: dict[str, tuple[int, ...]]
    statistics: dict
    sampled_prefix: tuple[str, ...]

    @property
    def tail(self) -> int:
        return 0 if self.bert else len(self.groups) - 1


def horizontal_layout(
    interface: ResolvedModelInterface, storage=None
) -> HorizontalLayout | None:
    """Assign each prediction to its input token, independent of target order."""
    ingestion = interface.ingestion
    if ingestion.type != "horizontal" or len(ingestion.groups) == 1:
        return None

    groups = tuple(tuple(group) for group in ingestion.groups)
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
        if branch.config.type in {"autoregressive_transformer", "joint_targets"}:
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
    if not bert:
        for group in groups[:last]:
            for column in group:
                if (
                    interface.generation_inputs.get(column, "prediction")
                    != "prediction"
                ):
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
        groups,
        tuple(tuple(group) for group in targets),
        feedback,
        last,
        bert,
        contiguous,
        interface.target_decoder_ids,
        alias_ids,
        interface.selected_columns_statistics
        if interface.normalize_real_columns
        else {},
        tuple(sampled_prefix),
    )


@dataclass(frozen=True)
class GroupState:
    """One history per requested origin, with fixed slots for its next item."""

    route: ModelInterfaceModule
    hidden: Tensor
    valid: Tensor
    prefix: Tensor | None
    ends: Tensor
    trace: TraceContext | None = None

    def append(self, index, values, valid=None):
        positions = self.ends // self.route.group_count
        token = self.route.ingestion.embed_group(
            index,
            {name: v.reshape(-1, 1) for name, v in values.items()},
            positions,
            exclude=self.route.observed_inputs,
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
        """Gather support at the same group offset in each preceding item."""
        offsets = torch.arange(1 - self.route.decoding_support, 1, device=hidden.device)
        read = self.ends + index - 1 + offsets * self.route.group_count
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
    return GroupState(route, hidden, valid, prefix, ends, trace)


def _choose(layout, logits, draws, choices):
    """Select each predicted field once, keeping continuous feedback differentiable."""
    values = {}
    for name, output in logits.items():
        if name not in layout.decoder_ids:
            values[name] = output.squeeze(-1)
        elif name in layout.sampled_prefix:
            selection = output.argmax(-1)
            if draws is not None:
                draw = draws[:, :, layout.sampled_prefix.index(name)]
                cdf = output.float().softmax(-1).cumsum(-1)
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
        inputs[column] = value.to(features[column].dtype)
    return inputs


def _seed_inputs(route, features, mask, rows, steps):
    """Hold only observations available at the selected origin."""
    seeds = {c: features[c].new_zeros(steps.shape) for c in route.observed_inputs}
    if route.held_inputs:
        slots = torch.arange(mask.size(1), device=mask.device)
        observed = mask.index_select(0, rows) & (slots <= steps[:, None])
        last = slots.masked_fill(~observed, -1).amax(1)
        for column in route.held_inputs:
            values = features[column]
            if not values.is_floating_point():
                values = values.long()
            seeds[column] = values[rows, last.clamp_min(0)].masked_fill(last < 0, 0)
    return seeds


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
    seeds = {} if shared else _seed_inputs(route, features, mask, rows, steps)

    # All teacher prefixes are known. Encode them together under the causal mask.
    if teachers is not None and not layout.bert:
        prefix = {k: v[:, -1:] for k, v in teachers.items()} if shared else teachers
        prefix_valid = valid[:, -1:] if shared and valid is not None else valid
        for index in range(layout.last):
            values = _prefix_inputs(route, index, features, seeds, prefix, prefix_valid)
            state = state.append(index, values, prefix_valid)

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
                # Read (t+1)*G - 1 + g for causal prediction or t*G + g for BERT.
                start = layout.tail + index
                context = route.decoder_input(encoded[:, start :: route.group_count])[
                    :, -count:
                ]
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
            state = state.append(index, values)
    return {name: outputs[name] for name in route.target_columns}, auxiliary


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
