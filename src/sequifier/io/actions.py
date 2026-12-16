"""Typed action conversion shared by datasets, collection, and algorithms."""

from collections.abc import Mapping, Sequence

import torch

from sequifier.diagnostics import InputError, brief
from sequifier.io.action_record import action_record_layout
from sequifier.io.values import domain_scalar, numeric_scalar


def inactive_action(field):
    if field.type == "categorical":
        return field.values.index(field.inactive_value) if field.active_when else 0
    return field.inactive_value


def encode_action(value, config):
    if not isinstance(value, Mapping):
        raise ValueError("actions must contain exactly the declared named fields")
    if missing := config.actions.keys() - value.keys():
        raise InputError(f"action record lacks fields: {brief(sorted(missing))}")
    result = {}
    for name, field in config.actions.items():
        item = domain_scalar(value[name], name)
        if field.type == "categorical":
            if item not in field.values:
                raise ValueError(f"{name}: action is outside the executable vocabulary")
            item = field.values.index(item)
        else:
            item = numeric_scalar(item, name)
        result[name] = item
    layout = action_record_layout(config)
    if value.keys() - layout.keys:
        raise ValueError("action record contains unknown fields")
    latents, components = layout.unpack_auxiliary(value)
    for name, item in components.items():
        if item is None:
            continue
        key = layout.components[name]
        component = numeric_scalar(item, key)
        if component != int(component) or not -2 <= component < len(
            config.actions[name].atoms
        ):
            raise ValueError("invalid real mixture component")
        result[key] = int(component)
    for name, item in latents.items():
        if item is not None:
            key = layout.latents[name]
            result[key] = numeric_scalar(item, key)
    return result


def validate_episode_actions(episode, config):
    """Check all recorded actions, including any history preceding the first row."""
    for frame in episode.context:
        if frame.previous_action is not None:
            encode_action(frame.previous_action, config)
    for action in episode.incoming_actions:
        if action is not None:
            encode_action(action, config)


def action_device(device: str | torch.device, *, real: bool) -> torch.device:
    """Keep entire joint decisions together wherever FP64 replay is supported."""
    target = torch.device(device)
    if real and target.type == "mps":
        return torch.device("cpu")
    return target


def stack_action_fields(values: Mapping[str, torch.Tensor], names: Sequence[str]):
    """Pack named scalar batches in the requested decoder or horizon order."""
    return torch.stack([values[name] for name in names], dim=-1)


def transfer_actions(actions, device, *, pack=False):
    """Move recorded actions without casting the real fields or their latents."""
    target = action_device(
        device, real=any(v.is_floating_point() for v in actions.values())
    )
    if pack and len({v.dtype for v in actions.values()}) == 1:
        packed = stack_action_fields(actions, tuple(actions))
        values = packed.to(target, non_blocking=True).unbind(-1)
        return dict(zip(actions, values, strict=True))
    return {key: value.to(target, non_blocking=True) for key, value in actions.items()}


def action_batch(values, config, *, device=None, encoded=True, omit_missing=False):
    values = list(values)
    if not encoded:
        values = [encode_action(value, config) for value in values]
    result = {}
    layout = action_record_layout(config)
    if device is not None:
        device = action_device(device, real=bool(layout.latents))
    for field in layout.fields:
        missing = field.missing
        if (
            omit_missing
            and missing is not None
            and all(field.key not in value for value in values)
        ):
            continue
        entries = (
            [value[field.key] for value in values]
            if missing is None
            else [value.get(field.key, missing) for value in values]
        )
        dtype = torch.float64 if field.kind in {"real", "latent"} else torch.long
        result[field.key] = torch.tensor(entries, dtype=dtype, device=device)
    return result


def action_record(actions, index=0):
    if isinstance(actions, dict):
        return {name: value[index].item() for name, value in actions.items()}
    return int(actions[index])


def decode_action(action, config):
    return {
        name: decode_action_value(action[name], field)
        for name, field in config.actions.items()
    }


def decode_action_value(value, field):
    return field.values[int(value)] if field.type == "categorical" else float(value)
