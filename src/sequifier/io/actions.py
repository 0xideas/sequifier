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
        categorical = field.type == "categorical"
        item = (
            domain_scalar(value[name], name)
            if categorical
            else numeric_scalar(value[name], name)
        )
        # Conditions use executed labels, before conversion to decoder-local IDs.
        active = all(
            value[parent] in allowed for parent, allowed in field.active_when.items()
        )
        if not active:
            if item != field.inactive_value:
                raise ValueError(
                    f"{name}: inactive action must equal {field.inactive_value!r}, "
                    f"got {item!r}"
                )
        elif not categorical and not field.within_bounds(item):
            raise ValueError(
                f"{name}: recorded action {item!r} is outside the declared bounds "
                f"(lower={field.lower}, upper={field.upper})"
            )
        if categorical:
            if item not in field.values:
                raise ValueError(f"{name}: action is outside the executable vocabulary")
            item = field.values.index(item)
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


def validate_seed_feedback(context, first_action, *, limit, source):
    """Only the original seed's first observation can represent a reset."""
    start = max(1, len(context) - limit)
    for index in range(start, len(context)):
        if context[index].previous_action is None:
            raise InputError(
                f"{source}, context index={index}: missing recorded action feedback"
            )
    if context and first_action is None:
        raise InputError(
            f"{source}: the first row after seed context requires recorded action feedback"
        )


def validate_episode_actions(episode, config):
    """Check all recorded actions, including any history preceding the first row."""

    def validate(action, source, position):
        if action is None:
            return
        try:
            encode_action(action, config)
        except ValueError as exc:
            raise InputError(
                f"Episode {episode.episode_id!r}, {source}={position}: {exc}"
            ) from exc

    if episode.context and config.uses_incoming_actions:
        validate_seed_feedback(
            episode.context,
            episode.previous_action,
            limit=config.context_length - 1,
            source=f"Episode {episode.episode_id!r}",
        )
    for index, frame in enumerate(episode.context):
        validate(frame.previous_action, "context index", index)
    for position, action in enumerate(episode.incoming_actions, episode.first_position):
        validate(action, "itemPosition", position)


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
