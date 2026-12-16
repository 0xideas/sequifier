"""Sample once per training minibatch. Never modify stored rows or targets."""

from dataclasses import replace
from typing import cast

import torch

from sequifier.io.image_feature_cache import IMAGE_CACHE_PREFIX
from sequifier.io.preprocessing import denormalize_values, normalize_input_values
from sequifier.runtime.random_streams import training_generator


def augments_teacher_prefix(config, layout):
    """Overlapping rows can supply teacher values only for unchanged inputs."""
    if config is None or not layout.contiguous:
        return False
    columns = set(config.noise.columns) if config.noise else set()
    if config.lookback:
        columns.update(config.lookback.columns)
    return any(not columns.isdisjoint(group) for group in layout.groups[: layout.last])


def sample_lookback(config):
    if config is None or config.lookback is None:
        return None
    spec = config.lookback
    steps = torch.randint(
        spec.min_steps, spec.max_steps + 1, (), generator=training_generator("cpu")
    ).item()
    return spec, steps


def lookback_pairs(spec, available):
    yield from spec.columns.items()
    for dest, source in spec.views.items():
        for prefix in ("__image:", "__image_mask:", IMAGE_CACHE_PREFIX):
            if prefix == IMAGE_CACHE_PREFIX and prefix + dest not in available:
                continue
            yield prefix + dest, prefix + source


def augment_history(history, episode, end, lookback):
    """Read from the episode even when the policy context is a single row."""
    if lookback is None:
        return history
    spec, steps = lookback
    rows = []
    start = end + 1 - len(history.observations)
    for position, (row, hidden) in enumerate(
        zip(history.observations, history.masks, strict=True), start
    ):
        index = max(0, position - steps)
        if position < 0 or hidden or episode.observation_masks[index]:
            rows.append(row)
            continue
        past = episode.observation(index)
        updated = dict(row)
        for dest, source in lookback_pairs(spec, row):
            if dest not in row or source not in past:
                raise ValueError(f"Unknown lookback mapping {dest} <- {source}")
            updated[dest] = past[source]
        rows.append(updated)
    return replace(history, observations=rows)


def _visible(valid, metadata, name, observation_columns=None):
    """Keep feedback available even at a hidden observation."""
    if observation_columns is not None and name not in observation_columns:
        return valid
    if observation_columns is not None or name.startswith(
        ("__image:", "__image_mask:", IMAGE_CACHE_PREFIX)
    ):
        hidden = metadata.get("observation_mask")
    else:
        hidden = metadata.get(f"input_observation_mask:{name}")
    return valid if hidden is None else valid & ~hidden


def noisy_features(features, metadata, config, step, *, observation_columns=None):
    if config is None or config.noise is None:
        return features
    spec = config.noise
    amplitude = spec.amplitude * spec.decay**step
    valid = metadata["attention_valid_mask"].bool()
    if "bert_mask" in metadata:
        valid = valid & ~metadata["bert_mask"]
    result = dict(features)
    generator = training_generator(valid.device)
    for name in spec.columns:
        value = features.get(name)
        if value is None or not value.is_floating_point() or value.shape != valid.shape:
            raise ValueError(f"noise requires a real temporal column: {name}")
        delta = torch.empty_like(value).uniform_(
            -amplitude, amplitude, generator=generator
        )
        selected = _visible(valid, metadata, name, observation_columns)
        result[name] = torch.where(selected, value + delta, value)
    return result


def _rebind_lookback(values: torch.Tensor, source, dest, transforms) -> torch.Tensor:
    """Move a prepared real feature through raw units into the destination scale."""
    if transforms is None or not transforms.normalize_real_columns:
        return values
    stats = transforms.selected_columns_statistics
    source_stats, dest_stats = stats.get(source), stats.get(dest)
    if source_stats == dest_stats:
        return values
    if source_stats is not None:
        values = denormalize_values(values, source_stats)
    if dest_stats is not None:
        values = cast(
            torch.Tensor,
            normalize_input_values(
                values, dest_stats, transforms.column_data_types.get(dest)
            ),
        )
    return values


def augment_supervised(batch, config, step, *, transforms=None):
    features, metadata = batch.features, batch.metadata
    lookback = sample_lookback(config)
    if lookback is not None:
        spec, steps = lookback
        valid = metadata["attention_valid_mask"].bool()
        rows, time = valid.shape
        # Repeat the earliest available observation at the left boundary.
        positions = torch.arange(time, device=valid.device)
        first = valid.long().argmax(1, keepdim=True)
        indices = torch.maximum(positions - steps, first)
        row = torch.arange(rows, device=valid.device)[:, None]
        if "bert_mask" in metadata:
            valid = valid & ~metadata["bert_mask"]
        features, metadata = dict(features), dict(metadata)
        for dest, source in lookback_pairs(spec, metadata):
            is_mask = dest.startswith(("__image_mask:", IMAGE_CACHE_PREFIX))
            original = batch.metadata if is_mask else batch.features
            output = metadata if is_mask else features
            if dest not in original or source not in original:
                raise ValueError(f"Unknown lookback mapping {dest} <- {source}")
            value, past = original[dest], original[source]
            column = dest in spec.columns
            if column:
                compatible = (
                    value.ndim == 2
                    and value.is_floating_point()
                    and past.is_floating_point()
                )
            else:
                compatible = value.dtype == past.dtype
            if (
                value.shape[:2] != valid.shape
                or value.shape != past.shape
                or not compatible
            ):
                raise ValueError(f"Incompatible lookback mapping {dest} <- {source}")
            selected = (
                _visible(valid, metadata, dest)
                & _visible(valid, metadata, source)[row, indices]
            )
            mask = selected.reshape(rows, time, *([1] * (value.ndim - 2)))
            replacement = past[row, indices]
            if column and dest != source:
                replacement = _rebind_lookback(
                    replacement, source, dest, transforms
                ).to(value)
            output[dest] = torch.where(mask, replacement, value)
    return replace(
        batch,
        features=noisy_features(features, metadata, config, step),
        metadata=metadata,
    )
