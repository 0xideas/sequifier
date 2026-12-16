"""Materialize policy histories with model input roles and fitted column dtypes."""

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
import torch

from sequifier.config.column_names import INCOMING_ACTION_PRESENT
from sequifier.config.depth_layout import depth_mask_metadata_key
from sequifier.helpers import PANDAS_TO_TORCH_TYPES
from sequifier.io.actions import decode_action_value
from sequifier.io.batch import ModelEncodedPolicyInputs, SequifierInputs
from sequifier.io.categorical import (
    CategoricalCodec,
    inverse_id_map,
    is_hash_bucket_label,
)
from sequifier.io.preprocessing import normalize_input_values
from sequifier.io.values import domain_scalar
from sequifier.special_tokens import SPECIAL_TOKEN_IDS

DESIRED_RETURN = "__policy_return"
_HISTORY_DTYPES = {
    "bool": torch.bool,
    "float32": torch.float32,
    "int64": torch.int64,
    "uint8": torch.uint8,
}


def encode_value(value, column, config, *, force_raw=False, codecs=None, storage=None):
    mapping = config.id_maps.get(column)
    if not mapping or (not force_raw and config.input_encoding == "model"):
        return value
    if codecs is None:
        codecs = {}
    if isinstance(value, (list, tuple)):
        return [
            encode_value(
                item,
                column,
                config,
                force_raw=force_raw,
                codecs=codecs,
                storage=storage,
            )
            for item in value
        ]
    if storage is None:
        storage = getattr(config, "raw_inputs", None)
    cardinality = storage.cardinality_config if storage else None
    transforms = getattr(config, "transforms", storage)
    labels = getattr(config, "transforms", config)
    label_type = getattr(labels, "categorical_label_types", {}).get(column)
    rule = (cardinality or {}).get(column)
    if (
        force_raw
        and label_type is None
        and not rule
        and value is not None
        and str(value) in mapping
    ):
        return mapping[str(value)]
    if value in SPECIAL_TOKEN_IDS.ids_by_label:
        return SPECIAL_TOKEN_IDS.ids_by_label[value]
    if value is None:
        dtype = pl.Null
    elif isinstance(value, str):
        if (
            rule
            and rule.get("hashing")
            and is_hash_bucket_label(value)
            and value in mapping
        ):
            return mapping[value]
        dtype = pl.String
    elif bins := getattr(transforms, "discretization_config", {}).get(column):
        value = domain_scalar(value, column)
        # Match preprocessing's Float64 edges while keeping integer inputs exact.
        cast_edge = float if isinstance(value, float) else None
        index = bisect_right(bins.thresholds, value, key=cast_edge)
        return SPECIAL_TOKEN_IDS.user_start + index
    elif isinstance(value, (bool, np.bool_)):
        dtype = pl.Boolean
    elif isinstance(value, (int, np.integer)):
        dtype = pl.Int64
    elif label_type and isinstance(value, (float, np.floating)):
        dtype = pl.Float64
    else:
        raise ValueError(f"{column}: expected a string, integer, or boolean category")
    key = (column, dtype)
    if key not in codecs:
        if cardinality is None and any(
            is_hash_bucket_label(label) for label in mapping
        ):
            raise ValueError(
                f"{column}: raw hashing requires the original cardinality settings"
            )
        codecs[key] = CategoricalCodec(
            mapping,
            dtype,
            rule,
            column=column,
            label_type=label_type,
        )
    return codecs[key].encode(value)


def feedback_ids(interface, column, labels, *, storage=None):
    """Translate executable categorical labels into the input column's vocabulary."""
    if column not in interface.n_classes:
        raise ValueError(f"{column}: categorical feedback requires a categorical input")
    codecs = {}
    ids = tuple(
        encode_value(
            label, column, interface, force_raw=True, codecs=codecs, storage=storage
        )
        for label in labels
    )
    if any(
        not isinstance(i, int) or not 0 <= i < interface.n_classes[column] for i in ids
    ):
        raise ValueError(f"{column}: categorical feedback requires valid input IDs")
    return ids


def target_feedback_ids(interface, column, target, *, storage=None):
    """Index the categorical feedback vocabulary by global target ID."""
    size = interface.n_classes[target]
    if column == target:
        return tuple(range(size))
    hashing = (
        storage.cardinality_config.get(target, {}).get("hashing") if storage else None
    )
    labels = inverse_id_map(
        interface.id_maps.get(target, {}),
        interface.categorical_label_types.get(target),
        hashing,
    )
    named = any(isinstance(v, str) for v in labels.values())
    if interface.id_maps.get(column):
        labels.update(SPECIAL_TOKEN_IDS.labels_by_id)
    return feedback_ids(
        interface,
        column,
        (labels.get(i, "[other]" if named else i) for i in range(size)),
        storage=storage,
    )


@dataclass(frozen=True)
class HistoryRows:
    observations: Sequence[Mapping]
    previous: Sequence
    static: Mapping
    masks: Sequence


def materialize_histories(config, histories, codecs):
    """Build one tensor per column directly in minibatch order."""
    schema = config.input_schema
    if schema is None:
        raise ValueError("Materializing policy windows requires a model input schema")
    histories = list(histories)
    width = config.context_length
    lengths = [len(history.observations) for history in histories]
    batch_size = len(lengths)
    if not batch_size or max(lengths) > width:
        raise ValueError("invalid policy minibatch geometry")
    valid = np.arange(width) >= width - np.asarray(lengths)[:, None]
    slots = np.flatnonzero(valid)
    rows = [row for history in histories for row in history.observations]
    masks = np.asarray(
        [mask for history in histories for mask in history.masks], dtype=bool
    )
    transforms = config.transforms
    prepared = config.input_encoding == "model"
    normalize = prepared or bool(transforms.column_data_types)
    depth_masks = {
        column: depth_mask_metadata_key(name)
        for name, layout in schema.depth_layouts.items()
        for column in layout["columns"]
    }

    def convert(values, key, dtype, feedback=False):
        if key in config.id_maps and (not prepared or feedback):
            values = [
                encode_value(value, key, config, force_raw=feedback, codecs=codecs)
                for value in values
            ]
        array = np.asarray(values)
        if dtype == torch.int64 and array.size and array.dtype.kind not in "iu":
            raise ValueError(f"{key}: expected integer categorical IDs")
        if dtype.is_floating_point and normalize and (not prepared or feedback):
            column_type = transforms.column_data_types.get(key, "")
            if transforms.normalize_real_columns and (
                statistics := transforms.selected_columns_statistics.get(key)
            ):
                array = normalize_input_values(array, statistics, column_type)
            elif column_type.lower() == "float16":
                array = array.astype(np.float16)
        return torch.as_tensor(array).to(dtype)

    # Keep one aligned mask even in fully visible batches so mixed histories
    # collate with the same metadata keys. Attention still includes hidden rows.
    hidden = np.zeros_like(valid)
    hidden[valid] = masks
    features, categorical_storage = {}, {}
    metadata = {"observation_mask": torch.from_numpy(hidden)}
    previous = [action for history in histories for action in history.previous]
    for descriptor in schema.inputs:
        key = descriptor.key
        dtype = _HISTORY_DTYPES[descriptor.dtype]
        if descriptor.role in {"feature", "static_feature"} and (
            column_type := transforms.column_data_types.get(key)
        ):
            storage_dtype = PANDAS_TO_TORCH_TYPES[column_type]
            if dtype.is_floating_point != storage_dtype.is_floating_point:
                raise ValueError(
                    f"{key}: {column_type} conflicts with its model input role"
                )
            if dtype == torch.int64 and storage_dtype != dtype:
                categorical_storage[key] = storage_dtype
            else:
                dtype = storage_dtype
        if key == "attention_valid_mask":
            metadata[key] = torch.from_numpy(valid)
            continue
        if key in config.static_columns:
            payload = convert(
                [history.static[key] for history in histories], key, dtype
            )
        else:
            feedback = key in config.previous_action_inputs
            fill = SPECIAL_TOKEN_IDS.mask if dtype == torch.int64 else 0
            selected = slots
            values: list[Any]
            if feedback:
                field = config.previous_action_inputs[key]
                values = [
                    decode_action_value(action[field], config.actions[field])
                    if action is not None
                    else config.initial_inputs.get(key)
                    for action in previous
                ]
                keep = np.asarray([v is not None for v in values], dtype=bool)
                selected = slots[keep]
                values = [v for v in values if v is not None]
            elif key == INCOMING_ACTION_PRESENT:
                # The fitted category codec consumes integer labels even when
                # the incoming observations are already in model space.
                values = [int(action is not None) for action in previous]
                feedback = True
            else:
                # Depth occupancy and frame validity are observations too.
                keep = ~masks if key in config.observation_columns else None
                if keep is None or keep.all():
                    values = [row[key] for row in rows]
                else:
                    selected = slots[keep]
                    values = [
                        row[key]
                        for row, retain in zip(rows, keep, strict=True)
                        if retain
                    ]
                if key == DESIRED_RETURN and config.return_conditioned and normalize:
                    values = [value / config.returns.scale for value in values]
                    feedback = True
            shape = (batch_size * width, *descriptor.shape[2:])
            if key in depth_masks and not prepared and values:
                mask_key = depth_masks[key]
                chosen_rows = np.searchsorted(slots, selected)
                depth = np.asarray([rows[i][mask_key] for i in chosen_rows])
                if depth.dtype != bool or depth.shape != (len(values), *shape[1:]):
                    raise ValueError(f"{key}: invalid depth mask")
                encoded = torch.zeros(depth.shape, dtype=dtype)
                active = [
                    item
                    for index, row in enumerate(values)
                    for item, flag in zip(row, depth[index], strict=True)
                    if flag
                ]
                if active:
                    encoded[torch.from_numpy(depth)] = convert(
                        active, key, dtype, feedback
                    )
            elif values:
                encoded = convert(values, key, dtype, feedback)
            else:
                encoded = torch.empty((0, *shape[1:]), dtype=dtype)
            if encoded.shape != (len(selected), *shape[1:]):
                raise ValueError(
                    f"{key}: payload shape differs from the execution schema"
                )
            if len(selected) == shape[0]:
                payload = encoded
            else:
                payload = torch.zeros(shape, dtype=dtype)
                if fill and len(selected) != len(slots):
                    payload[slots] = fill
                payload[selected] = encoded
            payload = payload.reshape(batch_size, width, *shape[1:])
        (metadata if descriptor.role == "metadata" else features)[key] = payload
    schema.validate(features, metadata)
    for key, storage_dtype in categorical_storage.items():
        ids = features[key]
        max_id = torch.iinfo(storage_dtype).max
        classes = schema.n_classes.get(key)
        if classes is None or classes - 1 > max_id:
            upper = min(max_id, torch.iinfo(torch.int64).max)
            if (ids < 0).any().item() or (ids > upper).any().item():
                raise ValueError(
                    f"{key}: categorical ID outside the range of {storage_dtype}"
                )
        features[key] = ids.to(storage_dtype)
    input_type = ModelEncodedPolicyInputs if normalize else SequifierInputs
    return input_type(features, metadata)
