"""Materialize policy histories with model input roles and fitted column dtypes."""

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
import torch

from sequifier.config.column_names import INCOMING_ACTION_PRESENT
from sequifier.config.depth_layout import depth_mask_metadata_key
from sequifier.config.policy_config import ResolvedPolicyBinding
from sequifier.helpers import PANDAS_TO_TORCH_TYPES
from sequifier.io.actions import decode_action_value
from sequifier.io.batch import ModelEncodedPolicyInputs, SequifierInputs
from sequifier.io.categorical import (
    CategoricalCodec,
    inverse_id_map,
    is_hash_bucket_label,
)
from sequifier.io.preprocessing import normalize_values, working_precision
from sequifier.io.tensors import transfer_tensor
from sequifier.io.values import domain_scalar, is_media_key, media_array
from sequifier.special_tokens import SPECIAL_TOKEN_ID_VALUES, SPECIAL_TOKEN_IDS

DESIRED_RETURN = "__policy_return"
# Gather in working precision. Only the final model features use fitted dtypes.
_HISTORY_DTYPES = {
    "bool": torch.bool,
    "float32": torch.float64,
    "float64": torch.float64,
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
    storage = storage or getattr(config, "raw_inputs", None)
    transforms = getattr(config, "transforms", config)
    label_type = transforms.categorical_label_types.get(column)
    rule = storage.cardinality_config.get(column) if storage else None
    if value in SPECIAL_TOKEN_IDS.ids_by_label:
        return SPECIAL_TOKEN_IDS.ids_by_label[value]
    if force_raw and not label_type and not rule and value is not None:
        # Older feedback vocabularies store numeric labels as JSON strings.
        if str(value) in mapping:
            value = str(value)
    if value is None:
        dtype = pl.Null
    elif isinstance(value, str):
        if rule and rule.get("hashing") and is_hash_bucket_label(value):
            if value not in mapping:
                raise ValueError(f"{column}: {value!r} is not a fitted hash bucket")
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
        if storage is None and any(is_hash_bucket_label(label) for label in mapping):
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
        bool(hashing),
        column=target,
    )
    named = any(
        isinstance(value, str)
        for token, value in labels.items()
        if token not in SPECIAL_TOKEN_ID_VALUES
    )
    if not interface.id_maps.get(column):
        # A mapping-free feedback input consumes numeric reserved IDs directly.
        labels.update({i: i for i in SPECIAL_TOKEN_ID_VALUES})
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


def _categorical_storage(ids, dtype, key):
    if dtype != torch.int64:
        upper = min(torch.iinfo(dtype).max, torch.iinfo(torch.int64).max)
        if ((ids < 0) | (ids > upper)).any().item():
            raise ValueError(f"{key}: categorical ID outside the range of {dtype}")
    return ids.to(dtype)


class PolicyInputEncoder:
    """Apply one resolved binding to dense tensors and row-based histories.

    Dense tensors supply fitted categorical IDs and raw real values. Prepared
    rows already carry model observations, but actions and returns always
    arrive in domain units.
    """

    def __init__(self, config: ResolvedPolicyBinding):
        schema = config.input_schema
        if schema is None:
            raise ValueError(
                "Materializing policy windows requires a model input schema"
            )
        self.config = config
        self.schema = schema
        self.codecs = {}
        self.observations = set(config.observation_columns)
        self.static = set(config.static_columns)
        self.depth_masks = {
            column: depth_mask_metadata_key(name)
            for name, layout in schema.depth_layouts.items()
            for column in layout["columns"]
        }
        transforms = config.transforms
        self.statistics = (
            transforms.selected_columns_statistics
            if transforms.normalize_real_columns
            else {}
        )
        self.dtypes = {}
        self.images, self.masks = [], []
        for item in schema.inputs:
            if item.role in {"image", "metadata"}:
                if item.key in self.observations:
                    keys = self.images if item.role == "image" else self.masks
                    keys.append(item.key)
                continue
            column_type = transforms.column_data_types.get(item.key, item.dtype)
            dtype = PANDAS_TO_TORCH_TYPES[column_type]
            if dtype.is_floating_point != (item.dtype in {"float32", "float64"}):
                raise ValueError(
                    f"{item.key}: {column_type} conflicts with its model input role"
                )
            self.dtypes[item.key] = dtype
        # A reset is filled in model units, after scaling the recorded actions.
        self.fills = {}
        for key, value in config.feedback_initial_values.items():
            if value is None:
                continue
            if key in self.statistics:
                value = normalize_values(value, self.statistics[key])
            else:
                value = encode_value(
                    value, key, config, force_raw=True, codecs=self.codecs
                )
            self.fills[key] = value
        flag = INCOMING_ACTION_PRESENT
        self.presence = (0, 1)
        if flag in config.id_maps:
            kind = transforms.categorical_label_types.get(flag)
            labels = ("0", "1") if kind == "str" else (0, 1)
            self.presence = tuple(
                token for _, token in transforms.resolve_labels(flag, labels)
            )

    def encode(self, inputs: SequifierInputs, *, input_encoding=None, checks=None):
        """Encode a dense history without changing its feature or mask tensors."""
        if input_encoding == "model" or isinstance(inputs, ModelEncodedPolicyInputs):
            return inputs
        features, metadata = dict(inputs.inputs), dict(inputs.metadata)
        valid = inputs.attention_valid_mask
        hidden = metadata.get("observation_mask")
        if hidden is None:
            hidden = torch.zeros_like(valid)
        elif hidden.dtype != torch.bool or hidden.shape != valid.shape:
            raise ValueError("observation_mask must be bool [batch, context_length]")
        metadata["observation_mask"] = valid & hidden
        visible = valid & ~hidden
        for key in self.masks:
            metadata[key] = metadata[key] & visible.unsqueeze(-1)
        for key in self.images:
            features[key] = features[key].masked_fill(
                ~visible[:, :, None, None, None, None], 0
            )

        # Without a presence flag, every supplied feedback value is explicit.
        present = valid
        if INCOMING_ACTION_PRESENT in features:
            flag = features[INCOMING_ACTION_PRESENT]
            if INCOMING_ACTION_PRESENT in self.config.id_maps:
                flag = flag.long()
            no, yes = self.presence
            absent = flag == no if no is not None else torch.zeros_like(valid)
            present = flag == yes if yes is not None else torch.zeros_like(valid)
            if not (~valid | (absent ^ present)).all().item():
                raise ValueError(
                    f"{INCOMING_ACTION_PRESENT}: expected a 0/1 flag or its fitted categorical ID"
                )
            present = valid & present
        encoded = self._encode(features, metadata, visible, present)
        if checks is not None:
            for value in encoded.inputs.values():
                if value.is_floating_point():
                    checks.require(
                        value.isfinite().all(),
                        "frozen input transforms produced non-finite values",
                    )
        return encoded

    def _encode(self, features, metadata, visible, present, *, prepared=False):
        config = self.config
        valid = metadata["attention_valid_mask"]
        for key, dtype in self.dtypes.items():
            raw = features[key]
            observation = key in self.observations
            static = key in self.static
            if dtype.is_floating_point:
                value = raw
                if not prepared or not (observation or static):
                    if key == DESIRED_RETURN and config.return_conditioned:
                        value = working_precision(value) / config.returns.scale
                    if key in self.statistics:
                        value = normalize_values(value, self.statistics[key])
                value = transfer_tensor(value, raw.device, dtype)
            else:
                if (
                    raw.is_floating_point()
                    or raw.is_complex()
                    or raw.dtype == torch.bool
                ):
                    raise ValueError(f"{key}: expected integer categorical IDs")
                value = raw.long()
            if key in self.depth_masks:
                value = value.masked_fill(~metadata[self.depth_masks[key]], 0)
            elif not static:
                selected = visible if observation else valid
                if key in config.feedback:
                    selected = present
                fill = self.fills.get(
                    key, 0 if dtype.is_floating_point else SPECIAL_TOKEN_IDS.mask
                )
                value = value.masked_fill(~selected, fill)
                if fill:
                    value = value.masked_fill(~valid, 0)
            features[key] = (
                value
                if dtype.is_floating_point
                else _categorical_storage(value, dtype, key)
            )
        return ModelEncodedPolicyInputs(features, metadata)

    def _convert(self, key, values, dtype):
        if is_media_key(key):
            return torch.from_numpy(media_array(key, values))
        if key in self.config.id_maps and key != INCOMING_ACTION_PRESENT:
            values = [
                encode_value(
                    value,
                    key,
                    self.config,
                    force_raw=key in self.config.feedback,
                    codecs=self.codecs,
                )
                for value in values
            ]
        array = np.asarray(values)
        if dtype == torch.int64 and array.size and array.dtype.kind not in "iu":
            raise ValueError(f"{key}: expected integer categorical IDs")
        return torch.as_tensor(array).to(dtype)

    def _payload(self, item, values, selected, observed):
        """Scatter one column, skipping unoccupied depth slots before encoding."""
        key = item.key
        dtype = _HISTORY_DTYPES[item.dtype]
        shape = (*selected.shape, *item.shape[2:])
        if not values:
            return torch.zeros(shape, dtype=dtype)
        if key in self.depth_masks and self.config.input_encoding == "raw":
            masks = np.asarray([row[self.depth_masks[key]] for row in observed])
            if masks.dtype != bool or masks.shape != (len(values), *shape[2:]):
                raise ValueError(f"{key}: invalid depth mask")
            children = np.asarray(values, dtype=object)
            if children.shape != masks.shape:
                raise ValueError(f"{key}: depth values must match the depth mask")
            active = children[masks.nonzero()].tolist()
            encoded = torch.zeros(masks.shape, dtype=dtype)
            encoded[torch.from_numpy(masks)] = self._convert(key, active, dtype)
        else:
            encoded = self._convert(key, values, dtype)
        if encoded.shape != (len(values), *shape[2:]):
            raise ValueError(f"{key}: payload shape differs from the execution schema")
        if len(values) == selected.numel():
            return encoded.reshape(shape)
        payload = torch.zeros(shape, dtype=dtype)
        payload[selected] = encoded
        return payload

    def materialize(self, histories):
        """Gather observed values and incoming actions into one left-padded batch."""
        config = self.config
        prepared = config.input_encoding == "model"
        histories = list(histories)
        width = config.context_length
        lengths = [len(history.observations) for history in histories]
        if not lengths or max(lengths) > width:
            raise ValueError("invalid policy minibatch geometry")
        valid = torch.arange(width) >= width - torch.tensor(lengths)[:, None]
        rows = [row for history in histories for row in history.observations]
        masks = [mask for history in histories for mask in history.masks]
        hidden = torch.zeros_like(valid)
        hidden[valid] = torch.tensor(masks, dtype=torch.bool)
        visible = valid & ~hidden
        observed = [row for row, mask in zip(rows, masks, strict=True) if not mask]
        previous = [action for history in histories for action in history.previous]
        present = torch.zeros_like(valid)
        if config.uses_incoming_actions:
            present[valid] = torch.tensor(
                [action is not None for action in previous], dtype=torch.bool
            )
        actions = [action for action in previous if action is not None]
        metadata = {"observation_mask": hidden, "attention_valid_mask": valid}
        features = {}
        for item in self.schema.inputs:
            key = item.key
            if key == "attention_valid_mask":
                continue
            if key in self.static:
                features[key] = self._convert(
                    key, [h.static[key] for h in histories], _HISTORY_DTYPES[item.dtype]
                )
                continue
            if key == INCOMING_ACTION_PRESENT:
                values = [self.presence[bit] for bit in present[valid].tolist()]
                if None in values:
                    raise ValueError(
                        f"{key}: no fitted ID for the incoming-action flag"
                    )
                selected = valid
            elif key in config.feedback:
                field = config.feedback[key].action
                values = [
                    decode_action_value(action[field], config.actions[field])
                    for action in actions
                ]
                selected = present
            elif key in self.observations:
                values = [row[key] for row in observed]
                selected = visible
            else:
                values = [row[key] for row in rows]
                selected = valid

            destination = metadata if item.role == "metadata" else features
            destination[key] = self._payload(item, values, selected, observed)
        inputs = self._encode(features, metadata, visible, present, prepared=prepared)
        self.schema.validate(inputs.inputs, inputs.metadata)
        return inputs
