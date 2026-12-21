"""Arrow column types shared by imported episodes and collected decisions."""

import sys

import pyarrow as pa

from sequifier.io.action_record import action_record_layout
from sequifier.io.values import is_integer, is_media_key, media_array
from sequifier.trajectory.row_layout import ACTION_METADATA
from sequifier.trajectory.tables import (
    GROUP_COLUMN,
    REWARD_COLUMN,
    SEQUENCE_NAME_COLUMN,
    TRANSITION_FLAGS,
)

MAX_FLOAT64_INTEGER = int(sys.float_info.max)


def _float64_value(value, dtype, column):
    if value is None:
        return value
    if pa.types.is_float64(dtype) and is_integer(value):
        if abs(value) > MAX_FLOAT64_INTEGER:
            raise ValueError(f"{column}: integer exceeds the finite float64 range")
        converted = float(value)
        if converted != value:
            raise ValueError(
                f"{column}: integer cannot be represented exactly as float64"
            )
        return converted
    if pa.types.is_list(dtype) or pa.types.is_large_list(dtype):
        return [_float64_value(item, dtype.value_type, column) for item in value]
    if pa.types.is_struct(dtype):
        return {
            name: _float64_value(item, dtype.field(name).type, f"{column}.{name}")
            for name, item in value.items()
        }
    return value


def _checked_array(entries, dtype, column):
    if is_media_key(column):
        return pa.array(
            [
                media_array(column, value).tolist() if value is not None else None
                for value in entries
            ],
            type=dtype,
        )
    dtype = dtype if dtype is not None else pa.infer_type(entries)
    return pa.array(
        [_float64_value(value, dtype, column) for value in entries], type=dtype
    )


def cast_episode_table(table, schema):
    if table.schema == schema:
        return table
    arrays = []
    for field in schema:
        if (
            field.name in {ACTION_METADATA, "__collection"}
            and field.name not in table.column_names
        ):
            arrays.append(pa.nulls(len(table), type=field.type))
            continue
        column = table[field.name]
        arrays.append(
            column
            if column.type == field.type
            else _checked_array(column.to_pylist(), field.type, field.name)
        )
    return pa.Table.from_arrays(arrays, schema=schema)


def _action_type(field):
    if field.type == "real":
        return pa.float64()
    if not field.values:
        raise ValueError("categorical sequence actions require declared values")
    if all(isinstance(label, str) for label in field.values):
        return pa.string()
    if any(isinstance(label, str) for label in field.values):
        raise ValueError(
            "categorical sequence actions cannot mix string and numeric labels"
        )
    if all(is_integer(label) for label in field.values):
        if min(field.values) >= 0 and max(field.values) >= 2**63:
            return pa.uint64()
        return pa.int64()
    return pa.float64()


def _policy_feature_types(policy):
    types = {}
    if policy is None or policy.input_schema is None:
        return types
    for field in policy.input_schema.inputs:
        if field.dtype == "int64":
            # The model accepts token IDs, but sequence files store domain labels.
            continue
        dtype = {
            "float32": pa.float64(),
            "float64": pa.float64(),
            "bool": pa.bool_(),
            "uint8": pa.uint8(),
        }[field.dtype]
        axes = 1 if field.key in policy.static_columns else 2
        for _ in field.shape[axes:]:
            dtype = pa.list_(dtype)
        types[field.key] = dtype
    return types


def sequence_table(values, layout, *, policy=None, collection_type=None):
    """Encode nullable transition columns with the types of their domain fields."""
    types = {
        **_policy_feature_types(policy),
        "sequenceId": pa.int64(),
        "itemPosition": pa.int64(),
        SEQUENCE_NAME_COLUMN: pa.string(),
        GROUP_COLUMN: pa.string(),
        REWARD_COLUMN: pa.float64(),
        **{name: pa.bool_() for name in TRANSITION_FLAGS},
    }
    if layout.mask_column is not None:
        types[layout.mask_column] = pa.bool_()
    if policy is not None:
        types.update(
            (physical, _action_type(policy.actions[name]))
            for name, physical in layout.actions.items()
        )
        auxiliary_types = {"latent": pa.float64(), "component": pa.int64()}
        auxiliary = [
            pa.field(field.key, auxiliary_types[field.kind])
            for field in action_record_layout(policy).fields
            if field.kind in auxiliary_types
        ]
        if auxiliary:
            types[ACTION_METADATA] = pa.struct(auxiliary)
    if collection_type is not None:
        types["__collection"] = collection_type
    return pa.table(
        {
            name: _checked_array(entries, types.get(name), name)
            for name, entries in values.items()
        }
    )
