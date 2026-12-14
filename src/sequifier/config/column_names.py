"""Prediction coordinates and reserved names in column declarations."""

NEXT_ACTION_OFFSET = 1
PREDICTION_COORDINATES = (
    "sequenceId",
    "subsequenceId",
    "windowStartOffset",
    "itemPosition",
    "decisionItemPosition",
    "targetItemPosition",
)
ACTION_LOG_PROBABILITY = "action_log_probability"
INCOMING_ACTION_PRESENT = "incomingActionPresent"
TRANSITION_COLUMNS = ("reward", "terminated", "truncated")
ARRIVAL_AUXILIARY_COLUMNS = (*TRANSITION_COLUMNS, "actionMetadata", "__collection")
_STORAGE_COLUMNS = {
    "sequenceName",
    "groupId",
    "actionMetadata",
    "startItemPosition",
    "leftPadLength",
    "rightPadLength",
    "splitStartItemPosition",
    "splitEndItemPosition",
    "targetValidFrom",
    "inputCol",
    "attention_valid_mask",
    "target_valid_mask",
}


def next_item_coordinates(decision_position):
    """Output coordinates for a one-step prediction, scalar or column-wise."""
    target_position = decision_position + NEXT_ACTION_OFFSET
    return {
        "itemPosition": target_position,
        "decisionItemPosition": decision_position,
        "targetItemPosition": target_position,
    }


def validate_column_names(names, field, *, allowed=(), prefixes=()):
    """Reject storage and output names while allowing explicit recorded-field references."""
    reserved = set(PREDICTION_COORDINATES) | _STORAGE_COLUMNS | {ACTION_LOG_PROBABILITY}
    conflicts = sorted(
        name
        for name in names
        if (
            name in reserved
            or name.startswith(
                (
                    "__",
                    "depth_valid_mask:",
                    "depth_occupancy:",
                    "target_depth_valid_mask:",
                )
            )
        )
        and name not in allowed
        and not name.startswith(prefixes)
    )
    if conflicts:
        raise ValueError(f"{field} uses reserved Sequifier column names: {conflicts}")


def normalize_column_dtypes(types, *, temporal_columns=()):
    """Canonicalize explicit storage dtypes for temporal and static inputs."""
    from sequifier.helpers import canonicalize_polars_dtype_name

    normalized = {}
    for name, dtype in (types or {}).items():
        if name in temporal_columns and dtype.startswith(("Date", "Datetime")):
            normalized[name] = dtype
            continue
        try:
            normalized[name] = canonicalize_polars_dtype_name(dtype)
        except ValueError as error:
            raise ValueError(f"column_data_types.{name}: {error}") from error
    return normalized if types is not None else None


def validate_feature_rules(
    categorical, real, static_categorical, static_real, types, cardinality, maps
):
    """Apply the same dtype and cardinality declarations to both feature sets."""
    from sequifier.helpers import is_float_dtype_name, is_integer_dtype_name

    if set(cardinality) & set(maps or ()):
        raise ValueError(
            "cardinality_config cannot be combined with precomputed maps (use_precomputed_maps) for the same columns"
        )
    limits = set(cardinality)
    if limits.intersection([*(real or ()), *static_real]):
        raise ValueError("cardinality_config may only reference categorical columns")
    if categorical and (limits - set(static_categorical)) - set(categorical):
        raise ValueError("cardinality_config columns must be categorical")
    for name in [*(categorical or ()), *static_categorical]:
        if name in (types or {}) and not is_integer_dtype_name(types[name]):
            raise ValueError(
                f"Categorical columns require integer column_data_types: {name}"
            )
    for name in [*(real or ()), *static_real]:
        if name in (types or {}) and not is_float_dtype_name(types[name]):
            raise ValueError(
                f"Real columns require floating-point column_data_types: {name}"
            )
