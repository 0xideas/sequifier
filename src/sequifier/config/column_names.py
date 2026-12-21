"""Prediction coordinates and reserved names in column declarations."""

PARAMETER_WRAPPERS = frozenset({"module", "_orig_mod"})
NEXT_ACTION_OFFSET = 1
PREDICTION_COORDINATES = (
    "sequenceId",
    "subsequenceId",
    "windowStartOffset",
    "itemPosition",
)
ACTION_LOG_PROBABILITY = "action_log_probability"
INCOMING_ACTION_PRESENT = "incomingActionPresent"
OBSERVATION_MASK = "__observation_mask"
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


def validate_parameter_columns(names, field):
    """Keep authored and inferred features distinct from model wrapper names."""
    conflicts = sorted(
        name for name in names if any(part in name for part in PARAMETER_WRAPPERS)
    )
    if conflicts:
        raise ValueError(f"{field} uses reserved parameter name fragments: {conflicts}")


def validate_column_names(names, field, *, allowed=(), prefixes=()):
    """Reject storage and output names while allowing explicit recorded-field references."""
    names = tuple(names)
    validate_parameter_columns(names, field)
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
                    "target_observation_mask:",
                    "input_observation_mask:",
                )
            )
        )
        and name not in allowed
        and not name.startswith(prefixes)
    )
    if conflicts:
        raise ValueError(f"{field} uses reserved Sequifier column names: {conflicts}")


def validate_action_columns(columns):
    validate_column_names(columns, "action_columns actions")
    validate_column_names(columns.values(), "action_columns inputs")


def normalize_column_dtypes(types, *, temporal_columns=()):
    """Canonicalize explicit storage dtypes for temporal and static inputs."""
    from sequifier.helpers import canonicalize_polars_dtype_name

    normalized = {}
    for name, dtype in (types or {}).items():
        if name in temporal_columns and (
            dtype in {"Date", "Datetime"}
            or (dtype.startswith("Datetime(") and dtype.endswith(")"))
        ):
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
