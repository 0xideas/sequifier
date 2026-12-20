"""Mergeable feature statistics for tabular data and episode views."""

import json
import warnings
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

import numpy as np
import polars as pl

from sequifier.config.cardinality import CardinalityLimitModel
from sequifier.config.column_names import INCOMING_ACTION_PRESENT
from sequifier.config.depth_layout import depth_mask_metadata_key
from sequifier.config.discretization import DiscretizationRule
from sequifier.diagnostics import InputError, brief
from sequifier.helpers import (
    is_float_dtype_name,
    is_integer_dtype_name,
    validate_categorical_dtype,
)
from sequifier.io.action_record import RecordedActions
from sequifier.io.categorical import (
    HASH_BUCKET_LABEL_PREFIX,
    CategoricalCodec,
    categorical_label_type,
    category_maps,
    inverse_id_map,
    is_hash_bucket_label,
    validate_category_values,
)
from sequifier.io.preprocessing import (
    FittedFeatureTransform,
    _finite_mean_and_std,
    denormalize_values,
    get_combined_statistics,
    normalize_input_values,
)
from sequifier.io.values import DomainValue
from sequifier.special_tokens import SPECIAL_TOKEN_IDS, SPECIAL_TOKEN_LABELS
from sequifier.trajectory.row_layout import ACTION_METADATA
from sequifier.typechecking import beartype


@beartype
def normalize_cardinality_config(
    config: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Convert validated cardinality models into serializable dictionaries."""
    return {
        column: CardinalityLimitModel.model_validate(value).model_dump(
            exclude_none=True
        )
        for column, value in (config or {}).items()
    }


@beartype
def validate_cardinality_columns(
    cardinality_config: Mapping[str, dict[str, Any]],
    data_columns: list[str],
    precomputed_id_maps: Mapping[str, dict[Union[str, int], int]],
) -> None:
    missing = set(cardinality_config) - set(data_columns)
    if missing:
        raise InputError(
            "cardinality_config references columns not present in the data: "
            f"{brief(sorted(missing))}"
        )
    if missing_maps := set(precomputed_id_maps) - set(data_columns):
        raise InputError(
            f"Precomputed maps refer to unknown columns: {brief(sorted(missing_maps))}"
        )
    overlap = set(cardinality_config) & set(precomputed_id_maps)
    if overlap:
        raise InputError(
            "cardinality_config cannot be combined with precomputed maps for the "
            f"same columns: {brief(sorted(overlap))}"
        )


@beartype
def validate_declared_column_roles(
    data_columns: list[str],
    categorical_columns: list[str] | None,
    real_columns: list[str] | None,
) -> None:
    """Ensure explicit semantic declarations refer to processed features."""
    declared = set(categorical_columns or []) | set(real_columns or [])
    unknown = declared - set(data_columns)
    if unknown:
        raise InputError(
            "categorical_columns and real_columns must refer to to-be-processed "
            f"columns. Unknown: {brief(sorted(unknown))}"
        )


def precomputed_map_paths(project_root, columns):
    """Selected feature names are the complete set of map dependencies."""
    directory = Path(project_root) / "configs" / "id_maps"
    paths = {}
    for name in columns or ():
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError(
                f"Expected a feature name in use_precomputed_maps: {name!r}"
            )
        paths[name] = directory / f"{name}.json"
    return paths


def load_precomputed_id_maps(project_root, data_columns, required_maps=None):
    maps = {}
    for name, path in precomputed_map_paths(project_root, required_maps).items():
        if data_columns is not None and name not in data_columns:
            raise ValueError(
                f"{path.name} does not correspond to any column in the data"
            )
        entries = json.loads(path.read_text(), object_pairs_hook=tuple)
        if not isinstance(entries, tuple):
            raise ValueError(f"{path.name}: expected a JSON mapping of labels to IDs")
        mapping, _ = category_maps(entries, column=path.name)
        user_values = [
            value for key, value in mapping.items() if key not in SPECIAL_TOKEN_LABELS
        ]
        if not user_values:
            raise ValueError(
                f"map in {path.name} does not contain any non-reserved values"
            )
        if min(user_values) != SPECIAL_TOKEN_IDS.user_start:
            raise ValueError(
                f"minimum non-reserved value in map {path.name} must be {SPECIAL_TOKEN_IDS.user_start}"
            )
        maps[name] = mapping
    return maps


@beartype
def mask_expression(series: Any, mask_dtype: Any, mask_column: str) -> pl.Expr:
    mask_col = pl.col(mask_column)

    if mask_dtype == pl.Boolean:
        return mask_col

    if mask_dtype.is_numeric():
        if not series.drop_nulls().is_in([0, 1]).all():
            raise ValueError(
                f"Mask column {mask_column} contains inadmissible values not in (0, 1)"
            )
        return mask_col == 1

    raise ValueError(
        f"Column {mask_column} must be boolean or numeric, got {mask_dtype}"
    )


@beartype
def _category_sort_key(value: Any) -> tuple[str, Any]:
    """Provide deterministic ordering, including for defensive mixed-type input."""
    if isinstance(value, (str, int, float, bool)):
        return type(value).__name__, value
    return type(value).__name__, repr(value)


def _reserved_id_map() -> dict[str | int, int]:
    return {
        label: code
        for label, code in SPECIAL_TOKEN_IDS.ids_by_label.items()
        if code != SPECIAL_TOKEN_IDS.mask
    }


def create_id_map(values, column: str) -> dict[str | int, int]:
    """Assign stable IDs to the distinct labels observed across all fitting inputs."""
    if not values:
        raise ValueError(f"cannot fit empty categorical column {column!r}")
    strings = {isinstance(value, str) for value in values}
    if len(strings) > 1:
        raise ValueError(
            f"{column}: mixed string/numeric category labels are ambiguous"
        )
    mapping: dict[str | int, int] = {}
    if True in strings:
        labels = set(values)
        mask = SPECIAL_TOKEN_IDS.labels_by_id[SPECIAL_TOKEN_IDS.mask]
        if mask in labels:
            raise ValueError(f"Found value {mask!r} in {column}, this is invalid")
        mapping.update(_reserved_id_map())
        for label in mapping.keys() & labels:
            warnings.warn(
                f"Found special value {label} in {column}, using its reserved ID"
            )
        labels.difference_update(mapping)
    else:
        if any(value is None or value != int(value) for value in values):
            raise ValueError(f"{column}: categorical numeric labels must be integers")
        labels = {int(value) for value in values}
    mapping.update(
        (label, index)
        for index, label in enumerate(sorted(labels), SPECIAL_TOKEN_IDS.user_start)
    )
    return mapping


@beartype
def _finalize_cardinality_maps(
    id_maps: dict[str, dict[Union[str, int], int]],
    value_counts: dict[str, Counter],
    cardinality_config: Mapping[str, dict[str, Any]],
) -> dict[str, dict[Union[str, int], int]]:
    """Build retained-value maps followed by optional hashing buckets."""
    for column, config in cardinality_config.items():
        retained = []
        if "min_count" in config or "max_categories" in config:
            counts = value_counts.get(column, Counter())
            if not counts:
                raise ValueError(
                    "No unmasked examples found for cardinality-controlled column "
                    f"{column!r}"
                )
            user_counts = {
                value: count
                for value, count in counts.items()
                if value not in SPECIAL_TOKEN_LABELS
            }
            if "min_count" in config:
                retained = [
                    value
                    for value, count in user_counts.items()
                    if count >= int(config["min_count"])
                ]
            else:
                retained = [
                    value
                    for value, _ in sorted(
                        user_counts.items(),
                        key=lambda item: (-item[1], _category_sort_key(item[0])),
                    )[: int(config["max_categories"])]
                ]
        mapping = create_id_map(retained, column) if retained else _reserved_id_map()
        hashing = config.get("hashing")
        if hashing is not None:
            start = SPECIAL_TOKEN_IDS.user_start + len(retained)
            mapping.update(_reserved_id_map())
            mapping.update(
                {
                    f"{HASH_BUCKET_LABEL_PREFIX}{index}]": start + index
                    for index in range(int(hashing["num_buckets"]))
                }
            )
        id_maps[column] = mapping
    return id_maps


@dataclass(frozen=True)
class FittingRules:
    precomputed: dict = field(default_factory=dict)
    cardinality: dict = field(default_factory=dict)
    categorical: list[str] | None = None
    real: list[str] | None = None
    discretization: dict[str, DiscretizationRule] = field(default_factory=dict)


@dataclass
class FeatureStatistics:
    moments: dict[str, dict[str, float]] = field(default_factory=dict)
    vocabularies: dict[str, set] = field(default_factory=dict)
    counts: dict[str, Counter] = field(default_factory=dict)

    def _merge_moments(self, column, count, mean, std):
        previous = self.moments.get(column)
        if previous is not None:
            old_count = int(previous["count"])
            mean, std = get_combined_statistics(
                count, mean, std, old_count, previous["mean"], previous["std"]
            )
            count += old_count
        self.moments[column] = {"count": float(count), "mean": mean, "std": std}

    def observe_real(self, values):
        mean, std = _finite_mean_and_std(values, values.name)
        self._merge_moments(values.name, len(values), mean, std)

    def observe(self, data, columns, rules, *, mask_column=None):
        if mask_column is not None and mask_column in data.columns:
            if INCOMING_ACTION_PRESENT in columns:
                self.observe(data, [INCOMING_ACTION_PRESENT], rules)
                columns = [name for name in columns if name != INCOMING_ACTION_PRESENT]
            data = data.filter(
                ~mask_expression(
                    data[mask_column], data.schema[mask_column], mask_column
                )
            )
        if data.is_empty():
            return
        for name in columns:
            if name in rules.discretization:
                continue
            values = data[name]
            dtype = values.dtype
            categorical = dtype.is_integer() or dtype in (
                pl.String,
                pl.Object,
                pl.Categorical,
                pl.Boolean,
            )
            if name in (rules.categorical or ()) or (
                categorical and name not in (rules.real or ())
            ):
                if name in rules.precomputed and (categorical or dtype.is_float()):
                    continue
                if not categorical:
                    raise ValueError(f"{name}: unsupported categorical dtype {dtype}")
                limit = rules.cardinality.get(name)
                if limit is None:
                    self.vocabularies.setdefault(name, set()).update(
                        values.unique().to_list()
                    )
                elif "min_count" in limit or "max_categories" in limit:
                    self.counts.setdefault(name, Counter()).update(
                        values.drop_nulls().to_list()
                    )
            elif name in rules.cardinality:
                raise ValueError(
                    f"cardinality_config column {name!r} is not categorical"
                )
            elif name in (rules.real or ()) or dtype.is_float():
                if not dtype.is_numeric() or name in rules.precomputed:
                    raise ValueError(
                        f"{name}: real columns require numeric values and cannot have a precomputed map"
                    )
                self.observe_real(values)
            elif not dtype.is_temporal():
                raise ValueError(f"Column {name} has unsupported dtype: {dtype}")

    def merge(self, other):
        for name, values in other.vocabularies.items():
            self.vocabularies.setdefault(name, set()).update(values)
        for name, counts in other.counts.items():
            self.counts.setdefault(name, Counter()).update(counts)
        for name, chunk in other.moments.items():
            self._merge_moments(name, int(chunk["count"]), chunk["mean"], chunk["std"])

    def finish(self, rules):
        maps = dict(rules.precomputed)
        for name, values in self.vocabularies.items():
            maps[name] = create_id_map(values, name)
        return _finalize_cardinality_maps(
            maps, self.counts, rules.cardinality
        ), self.moments


@beartype
def validate_cardinality_values(
    data: pl.DataFrame,
    cardinality_config: Mapping[str, dict[str, Any]],
) -> None:
    """Reject reserved string labels anywhere in cardinality-controlled input."""
    for column, config in cardinality_config.items():
        if column in data.columns:
            validate_category_values(
                data[column], hashing=config.get("hashing") is not None
            )


@beartype
def configured_column_types(
    column_data_types: dict[str, str] | None,
    data_columns: list[str],
) -> dict[str, str] | None:
    if not column_data_types:
        return None

    return {
        name: column_data_types[name]
        for name in data_columns
        if name in column_data_types
    }


@beartype
def cast_input_columns(
    data: pl.DataFrame,
    data_columns: list[str],
    column_data_types: dict[str, str] | None,
    discretization: Mapping | None = None,
    *,
    label_types: Mapping | None = None,
) -> pl.DataFrame:
    """Choose input semantics while retaining precision until encoding."""
    configured = configured_column_types(column_data_types, data_columns)
    if configured is None:
        return data

    casts = []
    for column, target_type in configured.items():
        if discretization and column in discretization:
            continue
        source = data.schema[column]
        nested = isinstance(source, (pl.List, pl.Array))
        values = source.inner if nested else source
        if is_float_dtype_name(target_type):
            # The configured width applies to the stored, possibly standardized value.
            dtype = pl.Float64
        elif values.is_float() and (label_types or {}).get(column) != "float":
            # A fitted float vocabulary can contain fractional domain values.
            # Newly fitted numeric categories must be exact integers.
            labels = data[column].explode() if nested else data[column]
            if (labels != labels.floor()).any():
                raise InputError(
                    f"{column}: categorical numeric labels must be integers"
                )
            dtype = pl.Int64
        else:
            continue
        casts.append(pl.col(column).cast(pl.List(dtype) if nested else dtype))

    if not casts:
        return data

    return data.with_columns(casts)


def vocabulary_sizes(maps):
    return {
        name: max(SPECIAL_TOKEN_IDS.user_start, max(mapping.values()) + 1)
        for name, mapping in maps.items()
    }


def csv_label_schema(label_types, discretization):
    """Parse labels in their fitted domain before CSV type inference."""
    dtypes = {
        "str": pl.String,
        "bool": pl.Boolean,
        "float": pl.Float64,
    }
    # Integer labels may have been fitted from whole-number decimals (1.0).
    # Keep integer tokens exact and let the codec check decimal values.
    return {
        name: dtypes[kind]
        for name, kind in label_types.items()
        if name not in discretization
        and name != INCOMING_ACTION_PRESENT
        and kind != "int"
    }


def action_label_types(actions, columns):
    """Resolve declared labels against the physical action columns of a raw table."""
    aliases = columns or {}
    return {
        aliases.get(name, name): type(field.values[0]).__name__
        for name, field in actions.items()
        if field.values
    }


@dataclass(frozen=True)
class FittedColumns:
    data_columns: list[str]
    id_maps: dict[str, dict[Union[str, int], int]]
    statistics: dict[str, dict[str, float]]
    n_classes: dict[str, int]
    col_types: dict[str, str]
    label_types: dict[str, str] = field(default_factory=dict)
    discretization: dict[str, DiscretizationRule] = field(default_factory=dict)
    action_columns: frozenset[str] = frozenset()
    executed_actions: dict[str, str] = field(default_factory=dict)
    feedback_initial_values: dict[str, DomainValue | None] = field(default_factory=dict)
    raw_columns: frozenset[str] = frozenset()
    require_arrivals: bool = False

    def __post_init__(self):
        # Generation and BERT can feed back IDs absent from the source rows.
        for name, size in self.n_classes.items():
            validate_categorical_dtype(name, self.col_types[name], size - 1)

    @property
    def feedback_columns(self):
        return self.action_columns.union(self.feedback_initial_values)

    def fill_initial_feedback(self, rows):
        """Fill absent commands in input units, before applying the fitted transform."""
        fills = []
        for name, value in self.feedback_initial_values.items():
            if value is None:
                continue
            column = pl.col(name)
            if is_float_dtype_name(self.col_types[name]):
                # The raw table may be narrower than the configured initial value.
                column = column.cast(pl.Float64)
            fills.append(column.fill_null(value))
        return rows.with_columns(fills) if fills else rows

    @classmethod
    def resolve(cls, columns, maps, stats, schema, *, types=None, discretization=None):
        discretization = discretization or {}
        if missing := discretization.keys() - set(columns):
            raise InputError(
                f"discretization_config references unknown or unselected columns: {brief(sorted(missing))}"
            )
        if discretization:
            maps = maps | {name: rule.id_map() for name, rule in discretization.items()}
        overrides = types or {}
        types = {
            name: overrides[name]
            if name in overrides
            else FittedFeatureTransform.inferred_dtype(name, schema[name], maps, stats)
            for name in columns
        }
        for name in columns:
            if (
                name not in maps
                and name not in stats
                and not types[name].startswith(("Date", "Time", "Duration"))
            ):
                raise ValueError(f"No unmasked examples found for column {name!r}.")
        label_types = {name: categorical_label_type(schema[name]) for name in maps}
        label_types.update(dict.fromkeys(discretization, "str"))
        return cls(
            columns,
            maps,
            stats,
            vocabulary_sizes(maps),
            types,
            label_types,
            discretization,
        )

    @classmethod
    def from_metadata(
        cls,
        columns,
        metadata,
        *,
        categorical=None,
        real=None,
        action_columns=(),
        executed_actions=None,
        raw_columns=frozenset(),
        require_arrivals=False,
    ):
        def selected(values):
            return {name: values[name] for name in columns if name in values}

        types = selected(metadata["column_data_types"])
        if missing := set(columns) - types.keys():
            raise InputError(
                f"Frozen metadata lacks column dtypes: {brief(sorted(missing))}"
            )
        maps = selected(metadata["id_maps"])
        classes = selected(metadata["n_classes"])
        if missing := maps.keys() - classes.keys():
            raise InputError(
                f"Frozen metadata lacks vocabulary sizes: {brief(sorted(missing))}"
            )
        fitted = cls(
            columns,
            maps,
            selected(metadata["selected_columns_statistics"]),
            classes,
            types,
            selected(metadata.get("categorical_label_types", {})),
            {
                name: DiscretizationRule.model_validate(rule)
                for name, rule in selected(
                    metadata.get("discretization_config", {})
                ).items()
            },
            action_columns=frozenset(action_columns),
            executed_actions=executed_actions or {},
            feedback_initial_values=selected(
                metadata.get("feedback_initial_values", {})
            ),
            raw_columns=raw_columns.intersection(columns),
            require_arrivals=require_arrivals,
        )

        for name in categorical or ():
            if name not in fitted.id_maps or not is_integer_dtype_name(
                fitted.col_types[name]
            ):
                raise ValueError(
                    f"{name}: declared categorical column disagrees with frozen metadata"
                )
        for name in real or ():
            if name not in fitted.statistics or not is_float_dtype_name(
                fitted.col_types[name]
            ):
                raise ValueError(
                    f"{name}: declared real column disagrees with frozen metadata"
                )
        return fitted

    def column_transform(self, name, raw_dtype, normalize, cardinality):
        dtype = self.col_types[name]
        if name in self.discretization:
            return FittedFeatureTransform.discretized(
                name, dtype, raw_dtype, self.discretization[name]
            )
        if name in self.id_maps:
            codec = CategoricalCodec(
                self.id_maps[name],
                raw_dtype,
                cardinality.get(name),
                column=name,
                label_type=self.label_types.get(name),
            )
            return FittedFeatureTransform(dtype, codec, None)
        # A frozen model may consume numeric values directly, without a fitted transform.
        return FittedFeatureTransform(
            dtype, None, self.statistics.get(name) if normalize else None
        )

    def metadata(self):
        metadata = {
            "id_maps": self.id_maps,
            "categorical_label_types": self.label_types,
            "n_classes": self.n_classes,
            "column_data_types": self.col_types,
            "selected_columns_statistics": {
                column: {"mean": values["mean"], "std": values["std"]}
                for column, values in self.statistics.items()
            },
        }
        if self.discretization:
            metadata["discretization_config"] = {
                name: rule.model_dump() for name, rule in self.discretization.items()
            }
        if self.feedback_initial_values:
            metadata["feedback_initial_values"] = self.feedback_initial_values
        return metadata

    def validate_stored_reals(self, data: pl.DataFrame) -> None:
        """Check model values after masking, normalization and final dtype conversion."""
        for name, dtype in data.schema.items():
            if name not in self.col_types:
                continue
            nested = isinstance(dtype, (pl.List, pl.Array))
            precision = dtype.inner if nested else dtype
            if not precision.is_float():
                continue
            values = data[name].explode() if nested else data[name]
            if not values.is_finite().all(ignore_nulls=False):
                raise InputError(
                    f"{name}: stored values must be finite after conversion to {precision}"
                )

    def transform(
        self,
        data,
        normalize,
        cardinality,
        mask_column=None,
        *,
        input_types=None,
        incoming_actions=(),
        retain_mask=False,
    ):
        flag = INCOMING_ACTION_PRESENT
        feedback = self.feedback_columns
        if feedback or flag in data.columns:
            present = RecordedActions.presence(data, feedback)
            # Supervised windows use position zero as the sole action target mask.
            if self.require_arrivals and ((data["itemPosition"] != 0) & ~present).any():
                raise InputError(
                    f"{flag}: a supervised action can be absent only at itemPosition 0"
                )
            # Discard reset placeholders before checking or encoding labels.
            # Auxiliary action fields retain their original values for replay.
            actions = [
                pl.when(present).then(pl.col(name)).alias(name)
                for name in self.data_columns
                if name in feedback
            ]
            if flag in self.id_maps:
                # The fitted vocabulary can represent binary flags as numeric labels.
                dtype = {"bool": pl.Boolean, "float": pl.Float64, "str": pl.String}.get(
                    self.label_types.get(flag, "int"), pl.Int64
                )
                present = present.cast(pl.Int64).cast(dtype)
            data = data.with_columns(present, *actions)
        data = preserve_executed_actions(data, self.executed_actions)
        data = self.fill_initial_feedback(data)
        data = cast_input_columns(
            data,
            self.data_columns,
            input_types,
            self.discretization,
            label_types=self.label_types,
        )
        validate_cardinality_values(data, cardinality)
        schema = data.schema
        mask = None
        if mask_column is not None:
            if mask_column not in schema:
                raise ValueError(f"mask_column '{mask_column}' not found in input data")
            mask = mask_expression(data[mask_column], schema[mask_column], mask_column)
        expressions = []
        for name in self.data_columns:
            transform = self.column_transform(
                name, schema[name], normalize, cardinality
            )
            dtype = transform.output_dtype
            value = transform.expression(name).cast(dtype)
            hidden = (
                pl.col(name).is_null()
                if name in feedback or name in incoming_actions
                else mask
            )
            if hidden is not None and name != INCOMING_ACTION_PRESENT:
                fill = SPECIAL_TOKEN_IDS.mask if name in self.n_classes else 0
                value = pl.when(hidden).then(pl.lit(fill, dtype=dtype)).otherwise(value)
            expressions.append(value.alias(name))
        encoded = data.with_columns(expressions)
        self.validate_stored_reals(encoded)
        # A transient policy rollout needs the original observations after
        # validating them against the model, including non-invertible codecs.
        data = retain_raw_columns(encoded, data, self.raw_columns)
        if retain_mask and mask_column is not None and mask is not None:
            return data.with_columns(mask.alias(mask_column))
        return data.drop(mask_column) if mask_column is not None else data


def retain_raw_columns(encoded, raw, names):
    if not names:
        return encoded
    return encoded.with_columns(raw[name] for name in names if name in raw.columns)


def encoded_real_actions(actions, columns, dtypes):
    """Select real commands that will also be stored as model features."""
    return {
        name: column
        for name, column in actions.items()
        if column in columns and is_float_dtype_name(dtypes[column])
    }


def preserve_executed_actions(rows, actions):
    """Keep replay values in action units before feature casting or normalization."""
    if not actions:
        return rows
    # Use the real action schema even when one CSV fragment contains only
    # whole numbers or nulls. The feature dtype applies only to model inputs.
    fields = [
        pl.col(column).cast(pl.Float64).alias(name) for name, column in actions.items()
    ]
    if ACTION_METADATA in rows.collect_schema():
        fields.insert(0, pl.col(ACTION_METADATA).struct.field("*"))
    return rows.with_columns(pl.struct(*fields).alias(ACTION_METADATA))


class FeatureDecoder:
    """Project the encoded columns of one storage view back into input space."""

    def __init__(self, metadata, *, action_columns=None):
        # Preserved values use the producer's logical names, even when the
        # consumer binds those physical columns to different actions.
        columns = action_columns or RecordedActions.fitted_columns(
            metadata.arrival_action_columns
        )
        self.recorded_actions = {column: name for name, column in columns.items()}
        # Raw seed features still obey observation and depth masks. Only
        # encoded features need an inverse transform.
        self.features = set(metadata.column_data_types)
        self.encoded = self.features.difference(metadata.indexed_passthrough)
        self.indexed_actions = (
            self.encoded.intersection(self.recorded_actions)
            if metadata.indexed_views
            else set()
        )
        self.statistics = metadata.active_statistics
        self.depth_masks = {
            name: depth_mask_metadata_key(layout)
            for name, layout in metadata.depth_layouts.column_to_layout.items()
        }
        self.inverse = {}
        self.tokens = {}
        for name in self.encoded.intersection(metadata.id_maps):
            hashing = metadata.cardinality_config.get(name, {}).get("hashing")
            self.inverse[name] = inverse_id_map(
                metadata.id_maps[name],
                metadata.categorical_label_types.get(name),
                bool(hashing),
                column=name,
            )
            self.tokens[name] = SPECIAL_TOKEN_LABELS.union(
                label
                for label in metadata.id_maps[name]
                if name in metadata.discretization_config
                or (hashing and is_hash_bucket_label(label))
            )

        # Compare in storage space so rounding a normalized zero cannot turn it
        # into a present action. A passthrough flag already contains zero or one.
        self.presence = {0: False, 1: True}
        name = INCOMING_ACTION_PRESENT
        if name in self.inverse:
            self.presence = {
                code: bool(int(label))
                for code, label in self.inverse[name].items()
                if label in (0, 1, "0", "1")
            }
        elif name in self.encoded and name in self.statistics:
            self.presence = {
                np.asarray(
                    normalize_input_values(
                        value, self.statistics[name], metadata.column_data_types[name]
                    )
                ).item(): bool(value)
                for value in (0, 1)
            }

    @staticmethod
    def error(row, name, reason):
        return ValueError(
            f"sequenceId={row['sequenceId']}, itemPosition={row['itemPosition']}, {name}: {reason}"
        )

    def value(self, row, name, *, masked=False, concrete=False, fitted_ids=None):
        if concrete and masked:
            raise self.error(row, name, "required observation is masked")
        if name not in self.features:
            if concrete and row[name] is None:
                raise self.error(row, name, "required input is missing")
            return row[name]
        mask_key = self.depth_masks.get(name)
        depth_mask = row[mask_key] if mask_key is not None else None
        if depth_mask is not None and not any(depth_mask):
            return [None] * len(depth_mask)
        if masked or row[name] is None:
            if concrete:
                raise self.error(row, name, "required observation is masked or missing")
            return [None] * len(depth_mask) if depth_mask is not None else None

        def scalar(value):
            if name in self.inverse:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or value not in self.inverse[name]
                ):
                    raise self.error(row, name, f"invalid categorical ID {value!r}")
                label = self.inverse[name][value]
                if concrete and label in self.tokens[name]:
                    # Only a model with the same fitted tokens can reuse a bin or
                    # bucket. Numeric vocabularies omit the reserved fallback IDs.
                    if fitted_ids is not None and (
                        value in (SPECIAL_TOKEN_IDS.unknown, SPECIAL_TOKEN_IDS.other)
                        or fitted_ids.get(label) == value
                    ):
                        return label
                    raise self.error(
                        row,
                        name,
                        f"categorical ID {value} ({label!r}) is not invertible. "
                        "No concrete input label can be recovered. Supply the original raw data.",
                    )
                return label
            if value is None:
                raise self.error(row, name, "occupied slot has no value")
            if name in self.encoded and name in self.statistics:
                return denormalize_values(value, self.statistics[name])
            return value

        if depth_mask is not None:
            if len(row[name]) != len(depth_mask):
                raise self.error(
                    row, name, "depth values and mask have different lengths"
                )
            return [
                scalar(v) if occupied else None
                for v, occupied in zip(row[name], depth_mask, strict=True)
            ]
        return scalar(row[name])

    def action_present(self, row, columns):
        if INCOMING_ACTION_PRESENT in row:
            stored = row[INCOMING_ACTION_PRESENT]
            if stored not in self.presence:
                raise self.error(
                    row, INCOMING_ACTION_PRESENT, f"invalid presence {stored!r}"
                )
            return self.presence[stored]
        if not self.indexed_actions.isdisjoint(columns):
            raise self.error(
                row,
                INCOMING_ACTION_PRESENT,
                "missing presence flag for indexed actions",
            )
        return any(row.get(name) is not None for name in columns)

    def incoming(self, row, fields, actions=None):
        """Read a joint arrival action after resolving its stored presence flag."""
        if not self.action_present(row, fields.values()):
            return None

        executed = row.get(ACTION_METADATA) or {}
        result = {}
        for name, column in fields.items():
            if row.get(column) is None:
                raise self.error(row, column, "incomplete incoming action")
            original = self.recorded_actions.get(column, name)
            value = (
                executed[original]
                if column in self.encoded and original in executed
                else self.value(row, column, concrete=True)
            )
            if actions and actions[name].type == "categorical" and actions[name].values:
                labels = actions[name].values
                if value not in labels:
                    raise self.error(
                        row,
                        column,
                        f"{value!r} outside action {name!r} vocabulary. "
                        f"Expected a label of type {type(labels[0]).__name__} "
                        "from the executable vocabulary.",
                    )
            result[name] = value
        return result
