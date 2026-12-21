"""Episode-local operations for policy preprocessing. File handles are opened on demand."""

import multiprocessing
from dataclasses import dataclass

import polars as pl
import pyarrow as pa
from loguru import logger

from sequifier.config.column_names import INCOMING_ACTION_PRESENT
from sequifier.config.depth_layout import (
    DepthLayoutRegistryModel,
    depth_mask_metadata_key,
)
from sequifier.config.policy_config import ResolvedPolicyBinding
from sequifier.io.episode_corpus import EpisodeMetadata, episode_metadata
from sequifier.io.feature_fitting import (
    FeatureStatistics,
    FittedColumns,
    FittingRules,
    cast_input_columns,
    preserve_executed_actions,
)
from sequifier.io.preprocess_pool import ordered_worker_results
from sequifier.io.sequence import seed_metadata
from sequifier.io.window_placement import (
    SPLIT_VALUE_COLUMN,
    SplitWindowPlan,
    cutoff_intervals,
    indexed_ranges,
)
from sequifier.special_tokens import SPECIAL_TOKEN_IDS
from sequifier.trajectory.export import episode_table
from sequifier.trajectory.row_layout import TrajectoryRowLayout
from sequifier.trajectory.table_schema import cast_episode_table
from sequifier.trajectory.tables import REWARD_COLUMN, TRANSITION_FLAGS

# Each spawned process owns one pass and one set of read-only source references.
_worker = None
_sources = ()


def _start_pass(worker, sources):
    global _worker, _sources
    _worker, _sources = worker, sources


def _process_job(job):
    return _run_job(_worker, _sources, job)


def _run_job(worker, sources, job):
    index, argument = job
    source = sources[index]
    try:
        return worker(source, argument)
    except Exception:
        logger.error(
            f"{type(worker).__name__} failed for sequence {source.sequence_id}"
        )
        raise


def episode_results(worker, sources, jobs, requested):
    if not jobs:
        return
    count = min(requested or multiprocessing.cpu_count(), len(jobs))
    if count == 1:
        for job in jobs:
            yield _run_job(worker, sources, job)
        return
    yield from ordered_worker_results(
        count, _process_job, jobs, initializer=_start_pass, args=(worker, sources)
    )


@dataclass
class EpisodeAudit:
    ordinal: int
    record: EpisodeMetadata
    usable: int | None
    bounds: list | None
    retained_fields: set[str]
    assigned: int | None = None


@dataclass
class PolicyFit:
    policy: ResolvedPolicyBinding
    layout: TrajectoryRowLayout
    layouts: DepthLayoutRegistryModel
    features: list
    actions: list
    feedback: list
    static: list
    columns: list
    types: dict
    rules: FittingRules
    plan: SplitWindowPlan
    all_data: bool
    source_types: dict

    def table(self, source, episode):
        table = episode_table(source.sequence_id, episode, self.layout, self.policy)
        schema = pa.schema(
            [
                pa.field(field.name, self.source_types.get(field.name, field.type))
                for field in table.schema
            ]
        )
        return cast_episode_table(table, schema)

    def cast_inputs(self, rows, fitted: FittedColumns | None = None):
        if not self.types:
            return rows
        # Integer action dtypes apply to encoded IDs. The binding defines the labels.
        labels = set(self.actions + self.feedback).intersection(
            self.rules.categorical or ()
        )
        columns = [name for name in rows.columns if name not in labels]
        return cast_input_columns(
            rows,
            columns,
            self.types,
            fitted.discretization if fitted else None,
            label_types=fitted.label_types if fitted else None,
        )

    def feature_schema(self, schema, fitted: FittedColumns | None = None):
        rows = _action_features(
            pl.from_arrow(schema.empty_table()), self.policy, self.layout.actions
        )
        return self.cast_inputs(rows, fitted).schema

    def observe(self, table, episode, audit):
        length = audit.usable + 1
        if not self.all_data and audit.assigned is None:
            length = min(
                length, self.plan.training_length(len(table), bounds=audit.bounds)
            )
        rows = pl.from_arrow(table.slice(0, length))
        static = rows.head(1)
        context = episode.initial_context(self.policy.context_length)
        if length > 1 and context:
            # Seed rows inform the first decision but own no targets or static data.
            prefix = [
                self.layout.row(
                    {},
                    step.observation if not step.masked else {},
                    {},
                    action=step.previous_action,
                    masked=step.masked,
                )
                for step in context
            ]
            rows = pl.from_dicts(prefix, schema=rows.schema).vstack(rows)
        rows = _action_features(rows, self.policy, self.layout.actions)
        features_fit = FeatureStatistics()
        for frame, selected in (
            (rows.filter(~pl.col(self.layout.mask_column)), self.features),
            (rows, [*self.actions, *self.feedback, INCOMING_ACTION_PRESENT]),
            (static, self.static),
        ):
            if frame.is_empty():
                continue
            selected = [name for name in selected if name in self.columns]
            for name in selected:
                if self.layouts.is_deep_column(name):
                    mask_key = depth_mask_metadata_key(
                        self.layouts.column_to_layout[name]
                    )
                    column = frame[name]
                    depth_layout = self.layouts.layout_for_column(name)
                    values = _valid_depth_values(
                        column, frame[mask_key].to_list(), depth_layout
                    )
                    dtype = column.dtype
                    if not isinstance(dtype, (pl.List, pl.Array)):
                        raise ValueError(
                            f"{name}: depth values require a list or array"
                        )
                    feature = pl.Series(name, values, dtype=dtype.inner).to_frame()
                elif frame[name].dtype.is_nested():
                    raise ValueError(
                        f"{name}: structured features require depth_layouts or metadata_config_path"
                    )
                else:
                    feature = frame.select(name)
                feature = feature.drop_nulls()
                if feature.is_empty():
                    continue
                features_fit.observe(self.cast_inputs(feature), [name], self.rules)
        return features_fit

    def __call__(self, source, audit):
        episode = source.load()
        return self.observe(self.table(source, episode), episode, audit)


def _episode_bounds(raw, episode, cutoff):
    if cutoff is None:
        return None
    column = cutoff.column
    if column in episode.observations:
        frame = pl.DataFrame({column: episode.observations[column]})
    elif column in episode.static_inputs:
        frame = pl.DataFrame(
            {column: [episode.static_inputs[column]] * (len(episode.actions) + 1)}
        )
    else:
        frame = raw.columns_at(episode.positions, [column])
    values = cutoff.normalize(frame, episode.episode_id)[SPLIT_VALUE_COLUMN]
    if values.null_count():
        raise ValueError("split_column must contain a value for every observation")
    return cutoff_intervals(values.to_numpy(), cutoff.thresholds)


@dataclass
class AuditEpisode:
    fit: PolicyFit
    combined: bool

    def __call__(self, source, ordinal):
        raw = source.read_rows()
        episode = source.load(raw)
        record = episode_metadata(episode, self.fit.policy)
        usable = record.eligible_length
        bounds = (
            _episode_bounds(raw, episode, self.fit.plan.cutoff)
            if usable is not None
            else None
        )
        table = self.fit.table(source, episode)
        retained = {
            field
            for field in (REWARD_COLUMN, *TRANSITION_FLAGS)
            if table[field].null_count < len(table)
        }
        mask_column = self.fit.layout.mask_column
        if mask_column is not None and any(episode.observation_masks):
            retained.add(mask_column)
        audit = EpisodeAudit(ordinal, record, usable, bounds, retained)
        summary = (
            self.fit.observe(table, episode, audit)
            if self.combined and usable is not None
            else None
        )
        return audit, table.schema, summary


@dataclass
class EncodedEpisode:
    rows: pl.DataFrame
    static: pl.DataFrame | None
    views: dict
    trajectory: dict | None


@dataclass
class EncodeEpisode:
    fit: PolicyFit
    schema: pa.Schema
    fitted: FittedColumns
    transforms: dict
    auxiliary: list
    curriculum: tuple[str, ...]
    stored_curriculum: list
    static_payload: list
    omitted: set[str]

    def __call__(self, source, audit):
        fit = self.fit
        mask_column = fit.layout.mask_column
        raw = source.read_rows()
        episode = source.load(raw)
        sequence_id = source.sequence_id
        rows = _action_features(
            pl.from_arrow(cast_episode_table(fit.table(source, episode), self.schema)),
            fit.policy,
            fit.layout.actions,
        )
        extra_columns = list(dict.fromkeys([*self.auxiliary, *self.curriculum]))
        if extra_columns:
            extra = raw.columns_at(episode.positions, extra_columns)
            for name in self.curriculum:
                if not extra[name].dtype.is_integer() or extra[name].null_count():
                    raise ValueError(
                        f"curriculum_column {name!r} requires non-null integers"
                    )
            extra = extra.select(
                *self.auxiliary,
                *(
                    pl.col(name).cast(pl.Int64).alias(stored_name)
                    for name, stored_name in zip(
                        self.curriculum, self.stored_curriculum, strict=True
                    )
                ),
            )
            rows = rows.hstack(extra)
        executed = {
            name: column
            for name, column in fit.layout.actions.items()
            if fit.policy.actions[name].type == "real"
            and (
                self.transforms[column].statistics is not None
                or self.transforms[column].output_dtype != pl.Float64
            )
        }
        rows = preserve_executed_actions(rows, executed)
        rows = self.fitted.fill_initial_feedback(rows)
        rows = fit.cast_inputs(rows, self.fitted)
        rows = rows.with_columns(
            _encoded_observation(rows, name, fit.layouts, transform)
            for name, transform in self.transforms.items()
        )
        rows = rows.with_columns(
            pl.col(name).fill_null(
                SPECIAL_TOKEN_IDS.mask if name in self.fitted.id_maps else 0.0
            )
            for name in fit.actions + fit.feedback
        )
        rows = _mask_features(
            rows, fit.features, self.fitted, fit.layouts, masked=pl.col(mask_column)
        )
        static_row = (
            rows.select("sequenceId", *self.static_payload).head(1)
            if self.static_payload
            else None
        )
        rows = rows.drop(*self.static_payload, *self.omitted)

        first = int(rows["itemPosition"][0])
        values = {name: rows[name].to_numpy() for name in self.stored_curriculum}
        # A prepared split can include the observation before its first target.
        # Keep that row as history without giving the new split its incoming action.
        ranges = fit.plan.ranges(
            first,
            len(rows),
            assigned=audit.assigned,
            bounds=audit.bounds,
            target_start=source.table.ranges[sequence_id][0],
        )
        views = indexed_ranges(ranges, sequence_id, values)
        return EncodedEpisode(
            rows,
            static_row,
            views,
            seed_metadata(episode.context, episode_offset=episode.episode_offset)
            or None,
        )


def _action_features(rows, policy, action_columns):
    return rows.with_columns(
        pl.col(next(iter(action_columns.values())))
        .is_not_null()
        .cast(pl.Float32)
        .alias(INCOMING_ACTION_PRESENT)
    ).with_columns(
        pl.col(action_columns[action]).alias(name)
        for name, action in policy.previous_action_inputs.items()
        if name != action_columns[action]
    )


def matching_action_aliases(fit, fitted, transforms, cardinality):
    """Equal transforms share all incoming actions. The writer records reset differences."""
    aliases = {}
    for alias in fit.feedback:
        binding = fit.policy.feedback[alias]
        action = fit.layout.actions[binding.action]
        # A feedback-only reset token is stored in the sequence's initial_values.
        source = fitted.id_maps.get(action, {})
        feedback = fitted.id_maps.get(alias, {})
        if (
            fitted.col_types[alias] == fitted.col_types[action]
            and source.items() <= feedback.items()
            and (
                feedback.keys() == source.keys()
                or (
                    binding.initial is not None
                    and feedback.keys() - source.keys() == {str(binding.initial)}
                )
            )
            and transforms[alias].statistics == transforms[action].statistics
            and cardinality.get(alias) == cardinality.get(action)
        ):
            aliases[alias] = action
    return aliases


def _mask_features(rows, features, fitted, layouts, *, masked):
    expressions = []
    for name in features:
        fill = SPECIAL_TOKEN_IDS.mask if name in fitted.id_maps else 0
        layout = layouts.layout_for_column(name)
        # A hidden depth item has no occupied slots, even for categorical children.
        value = [0] * layout.max_depth_length if layout else fill
        expressions.append(
            pl.when(masked)
            .then(pl.lit(value, dtype=rows.schema[name]))
            .otherwise(pl.col(name))
            .alias(name)
        )
    for name, layout in layouts.relevant_layouts(features).items():
        key = depth_mask_metadata_key(name)
        expressions.append(
            pl.when(masked)
            .then(pl.lit([False] * layout.max_depth_length, dtype=rows.schema[key]))
            .otherwise(pl.col(key))
            .alias(key)
        )
    rows = rows.with_columns(expressions)
    fitted.validate_stored_reals(rows)
    return rows


def _encoded_observation(rows, name, layouts, transform):
    column = rows[name]
    layout = layouts.layout_for_column(name)
    if layout is None:
        return transform.stored_expression(column, preserve_nulls=True)

    mask_key = depth_mask_metadata_key(layouts.column_to_layout[name])
    masks = rows[mask_key].to_list()
    values = column.to_list()
    flattened = _valid_depth_values(column, masks, layout)
    frame = pl.Series(column.name, flattened, dtype=column.dtype.inner).to_frame()
    encoded = iter(
        frame.select(transform.stored_expression(frame[column.name])).to_series()
    )
    return pl.Series(
        column.name,
        [
            None if value is None else [next(encoded) if valid else 0 for valid in mask]
            for value, mask in zip(values, masks, strict=True)
        ],
        dtype=pl.List(transform.output_dtype),
    )


def _valid_depth_values(column, masks, layout):
    if not isinstance(column.dtype, (pl.List, pl.Array)):
        raise ValueError(f"{column.name}: depth values require a list or array")
    flattened = []
    for value, mask in zip(column.to_list(), masks, strict=True):
        if value is None:
            continue
        if (
            mask is None
            or len(value) != layout.max_depth_length
            or len(mask) != len(value)
        ):
            raise ValueError(
                f"{column.name}: depth values and masks must match depth_layouts"
            )
        flattened.extend(item for item, valid in zip(value, mask, strict=True) if valid)
    return flattened
