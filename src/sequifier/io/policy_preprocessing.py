"""Episode-local operations for policy preprocessing. File handles are opened on demand."""

import multiprocessing
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import pyarrow as pa
from loguru import logger

from sequifier.config.column_names import INCOMING_ACTION_PRESENT
from sequifier.config.depth_layout import (
    DepthLayoutRegistryModel,
    depth_mask_metadata_key,
)
from sequifier.config.policy_config import ResolvedPolicyBinding
from sequifier.config.sequence_import_config import PreparePolicyConfig
from sequifier.io.atomic import atomic_path, write_json_atomic
from sequifier.io.episode_corpus import EpisodeMetadata, episode_metadata
from sequifier.io.feature_fitting import (
    FeatureStatistics,
    FittedColumns,
    FittingRules,
    cast_input_columns,
)
from sequifier.io.indexed_sequences import ROW_GROUP_SIZE, SplitIndexWriter
from sequifier.io.policy_dataset import return_eligibility
from sequifier.io.preprocess_pool import ordered_worker_results
from sequifier.io.sequence import (
    DOMAIN_OBSERVATIONS,
    DOMAIN_STATIC,
    seed_metadata,
    with_domain_record,
)
from sequifier.io.window_placement import (
    SplitWindowPlan,
    cutoff_intervals,
    split_intervals,
)
from sequifier.special_tokens import SPECIAL_TOKEN_IDS
from sequifier.trajectory.export import episode_table
from sequifier.trajectory.row_layout import TrajectoryRowLayout
from sequifier.trajectory.table_schema import cast_episode_table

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
    demonstration: str | None
    bounds: list | None
    split_key: tuple | None = None
    assigned: int | None = None

    @classmethod
    def from_json(cls, values):
        return cls(**{**values, "record": EpisodeMetadata(**values["record"])})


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

    def observe(self, table, audit):
        length = audit.usable + 1
        if not self.all_data and audit.assigned is None:
            bounds = audit.bounds or split_intervals(len(table), self.plan.ratios)
            length = min(length, bounds[0][1])
        rows = _action_features(
            pl.from_arrow(table.slice(0, length)), self.policy, self.layout.actions
        )
        features_fit = FeatureStatistics()
        for frame, selected in (
            (rows.filter(~pl.col(self.layout.mask_column)), self.features),
            (rows.slice(1), self.actions + self.feedback),
            (rows, [INCOMING_ACTION_PRESENT]),
            (rows.head(1), self.static),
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
                    feature = pl.Series(
                        name, values, dtype=column.dtype.inner
                    ).to_frame()
                elif frame[name].dtype.is_nested():
                    raise ValueError(
                        f"{name}: structured features require depth_layouts or metadata_config_path"
                    )
                else:
                    feature = frame.select(name)
                feature = feature.drop_nulls()
                if feature.is_empty():
                    continue
                features_fit.observe(
                    cast_input_columns(
                        feature,
                        [name],
                        {name: self.types[name]} if name in self.types else None,
                    ),
                    [name],
                    self.rules,
                )
        return features_fit

    def __call__(self, source, audit):
        return self.observe(self.table(source, source.load()), audit)


def _episode_bounds(raw, episode, config):
    from sequifier.preprocess import (
        SPLIT_VALUE_COLUMN,
        _add_normalized_split_column,
        _normalized_split_cutoffs,
    )

    cutoffs = _normalized_split_cutoffs(config.split_values)
    if cutoffs is None:
        return None
    column = config.split_column
    if column in episode.observations:
        frame = pl.DataFrame({column: episode.observations[column]})
    elif column in episode.static_inputs:
        frame = pl.DataFrame(
            {column: [episode.static_inputs[column]] * (len(episode.actions) + 1)}
        )
    else:
        frame = raw.columns_at(episode.positions, [column])
    values = _add_normalized_split_column(
        frame, column, config.split_values, episode.episode_id
    )[SPLIT_VALUE_COLUMN]
    if values.null_count():
        raise ValueError("split_column must contain a value for every observation")
    return cutoff_intervals(values.to_numpy(), cutoffs)


@dataclass
class AuditEpisode:
    fit: PolicyFit
    config: PreparePolicyConfig
    combined: bool

    def __call__(self, source, ordinal):
        raw = source.read_rows()
        episode = source.load(raw)
        record = episode_metadata(episode, source, self.fit.policy)
        usable, key = record.length, record.content_key
        if self.fit.policy.return_conditioned:
            usable, key, _ = return_eligibility(episode, self.fit.policy)
        bounds = (
            _episode_bounds(raw, episode, self.config) if usable is not None else None
        )
        audit = EpisodeAudit(ordinal, record, usable, key, bounds)
        if (
            usable is not None
            and self.config.split_method == "between_sequence"
            and len(self.config.splits) > 1
            and not source.prepared
        ):
            audit.split_key = raw.split_key(record.sequence_id)
        table = self.fit.table(source, episode)
        summary = (
            self.fit.observe(table, audit)
            if self.combined and usable is not None
            else None
        )
        return audit, table.schema, summary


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
    workspace: Path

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
        static_path = self.workspace / f"static-{sequence_id}.parquet"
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
        rows = with_domain_record(
            rows, [*fit.features, *fit.layout.actions.values()], DOMAIN_OBSERVATIONS
        )
        rows = with_domain_record(rows, fit.static, DOMAIN_STATIC)
        rows = rows.with_columns(
            pl.col(name).fill_null(value)
            for name, value in fit.policy.initial_inputs.items()
            if name in fit.actions + fit.feedback
        )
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
        if self.static_payload:
            static_row = rows.select(
                "sequenceId",
                *self.static_payload,
                *([DOMAIN_STATIC] if fit.static else []),
            ).head(1)

            with atomic_path(static_path) as temporary:
                static_row.write_parquet(temporary)
            rows = rows.drop(
                self.static_payload + ([DOMAIN_STATIC] if fit.static else [])
            )

        first = int(rows["itemPosition"][0])
        values = {name: rows[name].to_numpy() for name in self.stored_curriculum}
        views = {}
        for split, placement in fit.plan.placements(
            first, len(rows), assigned=audit.assigned, bounds=audit.bounds
        ):
            path = self.workspace / f"view-{sequence_id}-{split}.parquet"
            with atomic_path(path) as temporary:
                index = SplitIndexWriter(temporary)
                try:
                    index.add(
                        sequence_id,
                        placement,
                        placement.curriculum(values, first, sequence_id),
                    )
                    index.flush()
                finally:
                    index.close()
            views[str(split)] = [placement.low, placement.high]
        with atomic_path(self.workspace / f"items-{sequence_id}.parquet") as temporary:
            rows.write_parquet(temporary, row_group_size=ROW_GROUP_SIZE)
        write_json_atomic(
            self.workspace / f"encoded-{sequence_id}.json",
            {
                "first": first,
                "length": len(rows),
                "mask": bool(rows[mask_column].any()),
                "seed": seed_metadata(episode.context),
                "views": views,
            },
        )
        return sequence_id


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


def _mask_features(rows, features, fitted, layouts, *, masked):
    expressions = []
    for name in features:
        column = name
        fill = SPECIAL_TOKEN_IDS.mask if name in fitted.id_maps else 0
        dtype = rows.schema[column]
        value = (
            pl.col(column).list.eval(pl.element() * 0 + fill)
            if layouts.is_deep_column(name)
            else pl.lit(fill)
        )
        expressions.append(
            pl.when(masked & pl.col(column).is_not_null())
            .then(value.cast(dtype))
            .otherwise(pl.col(column))
            .alias(column)
        )
    return rows.with_columns(expressions)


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
