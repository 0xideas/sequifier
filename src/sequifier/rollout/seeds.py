"""Resolve a physical seed item independently of prepared window ordering."""

from pathlib import Path

import polars as pl

from sequifier.io.sequence import DOMAIN_OBSERVATIONS, DOMAIN_STATIC, source_fields
from sequifier.trajectory.schema import SeedHistory


def seed_origin(config, sequence, position):
    from sequifier.helpers import normalize_path

    view = getattr(config, "_indexed_view", None)
    dataset = (
        view.manifest_path
        if view is not None and config.input_layout != "raw"
        else normalize_path(config.data_path, config.project_root)
    )
    split = getattr(config, "split", None)
    if split is None and view is not None and config.input_layout != "raw":
        identifier = view.view["view"]
        names = view.metadata().split_names
        if identifier == "predict":
            split = identifier
        elif int(identifier) < len(names):
            split = names[int(identifier)]
    return {
        "dataset": str(Path(dataset).resolve()),
        "split": split,
        "sequenceId": sequence,
        "itemPosition": int(position),
    }


def indexed_history(view, seed, width):
    sequence, position = seed.sequenceId, seed.itemPosition
    bounds = view.split_bounds()
    if str(sequence) not in view.dataset["sequences"] or (
        view.view["view"] != "predict"
        and (
            sequence not in bounds
            or not bounds[sequence][0] <= position < bounds[sequence][1]
        )
    ):
        raise ValueError("Rollout seed coordinate is outside the selected split")
    start = position - width + 1
    if view.view["view"] != "predict":
        for first, stop in view.covered_intervals(sequence, *bounds[sequence]):
            if first <= position < stop:
                start = max(start, first)
                break
        else:
            raise ValueError("Rollout seed coordinate is outside the selected split")
    rows = view.read(sequence, start, position + 1)
    if rows.is_empty() or rows["itemPosition"][-1] != position:
        raise ValueError("Rollout seed coordinate is outside the sequence")
    return rows


def forecast_source_seed(config, sequence, rows, action_columns):
    width = config.window_view.context_length
    if config.static_columns:
        static = (
            pl.scan_parquet(config._indexed_view.static_path)
            .filter(pl.col("sequenceId") == sequence)
            .collect()
        )
        if len(static) != 1:
            raise ValueError(
                "Missing or ambiguous source static values for rollout seed"
            )
        values = static.select(
            source_fields(static, DOMAIN_STATIC, config.static_columns)
        ).row(0, named=True)
    else:
        values = {}
    observations = rows.select(
        source_fields(rows, DOMAIN_OBSERVATIONS, config.input_columns)
    ).to_dicts()
    from sequifier.trajectory.tables import observation_mask

    metadata = config._indexed_view.metadata()
    masks = (
        rows.select(observation_mask(rows, metadata.raw_mask_column))
        .to_series()
        .to_list()
    )
    for name in set(config.input_columns).intersection(action_columns.values()):
        for row in observations:
            if row[name] is None:
                row[name] = (
                    metadata.selected_columns_statistics[name]["mean"]
                    if metadata.normalize_real_columns
                    else 0.0
                )
    targets = config.target_columns
    mapping = {**{field: field for field in action_columns.values()}, **action_columns}
    actions = None
    if targets and set(targets) <= mapping.keys():
        domain = rows.schema[DOMAIN_OBSERVATIONS].to_schema()
        fields = [
            pl.col(DOMAIN_OBSERVATIONS).struct.field(mapping[name]).alias(name)
            if mapping[name] in domain
            else pl.col(mapping[name]).alias(name)
            for name in targets
            if mapping[name] in domain or mapping[name] in rows.columns
        ]
        if len(fields) == len(targets):
            actions = [
                row if all(v is not None for v in row.values()) else None
                for row in rows.select(fields).to_dicts()
            ]
    return SeedHistory.from_rows(
        observations, config.input_columns, width, values, masks, actions
    )
