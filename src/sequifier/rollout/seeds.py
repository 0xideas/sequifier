"""Resolve a physical seed item independently of prepared window ordering."""

from pathlib import Path

import polars as pl

from sequifier.config.column_names import INCOMING_ACTION_PRESENT
from sequifier.trajectory.row_layout import ACTION_METADATA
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


def indexed_history(view, seed, context_length, *, forecast_layout):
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
    start = position - context_length + 1
    if view.view["view"] != "predict":
        low, high = bounds[sequence]
        if forecast_layout is None:
            intervals = view.policy_intervals(sequence, low, high, context_length)
        else:
            # Use the same widened windows as indexed forecast inference.
            intervals = view.window_range(
                sequence, low, high, forecast_layout.window_length
            ).covered_intervals()
        for first, stop in intervals:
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
    from sequifier.trajectory.tables import observation_mask

    view = config._indexed_view
    decoder = view.decoder
    metadata = view.metadata()
    static_inputs = {}
    if config.static_columns:
        static = (
            view.scan_static()
            .filter(pl.col("sequenceId") == sequence)
            .select("sequenceId", *config.static_columns)
            .collect()
        )
        if len(static) != 1:
            raise ValueError(
                f"Missing or ambiguous static values for sequenceId={sequence}"
            )
        row = {**static.row(0, named=True), "itemPosition": rows["itemPosition"][-1]}
        static_inputs = {
            name: decoder.value(row, name, concrete=True)
            for name in config.static_columns
        }

    masks = (
        rows.select(observation_mask(rows, metadata.raw_mask_column))
        .to_series()
        .to_list()
    )
    mapping = {**{field: field for field in action_columns.values()}, **action_columns}
    targets = config.target_columns
    has_actions = targets and all(
        name in mapping and mapping[name] in rows.columns for name in targets
    )
    fields = {name: mapping[name] for name in targets} if has_actions else {}
    actions = [] if fields else None
    feedback = {*action_columns.values(), *metadata.feedback_initial_values}
    observations = []
    columns = {"sequenceId", "itemPosition", *config.input_columns, *fields.values()}
    columns.update(
        {INCOMING_ACTION_PRESENT, ACTION_METADATA}.intersection(rows.columns)
    )
    for row, masked in zip(
        rows.select(sorted(columns)).iter_rows(named=True), masks, strict=True
    ):
        if actions is not None:
            actions.append(decoder.incoming(row, fields))
            present = actions[-1] is not None
        else:
            present = decoder.action_present(row, feedback)
            if present and INCOMING_ACTION_PRESENT in config.input_columns:
                raise decoder.error(
                    row,
                    INCOMING_ACTION_PRESENT,
                    "a present seed action requires recorded values for every forecast target",
                )
        observation = {}
        for name in config.input_columns:
            if name in feedback and not present:
                value = metadata.feedback_initial_values.get(name)
                if value is None:
                    # The default reset encodes as zero in model units.
                    value = decoder.statistics.get(name, {}).get("mean", 0.0)
            elif name == INCOMING_ACTION_PRESENT:
                value = float(present)
            else:
                value = decoder.value(
                    row,
                    name,
                    masked=masked and name not in feedback,
                    concrete=True,
                )
            observation[name] = value
        observations.append(observation)
    return SeedHistory.from_rows(
        observations,
        config.input_columns,
        config.window_view.context_length,
        static_inputs,
        masks,
        actions,
    )
