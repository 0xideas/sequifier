"""CLI policy prediction and environment execution using the shared model lifecycle."""

from collections import deque
from contextlib import contextmanager
from itertools import chain, groupby, islice
from pathlib import Path

import polars as pl
import torch

from sequifier.config.column_names import INCOMING_ACTION_PRESENT, NEXT_ACTION_OFFSET
from sequifier.config.inference_common import inference_image_store
from sequifier.config.policy_infer_config import ResolvedPolicyInferenceConfig
from sequifier.config.policy_inputs import validate_recorded_units
from sequifier.diagnostics import InputError, brief
from sequifier.io.action_record import RecordedActions
from sequifier.io.actions import decode_action, encode_action, validate_seed_feedback
from sequifier.io.inference_workspace import probability_table, publish_inference
from sequifier.io.policy_window import PolicyWindowView
from sequifier.io.sequence import (
    CONTEXT_RECORDS,
    ordered_sequence_rows,
    validate_sequence_ids,
)
from sequifier.rl.checkpoint import load_policy
from sequifier.rl.distributions import action_generator
from sequifier.rl.environment import load_online_adapter
from sequifier.rl.history import PolicyFrame, history_batch
from sequifier.rl.runtime import collect_policy_rollout
from sequifier.rollout.history import numeric_scalar
from sequifier.trajectory.schema import SeedHistory


def load_inference_policy(model, device):
    if model.onnx_schema is None:
        return load_policy(model, device=device)
    from sequifier.rl.onnx_policy import OnnxPolicy

    return OnnxPolicy(model, device)


@publish_inference
def infer_policy(config: ResolvedPolicyInferenceConfig) -> None:
    from sequifier.infer import seed_inference

    seed_inference(config.seed, config.enforce_determinism)
    if config.run.execution.parallel is None:
        policy = load_inference_policy(config._model, config.device)
        spec = policy.config
    else:
        from sequifier.rl.attachment import bind_policy

        policy = None
        spec = bind_policy(config._model.execution, config._model.interface_name)
    if not spec.return_conditioned and config.desired_return is not None:
        raise ValueError("a desired-return input requires a return-conditioned policy")
    required = set(spec.observation_columns + spec.static_columns)
    if spec.return_conditioned and config.desired_return is None:
        required.add(config.desired_return_column)
    with _policy_input_frames(spec, config) as frames:
        first = next((frame for frame in frames if len(frame[0])), None)
        if first is None:
            raise ValueError("policy inference input must be nonempty")
        first_rows, _, _ = first
        if missing := required - set(first_rows.columns):
            raise InputError(
                f"policy inference is missing columns: {brief(sorted(missing))}"
            )
        frames = chain((first,), frames)
        if config.rollout is not None:
            offset = config.rollout.seed_row_index
            for rows, context, info in frames:
                coordinate = config.rollout.seed
                if coordinate is not None:
                    matches = (
                        (rows["sequenceId"] == coordinate.sequenceId)
                        & (rows["itemPosition"] == coordinate.itemPosition)
                    ).arg_true()
                    if not len(matches):
                        continue
                    if len(matches) != 1:
                        raise ValueError("Ambiguous rollout seed coordinate")
                    offset = int(matches[0])
                assert offset is not None
                if offset < len(rows):
                    key = policy_row_key(rows, spec)
                    histories = _decision_histories(
                        [(rows, context, info)],
                        spec,
                        config,
                        key,
                        seed_index=offset,
                    )
                    for _, history, identity in histories:
                        infer_rollout(policy, history, config, identity)
                        return
                offset -= len(rows)
            raise ValueError(
                "policy rollout seed coordinate or seed_row_index is outside the input rows"
            )
        predict_policy(
            policy,
            spec,
            frames,
            config,
            policy_row_key(first_rows, spec),
        )


@contextmanager
def _policy_input_frames(spec, config):
    if config.input_layout == "raw":
        from sequifier.io.prepare_inference import fresh_view_from_raw

        auxiliary = set()
        if (
            spec.return_conditioned
            and config.desired_return is None
            and config.desired_return_column not in spec.static_columns
        ):
            auxiliary.add(config.desired_return_column)
        with fresh_view_from_raw(
            config,
            required_columns=(
                name
                for name in spec.observation_columns
                if name in spec.transforms.column_data_types
            ),
            passthrough_columns=auxiliary - set(spec.observation_columns),
            actions=spec.actions,
            raw_seed=config.rollout is not None,
        ) as view:
            yield _indexed_policy_frames(view, spec, config)
    else:
        yield _indexed_policy_frames(config._indexed_view, spec, config)


def _indexed_policy_frames(view, spec, config):
    metadata = view.metadata()
    provenance = view.dataset.get("provenance", {})
    validate_recorded_units(spec, provenance)
    aliases = provenance.get("action_aliases", {}) | config.action_columns
    recorded = provenance.get("action_columns")
    if (
        recorded
        and not aliases
        and config.rollout is None
        and not spec.uses_incoming_actions
    ):
        recorded = None
    mapping = RecordedActions(
        spec, aliases, recorded, mask_column=metadata.raw_mask_column
    )
    # A same-named observation is never implicitly a recorded action.
    inputs = {*spec.observation_columns, *spec.static_columns}
    action_mapping = {
        name: column for name, column in mapping.columns.items() if column not in inputs
    }

    def sequence_seed(key, first_position):
        record = view.dataset["sequences"][key]
        seed = record.get("trajectory") or provenance.get("sequence_seeds", {}).get(key)
        if not seed or record["position"] != first_position:
            return None
        context = seed.get("context")
        from sequifier.io.prepare_inference import encode_seed_context

        if context and (media is not None or mapping.renames):
            frames = mapping.context(CONTEXT_RECORDS.validate_json(context))
            if media is not None:
                frames = media.complete_context(frames, int(key), first_position)
            context = CONTEXT_RECORDS.dump_json(frames).decode()
        if context and config.rollout is None:
            context = encode_seed_context(context, metadata, spec.observation_columns)
        return {**seed, "context": context}

    raw_columns = set(metadata.indexed_passthrough)
    conflicts = raw_columns.intersection(spec.observation_columns + spec.static_columns)
    if config.rollout is None and conflicts:
        raise InputError(
            f"Policy model inputs are stored as raw auxiliary columns: {brief(sorted(conflicts))}"
        )
    from sequifier.io.indexed_sequences import PREFIX_IMAGE

    static_columns = [
        name
        for name in spec.static_columns
        if name != PREFIX_IMAGE or metadata.indexed_inline_media
    ]
    static = (
        view.scan_static().select("sequenceId", *static_columns).collect()
        if static_columns
        else None
    )
    selected_media = metadata.select_media(
        [
            name
            for name in metadata.image_sources
            if f"__image:{name}" in spec.observation_columns
        ],
        PREFIX_IMAGE in spec.static_columns,
    )
    media = inference_image_store(
        config, metadata.model_copy(update=selected_media), view
    )
    # Inline frames and masks are already present in the policy rows.
    if metadata.indexed_inline_media:
        media = None
    bounds = view.split_bounds()
    predict = view.view["view"] == "predict"
    coordinate = getattr(config.rollout, "seed", None)
    if coordinate is not None:
        from sequifier.rollout.seeds import indexed_history

        rows = indexed_history(
            view, coordinate, spec.context_length, forecast_layout=None
        )
        yield _prepared_frame(
            rows,
            coordinate.sequenceId,
            coordinate.itemPosition,
            static,
            media,
            metadata,
            config,
            decoder=view.decoder,
            action_mapping=action_mapping,
            trajectory=sequence_seed(
                str(coordinate.sequenceId), rows["itemPosition"][0]
            ),
        )
        return
    for key in sorted(view.dataset["sequences"], key=int):
        sequence = int(key)
        if predict:
            yield _prepared_frame(
                view.read(sequence),
                sequence,
                None,
                static,
                media,
                metadata,
                config,
                decoder=view.decoder,
                action_mapping=action_mapping,
                trajectory=sequence_seed(
                    key, view.dataset["sequences"][key]["position"]
                ),
            )
            continue
        if sequence not in bounds:
            continue
        start, end = bounds[sequence]
        for first, stop in view.policy_intervals(
            sequence, start, end, spec.context_length
        ):
            if config.rollout is None:
                # A split owns the arriving target. Predict it from its predecessor.
                owned = max(first, start - 1)
                stop -= 1
                if owned >= stop:
                    continue
            else:
                owned = max(start, first)
            read_start = max(first, owned + 1 - spec.context_length)
            rows = view.read(sequence, read_start, stop)
            yield _prepared_frame(
                rows,
                sequence,
                owned,
                static,
                media,
                metadata,
                config,
                decoder=view.decoder,
                action_mapping=action_mapping,
                trajectory=sequence_seed(key, rows["itemPosition"][0]),
            )


def _prepared_frame(
    rows,
    sequence,
    start,
    static,
    media,
    metadata,
    config,
    *,
    decoder,
    action_mapping,
    trajectory=None,
):
    if static is not None:
        rows = rows.join(
            static.filter(pl.col("sequenceId") == sequence), on="sequenceId"
        )
    validate_sequence_ids(rows)
    if media is not None:
        rows, _ = media.attach_to_rows(sequence, rows)
    from sequifier.trajectory.tables import observation_mask

    mask_column = metadata.raw_mask_column
    if mask_column:
        rows = rows.with_columns(observation_mask(rows, mask_column).alias(mask_column))
    if missing := set(config.action_columns.values()) - set(rows.columns):
        raise InputError(f"Missing recorded action columns: {brief(sorted(missing))}")
    seed = trajectory or {}
    previous = None
    if start is not None and rows["itemPosition"][0] < start:
        previous = rows.filter(pl.col("itemPosition") < start)
        rows = rows.filter(pl.col("itemPosition") >= start)
    return (
        rows,
        previous,
        (action_mapping, mask_column, seed.get("context"), decoder),
    )


def desired_return(config, spec, row, decoder, masked):
    if not spec.return_conditioned:
        return None
    if config.desired_return is not None:
        return config.desired_return
    name = config.desired_return_column
    value = decoder.value(
        row,
        name,
        masked=masked
        and (name in decoder.encoded or name in spec.observation_columns)
        and name not in spec.static_columns,
        concrete=True,
    )
    return numeric_scalar(value, "desired_return")


def infer_rollout(policy, history, config, identity):
    from sequifier.rollout.seeds import seed_origin
    from sequifier.trajectory.sequence_output import (
        publish_inference_rollout,
        trajectory_layout,
    )

    spec = policy.config
    rollout = config.rollout
    seed = SeedHistory.from_rows(
        [dict(frame.observation) for frame in history],
        spec.observation_columns,
        spec.context_length,
        dict(history[-1].static_inputs),
        [frame.masked for frame in history],
        [
            decode_action(frame.previous_action, spec)
            if frame.previous_action is not None
            else None
            for frame in history
        ],
    )
    layout = trajectory_layout(
        seed, spec.action_columns, rollout.output, spec.raw_mask_column
    )
    budget = history[-1].desired_return
    trajectory = collect_policy_rollout(
        policy,
        load_online_adapter(rollout.environment),
        seed,
        rollout,
        rollout.max_steps,
        desired_return=budget,
        seed_returns=[frame.desired_return for frame in history]
        if spec.return_conditioned
        else None,
        action_selection=config.action_selection,
        random_seed=config.seed,
    )
    trajectory.metadata.update(
        {
            "model_path": config.model_paths[0],
            "model_interface": config.model_interface,
            "seed_row_index": rollout.seed_row_index,
            "seed_origin": seed_origin(
                config, identity["sequenceId"], history[-1].step_id
            ),
            "enforce_determinism": config.enforce_determinism,
            "seed": config.seed,
        }
    )
    publish_inference_rollout(trajectory, config, layout)


@torch.no_grad()
def predict_policy(policy, spec, frames, config, row_key):
    spec = spec.model_copy(update={"input_encoding": "model"})
    model = Path(config.model_paths[0]).stem

    histories = _decision_histories(frames, spec, config, row_key)
    batches = _prediction_batches(histories, spec, config)
    if config.run.execution.parallel is None:
        scored = (
            (
                index,
                score_policy_batch(
                    policy,
                    batch,
                    config.action_selection == "deterministic",
                    config.output_probabilities,
                ),
            )
            for index, batch in batches
        )
    else:
        from sequifier.rl.parallel_inference import parallel_prediction_batches

        scored = parallel_prediction_batches(config, batches)

    action_dtypes = {
        name: pl.Series(field.values).dtype
        if field.type == "categorical"
        else pl.Float64
        for name, field in spec.actions.items()
    }
    from sequifier.infer import write_prediction_batches

    def tables():
        for _, batch in scored:
            yield (
                pl.DataFrame([row for row, _ in batch], schema_overrides=action_dtypes),
                {
                    name: probability_table(field.values, [p[name] for _, p in batch])
                    for name, field in spec.actions.items()
                    if config.output_probabilities and field.type == "categorical"
                },
            )

    if not write_prediction_batches(config, model, tables()):
        raise ValueError("Policy inference produced no valid decision rows")


def _prediction_batches(histories, spec, config):
    from sequifier.rl.collection import stream_seed

    size = config.inference_batch_size
    view = PolicyWindowView(spec)
    groups = groupby(enumerate(histories), key=lambda row: row[0] // size)
    for index, group in groups:
        windows, identities = [], []
        for _, (_, history, identity) in group:
            windows.append(tuple(history))
            identities.append(identity)
        inputs = history_batch(spec, windows, window=view)
        yield (
            index,
            (inputs, identities, stream_seed(config.seed, "offline-actions", index)),
        )


@torch.no_grad()
def score_policy_batch(policy, batch, deterministic, probabilities):
    inputs, identities, seed = batch
    actions, scores, conditional = policy.predict_actions(
        inputs.to(policy.device),
        deterministic,
        action_generator(policy.device, seed),
        probabilities=probabilities,
    )
    # Categorical actions already have a complete conditional probability table.
    has_real_action = any(
        field.type == "real" for field in policy.config.actions.values()
    )
    scores = scores.tolist() if scores is not None and has_real_action else None
    conditional = {name: values.tolist() for name, values in conditional.items()}
    rows = []
    for index, (identity, action) in enumerate(zip(identities, actions, strict=True)):
        record = {**identity, **action}
        if scores is not None:
            record["action_log_probability"] = scores[index]
        rows.append(
            (record, {name: values[index] for name, values in conditional.items()})
        )
    return rows


def policy_row_key(data, spec):
    reserved = (
        set(data.columns)
        | set(spec.actions)
        | {str(value) for field in spec.actions.values() for value in field.values}
    )
    key = "__policy_row"
    while key in reserved:
        key += "_"
    return key


def _stored_context_frames(
    payload, row, static, spec, budget, limit, first_action, *, include_commands
):
    context = CONTEXT_RECORDS.validate_json(payload)
    if spec.uses_incoming_actions:
        validate_seed_feedback(
            context,
            first_action,
            limit=limit,
            source=f"Sequence {row['sequenceId']}",
        )
    frames = []
    for i, step in enumerate(islice(reversed(context), limit), 1):
        if budget is not None:
            budget = step.return_before(budget, spec.returns.gamma)
        previous_action = None
        if step.previous_action is not None:
            if include_commands:
                previous_action = encode_action(step.previous_action, spec)
            elif spec.uses_incoming_actions:
                previous_action = {}
        frames.append(
            PolicyFrame(
                tuple(step.observation.items()),
                previous_action,
                tuple(static.items()),
                str(row["sequenceId"]),
                row["itemPosition"] - i,
                budget,
                step.masked,
            )
        )
    return reversed(frames)


def _decision_histories(frames, spec, config, row_key, *, seed_index=None):
    offset = 0
    rollout = config.rollout
    for data, context, info in frames:
        action_columns, mask_column, seed_context, decoder = info
        recorded_actions = any(name in data.columns for name in action_columns.values())
        use_actions = spec.uses_incoming_actions or (
            rollout is not None
            and (recorded_actions or INCOMING_ACTION_PRESENT in data.columns)
        )
        presence_only = (
            rollout is None
            and spec.uses_incoming_actions
            and not spec.previous_action_inputs
            and not recorded_actions
        )
        need_commands = use_actions and not presence_only
        if need_commands and set(action_columns) != set(spec.actions):
            raise ValueError("Incoming action mapping must cover every policy action")
        indexed = data.with_row_index(row_key, offset=offset)
        offset += len(data)
        if context is not None:
            indexed = pl.concat([context, indexed], how="diagonal_relaxed")
        for group in indexed.partition_by("sequenceId", maintain_order=True):
            group = ordered_sequence_rows(group, "itemPosition")
            # Stored history immediately precedes the first physical row, which
            # can be a continuation with a nonzero itemPosition.
            prefix_length = spec.context_length - 1
            if context is not None:
                prefix_length = max(0, prefix_length - len(context))
            if seed_index is not None:
                assert rollout is not None
                selected = group.filter(pl.col(row_key) == seed_index)
                if selected.is_empty():
                    continue
                group = (
                    selected
                    if rollout.seed_history == "current"
                    else group.filter(
                        pl.col("itemPosition") <= selected["itemPosition"][0]
                    ).tail(spec.context_length)
                )
                prefix_length = (
                    spec.context_length - len(group)
                    if rollout.seed_history == "available"
                    else 0
                )
            history = deque(maxlen=spec.context_length)
            for row in group.iter_rows(named=True):
                sequence = row["sequenceId"]
                position = row["itemPosition"]
                previous_action = None
                if presence_only:
                    # A prediction needs only the projection onto the (empty)
                    # feedback fields. Rollout archives require the real action.
                    present = (
                        decoder.action_present(row, ())
                        if INCOMING_ACTION_PRESENT in row
                        else position > 0
                    )
                    previous_action = {} if present else None
                elif need_commands:
                    recorded = decoder.incoming(row, action_columns, spec.actions)
                    if recorded is not None:
                        previous_action = encode_action(recorded, spec)
                if use_actions and position and previous_action is None:
                    raise ValueError(
                        f"Incomplete incoming action at position {position} in sequence {sequence}"
                    )
                masked = bool(row.get(mask_column, False))
                budget = desired_return(config, spec, row, decoder, masked)
                if rollout is not None:
                    current = seed_index is not None and row[row_key] == seed_index
                    observation = {
                        name: decoder.value(row, name, masked=masked, concrete=current)
                        for name in spec.observation_columns
                    }
                    static = {
                        name: decoder.value(row, name, concrete=current)
                        for name in spec.static_columns
                    }
                else:
                    observation = {name: row[name] for name in spec.observation_columns}
                    static = {name: row[name] for name in spec.static_columns}
                if not history and seed_context:
                    history.extend(
                        _stored_context_frames(
                            seed_context,
                            row,
                            static,
                            spec,
                            budget,
                            prefix_length,
                            previous_action,
                            include_commands=rollout is not None or need_commands,
                        )
                    )
                history.append(
                    PolicyFrame(
                        tuple(observation.items()),
                        previous_action,
                        tuple(static.items()),
                        str(sequence),
                        position,
                        budget,
                        masked,
                    )
                )
                if row[row_key] is None:
                    continue
                if seed_index is None or row[row_key] == seed_index:
                    yield (
                        row[row_key],
                        history,
                        {
                            "sequenceId": sequence,
                            "itemPosition": position + NEXT_ACTION_OFFSET,
                        },
                    )
