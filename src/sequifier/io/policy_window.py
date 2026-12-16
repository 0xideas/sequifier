"""Policy alignment over the shared named-tensor and model-window contracts."""

from collections.abc import Mapping, Sequence

from sequifier.config.column_names import INCOMING_ACTION_PRESENT, NEXT_ACTION_OFFSET
from sequifier.config.policy_config import ResolvedPolicyBinding
from sequifier.config.policy_inputs import PolicyEpisodeSpec
from sequifier.helpers import ModelWindowView, StoredWindowLayout, resolve_window_view
from sequifier.io.batch import ModelEncodedPolicyInputs, SequifierInputs
from sequifier.io.policy_materialization import (
    DESIRED_RETURN,
    HistoryRows,
    materialize_histories,
)
from sequifier.io.preprocessing import normalize_values
from sequifier.io.tensors import TensorChecks

PREVIOUS_ACTION = "__policy_previous_action"


def normalize_policy_features(inputs, interface, *, input_encoding=None):
    """Apply transforms to policy histories that still contain raw real values."""
    features = dict(inputs.inputs)
    if input_encoding == "model" or isinstance(inputs, ModelEncodedPolicyInputs):
        return features
    mask = inputs.attention_valid_mask
    if interface.policy.return_conditioned:
        features[DESIRED_RETURN] = (
            features[DESIRED_RETURN] / interface.policy.returns.scale
        )
    for column, statistics in interface.selected_columns_statistics.items():
        if column not in features or not interface.normalize_real_columns:
            continue
        value = normalize_values(features[column], statistics)
        if value.ndim >= 2 and value.shape[:2] == mask.shape:
            valid = mask.reshape(*mask.shape, *([1] * (value.ndim - 2)))
            value = value.masked_fill(~valid, 0.0)
        features[column] = value
    return features


def checked_policy_features(
    inputs, interface, *, input_encoding=None, input_checks=None
):
    features = normalize_policy_features(
        inputs, interface, input_encoding=input_encoding
    )
    checks = input_checks or TensorChecks()
    for name, value in features.items():
        # Schema validation already covers raw values, including masked slots.
        if input_checks is not None and value is inputs.inputs[name]:
            continue
        if value.is_floating_point():
            checks.require(
                value.isfinite().all(),
                "frozen input transforms produced non-finite values",
            )
    if input_checks is None:
        checks.validate()
    return features


def action_index(value, config: PolicyEpisodeSpec) -> int | dict[str, int | float]:
    from sequifier.io.actions import encode_action

    return encode_action(value, config)


def encode_feature(value, column: str, config: PolicyEpisodeSpec):
    from sequifier.io.policy_materialization import encode_value

    return encode_value(value, column, config)


class PolicyWindowView:
    """History ends at row i. The executed action label comes from row i + 1.

    Previous actions are decoder-local IDs at this boundary. They are converted
    to the persisted input vocabulary here; the start token is input-only.
    """

    def __init__(self, config: ResolvedPolicyBinding):
        self.config = config
        self._categorical_codecs = {}
        self.uses_previous = bool(config.previous_action_inputs) or (
            config.input_schema is not None
            and any(
                item.key == INCOMING_ACTION_PRESENT
                for item in config.input_schema.inputs
            )
        )
        self.view = ModelWindowView(config.context_length, "policy", NEXT_ACTION_OFFSET)
        self.resolved = resolve_window_view(
            StoredWindowLayout(
                config.context_length + NEXT_ACTION_OFFSET,
                NEXT_ACTION_OFFSET,
            ),
            self.view,
        )

    def episode_inputs(
        self, episode, step: int, returns, *, history_start=None
    ) -> SequifierInputs:
        return self.batch(
            [self.episode_rows(episode, step, returns, history_start=history_start)]
        )

    def episode_rows(self, episode, step, returns, *, history_start=None):
        """Expose one causal decision from a validated episode in either lifecycle."""
        if self.config.return_conditioned and returns is None:
            from sequifier.io.episode_features import return_labels

            length = episode.return_length(self.config.returns.finite_horizon)
            if length is None:
                raise ValueError("conditioned likelihood requires a known reward tail")
            returns = return_labels(episode, length, self.config.returns.gamma)
        start = max(0, step + 1 - self.config.context_length)
        if history_start is not None:
            start = max(start, history_start)
        budgets = returns[start : step + 1] if returns is not None else None
        return self._episode_slice(episode, start, step, budgets, history_start)

    def _episode_slice(self, episode, start, step, budgets, history_start=None):
        previous = [
            self.previous_action(value)
            for value in episode.incoming_actions[start : step + 1]
        ]
        return self._with_context(
            episode,
            [episode.observation(position) for position in range(start, step + 1)],
            previous,
            budgets,
            list(episode.observation_masks[start : step + 1]),
            prefix_limit=None if history_start is None else max(0, -history_start),
        )

    def previous_action(self, value):
        if value is not None and self.config.previous_action_inputs:
            return action_index(value, self.config)
        return value

    def successor_inputs(self, episode, step: int) -> SequifierInputs:
        return self.batch([self.successor_rows(episode, step)])

    def successor_rows(self, episode, step, returns=None):
        """Read the next observation with its incoming action."""
        start = max(0, step + 2 - self.config.context_length)
        budgets = None
        if self.config.return_conditioned:
            from sequifier.io.episode_features import return_labels
            from sequifier.trajectory.returns import remaining_return

            if returns is None:
                length = episode.return_length(self.config.returns.finite_horizon)
                if length is None:
                    raise ValueError(
                        "conditioned successors require a known reward tail"
                    )
                returns = return_labels(episode, length, self.config.returns.gamma)
            following = remaining_return(
                returns[step],
                episode.transitions.rewards[step],
                self.config.returns.gamma,
            )
            budgets = [*returns[start : step + 1], following]
        return self._episode_slice(episode, start, step + 1, budgets)

    def _with_context(
        self, episode, observations, previous, budgets, masks, *, prefix_limit=None
    ):
        context = episode.context
        needed = self.config.context_length - len(observations)
        if prefix_limit is not None:
            needed = min(needed, prefix_limit)
        if context is not None and needed > 0:
            prefix = context[-needed:]
            observations = [step.observation for step in prefix] + observations
            masks = [step.masked for step in prefix] + masks
            lagged = [step.previous_action for step in prefix]
            previous = [self.previous_action(a) for a in lagged] + previous
            if budgets is not None:
                earlier = []
                remaining = budgets[0]
                for step in reversed(prefix):
                    remaining = step.return_before(remaining, self.config.returns.gamma)
                    earlier.append(remaining)
                budgets = earlier[::-1] + list(budgets)
        return self.rows(
            observations, previous, budgets, episode.static_inputs, masks=masks
        )

    def inputs(
        self,
        observations: Sequence[Mapping],
        previous_actions: Sequence[int | dict[str, int | float] | None],
        desired_returns: Sequence[float] | None,
        static_inputs: Mapping,
        *,
        masks=None,
    ) -> SequifierInputs:
        return self.batch(
            [
                self.rows(
                    observations,
                    previous_actions,
                    desired_returns,
                    static_inputs,
                    masks=masks,
                )
            ]
        )

    def batch(self, histories):
        return materialize_histories(self.config, histories, self._categorical_codecs)

    def rows(
        self,
        observations,
        previous_actions,
        desired_returns,
        static_inputs,
        *,
        masks=None,
    ):
        config = self.config
        if config.return_conditioned:
            if desired_returns is None or len(desired_returns) != len(observations):
                raise ValueError(
                    "return-conditioned histories require one return per observation"
                )
            start = max(0, len(observations) - config.context_length)
            observations = [
                {**row, DESIRED_RETURN: value}
                for row, value in zip(observations[start:], desired_returns[start:])
            ]
        rows = observations[-config.context_length :]
        previous = previous_actions[-config.context_length :]
        masks = (
            masks[-config.context_length :]
            if masks is not None
            else [row.get(config.raw_mask_column, False) for row in rows]
        )
        if len(masks) != len(rows) or any(mask not in (True, False) for mask in masks):
            raise ValueError("Observation masks must align with the history")
        if self.uses_previous and len(previous) != len(rows):
            raise ValueError("lagged actions must align with the observation history")
        return HistoryRows(rows, previous, static_inputs, masks)
