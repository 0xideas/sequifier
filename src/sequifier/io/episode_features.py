"""Fit and validate frozen policy features over an episode view."""

from copy import deepcopy
from dataclasses import replace

import polars as pl

from sequifier.config.policy_inputs import PolicyFittingSpec
from sequifier.io.categorical import categorical_label_type
from sequifier.io.feature_fitting import (
    FeatureStatistics,
    FittingRules,
    validate_cardinality_values,
    vocabulary_sizes,
)
from sequifier.io.policy_materialization import encode_value
from sequifier.io.policy_window import PolicyWindowView
from sequifier.trajectory.returns import return_to_go


def return_labels(episode, length, gamma):
    if episode.transitions is None or episode.transitions.rewards is None:
        raise ValueError("return-conditioned examples require recorded rewards")
    return return_to_go(episode.transitions.rewards[:length], gamma)


class EpisodeFeatures:
    """Selected episode lengths define fitting coverage independently of batching."""

    def __init__(self, episodes, config, lengths=None):
        self.episodes, self.config = episodes, config
        self.lengths = (
            lengths
            if lengths is not None
            else [episodes.metadata(i).eligible_length for i in range(len(episodes))]
        )
        self.selection = [
            [episodes.metadata(i).episode_id, episodes.metadata(i).sequence_id, length]
            for i, length in enumerate(self.lengths)
        ]
        self._features_validated = False
        self._validated_statistics = None

    def values(self, episode, length, column):
        if column in episode.static_inputs:
            return [episode.static_inputs[column]]
        # A prefix of N decisions includes the observation reached by decision N.
        values = episode.observations[column][: length + 1]
        masks = episode.observation_masks[: length + 1]
        context = episode.initial_context(self.config.context_length)
        if context or any(masks):
            prefix = [step.observation[column] for step in context if not step.masked]
            return prefix + [
                value for value, masked in zip(values, masks, strict=True) if not masked
            ]
        return values

    def fit_categorical_config(self) -> PolicyFittingSpec:
        """Fit only declared raw categorical features, using the training episodes."""
        if not isinstance(self.config, PolicyFittingSpec):
            raise ValueError("Feature fitting requires a pre-resolution episode view")
        id_maps = self.config.id_maps.copy()
        n_classes = self.config.categorical_n_classes.copy()
        label_types = self.config.categorical_label_types.copy()
        storage = self.config.raw_inputs
        for column in self.config.categorical_columns:
            if column in id_maps or column in n_classes:
                continue
            limits = storage.cardinality_config if storage else {}
            rules = FittingRules(
                cardinality={column: limits[column]} if column in limits else {},
                categorical=[column],
            )
            statistics = FeatureStatistics()
            for episode, length in zip(self.episodes, self.lengths, strict=True):
                values = self.values(episode, length, column)
                if len(values):
                    frame = pl.DataFrame({column: values})
                    label_types[column] = categorical_label_type(frame.schema[column])
                    validate_cardinality_values(frame, rules.cardinality)
                    statistics.observe(frame, [column], rules)
            maps, _ = statistics.finish(rules)
            if column not in maps:
                raise ValueError(f"cannot fit empty categorical column {column!r}")
            id_maps.update(maps)
            n_classes.update(vocabulary_sizes(maps))
        return replace(
            self.config,
            id_maps=id_maps,
            categorical_n_classes=n_classes,
            categorical_label_types=label_types,
        )

    def validate_features(self) -> None:
        if self._features_validated:
            return
        config = self.config
        # Validate held-out values against the fixed training codec before updates.
        codecs = {}
        columns = [
            name
            for name in config.observation_columns + config.static_columns
            if name in config.id_maps
        ]
        for episode, length in zip(self.episodes, self.lengths):
            for column in columns:
                for value in self.values(episode, length, column):
                    encode_value(value, column, config, codecs=codecs)

        self._features_validated = True

    def _episode_returns(self, episode, length):
        if self.config.return_conditioned:
            return return_labels(episode, length, self.config.returns.gamma)
        return None

    def validate_normalization(self, interface):
        """Check fitted transforms at the input columns' stored precision."""
        statistics = interface.selected_columns_statistics
        signature = (interface.normalize_real_columns, statistics)
        if self._validated_statistics == signature:
            return
        view = PolicyWindowView(self.config)
        for episode, length in zip(self.episodes, self.lengths):
            step = 0
            try:
                returns = self._episode_returns(episode, length)
                for step in range(length):
                    view.episode_inputs(episode, step, returns)
            except ValueError as error:
                raise ValueError(
                    f"episode {episode.episode_id}, item {episode.first_position + step}: {error}"
                ) from error
        self._validated_statistics = deepcopy(signature)

    def normalization_statistics(self):
        """Use the same stable sample moments as supervised preprocessing."""
        statistics = FeatureStatistics()
        columns = self.config.observation_columns + self.config.static_columns
        for episode, length in zip(self.episodes, self.lengths):
            for column in columns:
                if column in self.config.categorical_n_classes:
                    continue
                values = self.values(episode, length, column)
                if len(values):
                    statistics.observe_real(pl.Series(column, values))
        return {
            column: {"mean": values["mean"], "std": values["std"]}
            for column, values in statistics.moments.items()
        }
