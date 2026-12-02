"""Fit and validate frozen policy features over an episode view."""

from copy import deepcopy
from dataclasses import replace

import polars as pl

from sequifier.config.policy_inputs import PolicyFittingSpec
from sequifier.fingerprints import fingerprint
from sequifier.io.feature_fitting import (
    FeatureStatistics,
    FittingRules,
    create_id_map,
    validate_cardinality_values,
    vocabulary_sizes,
)
from sequifier.io.policy_cache import cache_path, read_cache, write_cache
from sequifier.io.policy_window import encode_feature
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
            else [episodes.metadata(i).length for i in range(len(episodes))]
        )
        self.cache_root = None
        self.cache_key = None
        if episodes.entries and not isinstance(config, PolicyFittingSpec):
            corpora = {corpus for corpus, _ in episodes.entries}
            if all(corpus.source_identity for corpus in corpora):
                self.cache_root = episodes.entries[0][0].cache_root
                self.cache_key = fingerprint(
                    {
                        "selection": [
                            (c.source_identity, i) for c, i in episodes.entries
                        ],
                        "lengths": self.lengths,
                        "policy": config.model_dump(mode="json"),
                        "action_order": config.action_columns,
                    }
                )
        self._features_validated = False
        self._validated_statistics = None
        ids = [episodes.metadata(i).episode_id for i in range(len(episodes))]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate episode IDs in fitting view")

    def derived_path(self, kind, settings=None):
        if self.cache_root is None:
            return None
        return cache_path(self.cache_root, kind, [self.cache_key, settings])

    def values(self, episode, length, column):
        if column in episode.static_inputs:
            return [episode.static_inputs[column]]
        # A prefix of N decisions includes the observation reached by decision N.
        values = episode.observations[column][: length + 1]
        masks = episode.observation_masks[: length + 1]
        if any(masks):
            return [
                value for value, masked in zip(values, masks, strict=True) if not masked
            ]
        return values

    def fit_categorical_config(self) -> PolicyFittingSpec:
        """Fit only declared raw categorical features, using the training episodes."""
        if not isinstance(self.config, PolicyFittingSpec):
            raise ValueError("Feature fitting requires a pre-resolution episode view")
        id_maps = self.config.id_maps.copy()
        n_classes = self.config.categorical_n_classes.copy()
        for column in self.config.categorical_columns:
            if column in id_maps or column in n_classes:
                continue
            storage = self.config.raw_inputs
            if storage and column in storage.cardinality_config:
                limits = {column: storage.cardinality_config[column]}
                rules = FittingRules(cardinality=limits, categorical=[column])
                statistics = FeatureStatistics()
                for episode, length in zip(self.episodes, self.lengths, strict=True):
                    values = self.values(episode, length, column)
                    if values:
                        frame = pl.DataFrame({column: values})
                        validate_cardinality_values(frame, limits)
                        statistics.observe(frame, [column], rules)
                maps, _ = statistics.finish(rules)
                id_maps.update(maps)
                n_classes.update(vocabulary_sizes(maps))
                continue
            vocabulary = set()
            for episode, length in zip(self.episodes, self.lengths):
                vocabulary.update(self.values(episode, length, column))
            mapping = create_id_map(vocabulary, column)
            id_maps[column] = mapping
            n_classes[column] = max(mapping.values()) + 1
        return replace(self.config, id_maps=id_maps, categorical_n_classes=n_classes)

    def validate_features(self) -> None:
        if self._features_validated:
            return
        path = self.derived_path("features")
        if read_cache(path) is True:
            self._features_validated = True
            return
        config = self.config
        # Validate held-out values against the fixed training codec before updates.
        for episode, length in zip(self.episodes, self.lengths):
            for column, values in episode.observations.items():
                for value in values[: length + 1]:
                    encode_feature(value, column, config)
            for column, value in episode.static_inputs.items():
                encode_feature(value, column, config)

        self._features_validated = True
        write_cache(path, True)

    def validate_normalization(self, interface):
        """Check fitted transforms at the input columns' stored precision."""
        statistics = interface.selected_columns_statistics
        signature = (interface.normalize_real_columns, statistics)
        if self._validated_statistics == signature:
            return
        path = self.derived_path("normalization", signature)
        if read_cache(path) is True:
            self._validated_statistics = deepcopy(signature)
            return
        from sequifier.io.policy_window import PolicyWindowView, checked_policy_features

        view = PolicyWindowView(self.config)
        for episode, length in zip(self.episodes, self.lengths):
            for step in range(length):
                try:
                    inputs = view.episode_inputs(episode, step, None)
                    checked_policy_features(inputs, interface)
                except ValueError as error:
                    raise ValueError(
                        f"episode {episode.episode_id}, item {episode.first_position + step}: {error}"
                    ) from error
        self._validated_statistics = deepcopy(signature)
        write_cache(path, True)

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
