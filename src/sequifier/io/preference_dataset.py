"""Preference pairs over declared episode sources."""

from dataclasses import dataclass
from functools import cached_property

from sequifier.io.episode_corpus import EpisodeView
from sequifier.io.episode_features import EpisodeFeatures
from sequifier.io.partitioning import split_components


@dataclass(frozen=True)
class PreferenceData:
    training: "PreferenceDataset"
    validation: "PreferenceDataset | None"

    validation_sizes: tuple[int, ...] = ()

    @cached_property
    def contract(self):
        validation = self.validation
        return [
            {"pairs": len(self.training)},
            {
                "pairs": len(validation),
                "episodes": validation.fitting_dataset().selection,
                "selection": [
                    pair.model_dump(mode="json") for pair in validation.pairs
                ],
            }
            if validation is not None
            else None,
        ]

    def fitting_dataset(self):
        return self.training.fitting_dataset()

    def validate(self, interface):
        for partition in (self.training, self.validation):
            if partition is not None:
                fitting = partition.fitting_dataset()
                fitting.validate_features()
                fitting.validate_normalization(interface)


class PreferenceDataset:
    def __init__(self, pairs, corpora, config, *, held_out=False):
        self.pairs, self.corpora, self.config = tuple(pairs), corpora, config
        self.lookup = {}
        for name, data in corpora.items():
            indices = {}
            for i, episode_id in enumerate(data.episode_ids):
                indices[episode_id] = None if episode_id in indices else i
            self.lookup[name] = indices
        self._fitting = None
        for pair in self.pairs:
            for span in (pair.chosen, pair.rejected):
                corpus = self.corpora[span.source]
                index = self.lookup[span.source].get(span.episode_id)
                if index is None:
                    raise ValueError(
                        f"{span.source}: preference span needs one episode named {span.episode_id!r}"
                    )
                if held_out:
                    view = corpus.episodes.indexed_view(index)
                    if view is not None and (
                        view.is_fitting_split
                        or corpus.sequence_ids[index] in view.fitted_sequences
                    ):
                        raise ValueError(
                            f"pair {pair.pair_id}: indexed metadata was fitted on held-out "
                            f"episode {span.source}:{span.episode_id}"
                        )
                if span.end > corpus.lengths[index]:
                    raise ValueError(
                        f"{pair.pair_id}: preference span exceeds eligible episode length"
                    )

    def __len__(self):
        return len(self.pairs)

    def episode(self, span):
        corpus = self.corpora.get(span.source)
        if (
            corpus is not None
            and corpus.exclusions.get(span.episode_id) == "missing_rewards"
        ):
            raise ValueError(
                f"return conditioning requires recorded rewards for episode {span.source}:{span.episode_id}"
            )
        try:
            return self.corpora[span.source].episodes[
                self.lookup[span.source][span.episode_id]
            ]
        except KeyError as exc:
            raise ValueError(
                f"preference references unknown source/episode {span.source}:{span.episode_id}"
            ) from exc

    def fitting_dataset(self):
        if self._fitting is None:
            entries = {}
            for pair in self.pairs:
                for span in (pair.chosen, pair.rejected):
                    index = self.lookup[span.source][span.episode_id]
                    entries[(span.source, span.episode_id)] = self.corpora[
                        span.source
                    ].episodes.entries[index]
            self._fitting = EpisodeFeatures(
                EpisodeView(entries.values()),
                self.config,
            )
        return self._fitting


def prepare_preferences(run, phase, catalog, cache, membership):
    evaluation = phase.data_sources.evaluation
    key = (
        "preferences",
        tuple(ref.source for ref in phase.sources),
        tuple(ref.source for ref in evaluation),
    )
    if key in cache:
        return cache[key]
    config = catalog.config
    corpora = {}

    def select(ref):
        partition = run.partitions.get(ref.source)
        if partition is None:
            return catalog.preference_pairs(run.preferences[ref.source])
        identity = (
            "pairs",
            tuple(partition.sources),
            partition.validation_fraction,
            run.seed,
        )
        if identity not in membership:
            entries = [
                (name, i, pair)
                for name in partition.sources
                for i, pair in enumerate(
                    catalog.preference_pairs(run.preferences[name])
                )
            ]

            def groups(entry):
                pair = entry[2]
                keys = [("context", pair.context_id)]
                if pair.group_id is not None:
                    keys.append(("group", pair.group_id))
                return keys

            subsets = split_components(
                entries, groups, partition.validation_fraction, run.seed
            )
            membership[identity] = tuple(
                {(name, i) for name, i, _ in subset} for subset in subsets
            )
        allowed = membership[identity][int(partition.split == "validation")]
        return [
            pair
            for i, pair in enumerate(
                catalog.preference_pairs(run.preferences[partition.part])
            )
            if (partition.part, i) in allowed
        ]

    pairs = [pair for ref in phase.sources for pair in select(ref)]
    validation = []
    validation_sizes = []
    for ref in evaluation:
        pairs_for_source = select(ref)
        validation.extend(pairs_for_source)
        validation_sizes.append(len(pairs_for_source))
    if not pairs or (evaluation and not validation):
        raise ValueError("Preference views must be nonempty")
    for pair in (*pairs, *validation):
        for span in (pair.chosen, pair.rejected):
            if span.source not in corpora:
                corpora[span.source] = catalog.dataset([span.source])
    result = PreferenceData(
        PreferenceDataset(pairs, corpora, config),
        PreferenceDataset(validation, corpora, config, held_out=True)
        if evaluation
        else None,
        tuple(validation_sizes),
    )
    cache[key] = result
    return result
