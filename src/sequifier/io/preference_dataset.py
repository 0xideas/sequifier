"""Preference pairs over declared episode sources."""

from dataclasses import dataclass
from functools import cached_property, lru_cache

import torch

from sequifier.io.episode_corpus import EpisodeView
from sequifier.io.episode_features import EpisodeFeatures
from sequifier.io.partitioning import split_components
from sequifier.io.policy_materialization import DESIRED_RETURN
from sequifier.io.policy_window import PolicyWindowView
from sequifier.trajectory.tables import episode_signatures


def _episode_indices(data):
    indices = {}
    for i, episode_id in enumerate(data.episode_ids):
        indices[episode_id] = None if episode_id in indices else i
    return indices


def _resolve_index(indices, span):
    index = indices.get(span.episode_id)
    if index is None:
        raise ValueError(
            f"{span.source}: preference span needs one episode named {span.episode_id!r}"
        )
    return index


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
                partition.validate_histories()


class PreferenceDataset:
    def __init__(self, pairs, corpora, config, *, held_out=False):
        self.pairs, self.corpora, self.config = tuple(pairs), corpora, config
        self.lookup = {name: _episode_indices(data) for name, data in corpora.items()}
        self._fitting = None
        for pair in self.pairs:
            for span in (pair.chosen, pair.rejected):
                corpus = self.corpora[span.source]
                index = _resolve_index(self.lookup[span.source], span)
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

    def validate_histories(self):
        """Compare only the model-visible history up to each branch's first decision."""
        view = PolicyWindowView(self.config)
        for pair in self.pairs:
            batch = view.batch(
                view.episode_rows(self.episode(span), span.start, None)
                for span in (pair.chosen, pair.rejected)
            )
            for name, values in (batch.inputs | batch.metadata).items():
                # Return labels depend on the outcomes after the branches diverge.
                if name != DESIRED_RETURN and not torch.equal(values[0], values[1]):
                    raise ValueError(
                        f"pair {pair.pair_id}: chosen and rejected histories differ "
                        f"at the first decision for {name!r}"
                    )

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

    @lru_cache(maxsize=None)
    def episode_groups(source):
        data = catalog.dataset([source])
        content = episode_signatures(
            data.episodes.source(i) for i in range(len(data.episodes))
        )
        return data, _episode_indices(data), content

    def groups(pair):
        yield "context", pair.context_id
        if pair.group_id is not None:
            yield "group", pair.group_id
        # Fitting and causal histories use the episode beyond the scored span.
        # A different context name or a nonoverlapping span cannot isolate it.
        for span in (pair.chosen, pair.rejected):
            data, indices, content = episode_groups(span.source)
            index = _resolve_index(indices, span)
            sequence = data.sequence_ids[index]
            yield "sequence", sequence
            if data.group_ids[index] is not None:
                yield "group", data.group_ids[index]
            if sequence in content:
                yield "content", content[sequence]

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

            subsets = split_components(
                entries,
                lambda entry: groups(entry[2]),
                partition.validation_fraction,
                run.seed,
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
    if validation:
        training_groups = {group for pair in pairs for group in groups(pair)}
        for pair in validation:
            for group in groups(pair):
                if group in training_groups:
                    raise ValueError(
                        f"pair {pair.pair_id}: held-out preference shares "
                        f"{group[0]} with training preferences"
                    )
    cache[key] = result
    return result
