"""Indexed episode storage and immutable metadata shared by learning views."""

import hashlib
import json
from dataclasses import asdict, dataclass
from decimal import Decimal

import numpy as np

from sequifier.config.policy_train_config import SequenceSourceConfig
from sequifier.fingerprints import fingerprint
from sequifier.io.episode_cache import EpisodeCache
from sequifier.io.policy_cache import cache_path, read_cache, write_cache
from sequifier.io.policy_window import action_index
from sequifier.io.sequence import SequenceEpisode, register_sequence_name
from sequifier.trajectory.importers import source_episodes
from sequifier.trajectory.sequence_output import sequence_coordinate
from sequifier.trajectory.sources import ResolvedSequenceSource
from sequifier.trajectory.tables import IndexedEpisodeTable, TableEpisodeReference


def _load(source) -> SequenceEpisode:
    if isinstance(source, SequenceEpisode):
        return type(source).model_validate(source.model_dump())
    return source.load()


@dataclass(frozen=True)
class EpisodeMetadata:
    episode_id: str
    sequence_id: int
    group_id: str | None
    length: int
    content_key: str
    fingerprint: str
    first_position: int
    context_size: int
    eligible_length: int | None
    demonstration: str | None
    exclusion: str | None


@dataclass(frozen=True)
class EpisodeRecords:
    """Indexed source readers and metadata for one episode interpretation."""

    sources: tuple
    metadata: tuple[EpisodeMetadata, ...]


def episode_metadata(episode, source, config):
    if set(episode.observations) != set(config.observation_columns) or set(
        episode.static_inputs
    ) != set(config.static_columns):
        raise ValueError(
            "sequence observations/static inputs do not match the policy schema"
        )
    for value in episode.actions:
        action_index(value, config)
    if episode.previous_action is not None:
        action_index(episode.previous_action, config)
    length = len(episode.actions)
    content = getattr(source, "content_key", None) or episode_content_key(episode)
    eligible, demonstration, exclusion = length, content, None
    if config.return_conditioned:
        eligible = episode.return_length(config.returns.finite_horizon)
        if eligible is None:
            missing = episode.transitions is None or episode.transitions.rewards is None
            exclusion = "missing_rewards" if missing else "unknown_return_tail"
            demonstration = None
        else:
            demonstration = episode_content_key(episode, length=eligible)
    return EpisodeMetadata(
        episode.episode_id,
        episode.sequence_id
        if episode.sequence_id is not None
        else sequence_coordinate(episode.episode_id),
        episode.group_id,
        length,
        content,
        fingerprint(episode.model_dump(mode="json", exclude={"sequence_id"})),
        episode.first_position,
        len(episode.context or ()),
        eligible,
        demonstration,
        exclusion,
    )


def episode_projection(reader, policy):
    """Inputs that determine decoded episode rows and action validation."""
    source = reader.source
    context = policy.context_length
    if isinstance(reader.table, IndexedEpisodeTable):
        table = reader.table
        # Complete episodes and leading fragments never trim a left-hand prefix.
        if all(
            low <= table.view.dataset["sequences"][str(seq)]["position"] + 1
            for seq, (low, _) in table.ranges.items()
        ):
            context = None
    return fingerprint(
        {
            "observations": policy.observation_columns,
            "static": policy.static_columns,
            "actions": {
                k: v.model_dump(mode="json") for k, v in policy.actions.items()
            },
            "action_order": policy.action_columns,
            "return_conditioned": policy.return_conditioned,
            "return_horizon": policy.returns.finite_horizon
            if policy.return_conditioned
            else None,
            "encoding": policy.input_encoding,
            "context": context,
            "mask": reader.mask_column or policy.raw_mask_column,
            "mapping": reader.action_mapping,
            "namespace": source.episode_namespace,
            "end": source.episode_end,
            "source_encoding": None if reader.prepared else source.encoding,
        }
    )


def source_metadata(source, readers, policy):
    if not isinstance(source, ResolvedSequenceSource) or not readers:
        return [episode_metadata(_load(reader), reader, policy) for reader in readers]
    reader = readers[0]
    key = episode_projection(reader, policy)
    path = cache_path(source.project_root, "episodes", [source.cache_key, key])
    saved = None
    if isinstance(reader.table, IndexedEpisodeTable):
        saved = reader.table.view.view.get("policy_episodes", {}).get(key)
    if saved is None:
        saved = read_cache(path)
    if saved is not None:
        rows = [EpisodeMetadata(**row) for row in saved]
        if [row.sequence_id for row in rows] != [
            reader.sequence_id for reader in readers
        ]:
            raise ValueError("Policy episode index differs from its source")
        return rows
    rows = [episode_metadata(_load(reader), reader, policy) for reader in readers]
    write_cache(path, [asdict(row) for row in rows])
    return rows


class EpisodeCorpus:
    """Own one bounded decoded cache over immutable source records."""

    def __init__(
        self,
        sources,
        config,
        cache_size=8,
        *,
        cache_owner=None,
        records=None,
        sequence_names=None,
    ):
        sources = tuple(sources)
        resolved = [s for s in sources if isinstance(s, ResolvedSequenceSource)]
        self.cache_root = (
            resolved[0].project_root
            if resolved and len(resolved) == len(sources)
            else None
        )
        self.source_identity = (
            fingerprint([s.cache_key for s in resolved]) if self.cache_root else None
        )
        if cache_size < 1:
            raise ValueError("episode_cache_size must be positive")
        self.cache = (
            cache_owner.episode_cache(cache_size)
            if cache_owner is not None
            else EpisodeCache(cache_size)
        )
        self.records = records if records is not None else self._index(sources, config)
        names = {} if sequence_names is None else sequence_names
        for record in self.records.metadata:
            register_sequence_name(names, record.sequence_id, record.episode_id)

    def _index(self, sources, config):
        readers, records = [], []
        for source in sources:
            if isinstance(source, (SequenceSourceConfig, ResolvedSequenceSource)):
                selected = source_episodes(source, config)
            else:
                selected = [source]
            rows = source_metadata(source, selected, config)
            readers.extend(selected)
            records.extend(rows)
        ids = [row.episode_id for row in records]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate episode ID in policy corpus")
        return EpisodeRecords(tuple(readers), tuple(records))

    def __len__(self):
        return len(self.records.sources)

    def __getitem__(self, index):
        return self.cache.get(index, self._load_episode)

    def _load_episode(self, index):
        source = self.records.sources[index]
        if isinstance(source, TableEpisodeReference):
            return source.load(compact_media=True)
        return _load(source)

    def view(self):
        return EpisodeView([(self, i) for i in range(len(self))])


class EpisodeView:
    """A lightweight ordered partition; storage and metadata remain corpus-owned."""

    def __init__(self, entries):
        self.entries = tuple(entries)

    def __len__(self):
        return len(self.entries)

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __getitem__(self, index):
        corpus, position = self.entries[index]
        return corpus[position]

    def metadata(self, index):
        corpus, position = self.entries[index]
        return corpus.records.metadata[position]

    def source(self, index):
        corpus, position = self.entries[index]
        return corpus.records.sources[position]

    def used_for_fitting(self, index):
        corpus, position = self.entries[index]
        source = corpus.records.sources[position]
        return isinstance(source, TableEpisodeReference) and source.used_for_fitting

    def subset(self, indices):
        return EpisodeView([self.entries[i] for i in indices])

    @classmethod
    def combine(cls, views):
        return cls([entry for view in views for entry in view.entries])


def _canonical(value):
    if isinstance(value, np.ndarray):
        return _canonical(value.tolist())
    if isinstance(value, dict):
        return {key: _canonical(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return ["number", str(Decimal(str(value)).normalize())]
    return value


def episode_content_key(episode, *, length=None, returns=None) -> str:
    """Hash learning content, independently of log format, IDs and provenance."""
    length = len(episode.actions) if length is None else length
    values = {
        "observations": {
            column: entries[:length] for column, entries in episode.observations.items()
        },
        "actions": episode.actions[:length],
        "observation_masks": episode.observation_masks[:length],
        "static_inputs": episode.static_inputs,
        "previous_action": episode.previous_action,
        "starts_episode": episode.starts_episode,
        "returns": returns,
    }
    return hashlib.sha256(
        json.dumps(_canonical(values), sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
