"""Resident, single-step imitation decisions, indexed in episode order."""

from dataclasses import dataclass

import torch

from sequifier.io.actions import action_batch, stack_action_fields
from sequifier.io.batch import SequifierInputs
from sequifier.io.tensors import gather_tensor
from sequifier.training.augmentation import lookback_pairs

_CHUNK_ROWS = 256


def can_gather_lookback(policy, lookback):
    """Rebinding a transformed column must match rebinding the raw observation."""
    if lookback is None:
        return True
    if lookback[0].columns and (
        policy.input_schema is None or policy.input_schema.depth_layouts
    ):
        # Depth values are masked using the destination row during conversion.
        return False
    transforms = policy.transforms
    types = transforms.column_data_types
    stats = transforms.selected_columns_statistics
    for dest, source in lookback[0].columns.items():
        if (
            dest not in policy.observation_columns
            or source not in policy.observation_columns
        ):
            return False
        if types.get(dest) != types.get(source):
            return False
        if policy.input_encoding != "model" and dest != source:
            if dest in policy.id_maps or source in policy.id_maps:
                return False
            if transforms.normalize_real_columns and stats.get(dest) != stats.get(
                source
            ):
                return False
    return True


@dataclass(frozen=True)
class DecisionTable:
    history: SequifierInputs
    actions: torch.Tensor
    fields: dict[str, int]
    window_rows: torch.Tensor
    elapsed: torch.Tensor
    remaining: torch.Tensor

    @classmethod
    def build(cls, decisions, view, windows):
        """Copy episodes incrementally so the table replaces the decoded cache."""
        size = len(decisions)
        history = values = None
        fields = {name: i for i, name in enumerate(decisions.config.actions)}
        elapsed = torch.empty(size, dtype=torch.long)
        remaining = torch.empty_like(elapsed)
        starts = [0, *decisions.cumulative_lengths[:-1]]
        for i, start in enumerate(starts):
            episode = decisions.episodes[i]
            labels, returns = decisions._episode_labels(i)
            length = len(labels)
            # Masked observations and optional action latents need per-row handling.
            if (
                any(episode.observation_masks[:length])
                or len(episode.actions) != length
            ):
                return None
            actions = action_batch(labels, decisions.config, omit_missing=True)
            if actions.keys() != fields.keys():
                return None
            if values is None:
                values = next(iter(actions.values())).new_empty(size, len(fields))
            block = slice(start, start + length)
            values[block] = stack_action_fields(actions, tuple(fields))
            elapsed[block] = torch.arange(length)
            remaining[block] = length - elapsed[block]
            # Limit temporary media copies even for a single long episode.
            for first in range(0, length, _CHUNK_ROWS):
                last = min(first + _CHUNK_ROWS, length)
                chunk = view.batch(
                    view.episode_rows(episode, step, returns)
                    for step in range(first, last)
                )
                if history is None:
                    history = type(chunk)({}, {})
                for columns, source in (
                    (history.inputs, chunk.inputs),
                    (history.metadata, chunk.metadata),
                ):
                    for key, tensor in source.items():
                        if key not in columns:
                            columns[key] = tensor.new_empty(size, *tensor.shape[1:])
                        columns[key][start + first : start + last] = tensor
            decisions.release_episode(i)
        rows = torch.tensor([starts[w.episode] + w.end for w in windows])
        assert history is not None and values is not None
        return cls(history, values, fields, rows, elapsed, remaining)

    def _history(self, rows, elapsed, lookback):
        mapping = {}
        past = rows
        if lookback is not None:
            spec, steps = lookback
            past = rows - elapsed.clamp(max=steps)
            mapping = dict(lookback_pairs(spec, self.history.metadata))
            for dest, source in mapping.items():
                columns = (
                    self.history.inputs
                    if dest in self.history.inputs
                    else self.history.metadata
                )
                if dest not in columns or source not in columns:
                    raise ValueError(f"Unknown lookback mapping {dest} <- {source}")
                if (
                    columns[dest].shape != columns[source].shape
                    or columns[dest].dtype != columns[source].dtype
                ):
                    raise ValueError(
                        f"Incompatible lookback mapping {dest} <- {source}"
                    )

        def gather(columns):
            result = {}
            for key in columns:
                indices = past if key in mapping else rows
                column = columns[mapping.get(key, key)]
                result[key] = (
                    column.index_select(0, indices)
                    if key.startswith("__image:")
                    else gather_tensor(column, indices)
                )
            return result

        return type(self.history)(
            gather(self.history.inputs), gather(self.history.metadata)
        )

    def batch(self, indices, lookback, sources):
        rows = self.window_rows[torch.as_tensor(indices, dtype=torch.long)]
        elapsed, remaining = self.elapsed[rows], self.remaining[rows]
        history = self._history(rows, elapsed, lookback)
        actions = self.actions.index_select(0, rows)
        for offset, pairs in sources:
            valid = (elapsed >= -offset) & (remaining > offset)
            shifted = torch.where(valid, rows + offset, rows)
            for dest, source in pairs:
                column = actions[:, self.fields[dest]]
                column.copy_(
                    torch.where(
                        valid, self.actions[shifted, self.fields[source]], column
                    )
                )
        return (
            history,
            dict(zip(self.fields, actions.unbind(1), strict=True)),
            remaining,
            elapsed,
        )
