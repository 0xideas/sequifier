"""Causal imitation learning views over a partition's executable decisions."""

from collections import Counter
from dataclasses import dataclass
from itertools import accumulate

import torch

from sequifier.helpers import ModelWindowView, StoredWindowLayout, resolve_window_view
from sequifier.io.actions import action_batch
from sequifier.io.batch import SequifierInputs
from sequifier.io.policy_dataset import EpisodeWindowSampler
from sequifier.io.policy_window import PolicyWindowView
from sequifier.io.tensors import TensorRecord
from sequifier.io.window_placement import WindowRange
from sequifier.rl.imitation_loss import horizon_targets
from sequifier.training.augmentation import augment_history
from sequifier.trajectory.tables import IndexedEpisodeTable, TableEpisodeReference


@dataclass(frozen=True)
class DecisionWindow:
    episode: int
    history_start: int
    end: int
    first_decision: int

    @property
    def steps(self):
        return range(self.first_decision, self.end + 1)


@dataclass(frozen=True)
class RecordedActionBatch(TensorRecord):
    history: SequifierInputs
    actions: dict[str, torch.Tensor]
    remaining: torch.Tensor
    elapsed: torch.Tensor
    rows: torch.Tensor
    positions: torch.Tensor


class ImitationWindows:
    def __init__(self, decisions, policy, support):
        self.decisions = decisions
        self.view = PolicyWindowView(policy)
        self._build(decisions, policy, support)
        self.cumulative_lengths = list(accumulate(self.lengths))

    def _build(self, decisions, policy, support):
        context = policy.context_length
        model_view = ModelWindowView(context, "policy", 1)
        self.windows = []
        self.lengths = []
        supplemental = 0
        histogram = Counter()
        offsets = {}
        for index, length in enumerate(decisions.lengths):
            episode = decisions.episodes.metadata(index)
            source = decisions.episodes.source(index)
            origin = episode.first_position
            prefix = episode.context_size
            if isinstance(source, TableEpisodeReference) and isinstance(
                source.table, IndexedEpisodeTable
            ):
                coordinates = source.table.training_coordinates(
                    source.sequence_id, model_view
                )
                assert source.metadata is not None
                offset = max(1, source.metadata.max_target_offset)
            else:
                width = context + 1
                placement = WindowRange(
                    origin - prefix,
                    origin,
                    origin + length + 1,
                    width,
                    width,
                    arrivals=True,
                ).placement()
                coordinates = ((start, pad, width) for start, pad in placement)
                offset = 1
            windows = []
            covered = bytearray(length)
            for start, pad, width in coordinates:
                if width < context + offset:
                    continue
                if (width, offset) not in offsets:
                    storage = StoredWindowLayout(width, offset)
                    offsets[width, offset] = resolve_window_view(
                        storage, model_view
                    ).input_slice.start
                base = start - origin + offsets[width, offset]
                history_start = max(base, start - origin + pad, -prefix)
                end = base + context - 1
                if end >= length:
                    continue
                first = max(0, history_start, base + support - 1)
                if first <= end:
                    windows.append(DecisionWindow(index, history_start, end, first))
                    covered[first : end + 1] = bytes([1]) * (end - first + 1)
            for step, present in enumerate(covered):
                if not present:
                    windows.append(
                        DecisionWindow(
                            index, max(-prefix, step + 1 - context), step, step
                        )
                    )
                    supplemental += 1
            for window in windows:
                histogram.update(
                    step - window.history_start + 1 for step in window.steps
                )
            self.windows.extend(windows)
            self.lengths.append(len(windows))
        self.contract = {
            "mode": "causal_windows",
            "windows": len(self.windows),
            "unique_decisions": len(decisions),
            "scored_occurrences": sum(histogram.values()),
            "supplemental_windows": supplemental,
            "history_lengths": {
                str(key): value for key, value in sorted(histogram.items())
            },
        }

    def __len__(self):
        return len(self.windows)

    def sampler(self, generator):
        return EpisodeWindowSampler(self, generator)

    def decision_count(self, indices):
        return sum(len(self.windows[index].steps) for index in indices)

    def batch(self, indices, *, lookback=None, sources=()):
        context = self.view.config.context_length
        histories, labels, rows, positions, remaining = [], [], [], [], []
        elapsed = []
        for row, index in enumerate(indices):
            window = self.windows[index]
            episode = self.decisions.episodes[window.episode]
            actions, returns = self.decisions._episode_labels(window.episode)
            count = len(window.steps)
            history = self.view.episode_rows(
                episode, window.end, returns, history_start=window.history_start
            )
            histories.append(augment_history(history, episode, window.end, lookback))
            labels.extend(
                horizon_targets(actions, step, sources) for step in window.steps
            )
            elapsed.extend(window.steps)
            remaining.extend(len(episode.actions) - step for step in window.steps)
            rows.extend([row] * count)
            positions.extend(range(context - count, context))
        return RecordedActionBatch(
            self.view.batch(histories),
            action_batch(labels, self.decisions.config, omit_missing=True),
            torch.tensor(remaining),
            torch.tensor(elapsed),
            torch.tensor(rows),
            torch.tensor(positions),
        )
