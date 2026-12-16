"""Fixed offline transitions with causal current and successor contexts."""

from dataclasses import dataclass

import torch

from sequifier.io.actions import action_batch, transfer_actions
from sequifier.io.batch import SequifierInputs
from sequifier.io.policy_window import PolicyWindowView, checked_policy_features
from sequifier.io.tensors import TensorRecord, collate_tensor_records
from sequifier.io.values import numeric_scalar


@dataclass(frozen=True)
class IQLBatch(TensorRecord):
    current: SequifierInputs
    successor: SequifierInputs
    action: dict[str, torch.Tensor]
    reward: torch.Tensor
    bootstrap: torch.Tensor

    def to(self, device):
        return type(self)(
            self.current.to(device),
            self.successor.to(device),
            transfer_actions(self.action, device),
            self.reward.to(device, non_blocking=True),
            self.bootstrap.to(device, non_blocking=True),
        )


class IQLTransitionDataset:
    """Index eligible decisions while retaining the source's bounded episode cache."""

    required_columns = ("rewards", "terminated", "truncated")

    def __init__(self, decisions):
        self.decisions = decisions
        self.view = PolicyWindowView(decisions.config)
        self.cumulative_lengths = decisions.cumulative_lengths
        self.episode_ids = decisions.episode_ids
        for episode, length in zip(decisions.episodes, decisions.lengths, strict=True):
            transitions = episode.transitions
            missing = [
                field
                for field in self.required_columns
                if transitions is None or getattr(transitions, field) is None
            ]
            if missing:
                raise ValueError(
                    f"IQL episode {episode.episode_id!r} lacks required transition columns: {missing}"
                )
            for step in range(length):
                decision = episode.decision(step)
                location = f"IQL episode {episode.episode_id!r} step {decision.decision_position}"
                reward = numeric_scalar(decision.reward, f"{location} reward")
                if not torch.isfinite(torch.tensor(reward, dtype=torch.float32)):
                    raise ValueError(f"{location}: reward exceeds finite float32 range")

    def validate_normalization(self, interface):
        for episode, length in zip(self.decisions.episodes, self.decisions.lengths):
            step = length - 1
            if self._ends_at_horizon(episode, step):
                continue
            inputs = self.view.successor_inputs(episode, step)
            checked_policy_features(inputs, interface)

    def _ends_at_horizon(self, episode, step):
        return episode.remaining_horizon(self.view.config.episode_horizon) == step + 1

    def __len__(self):
        return len(self.decisions)

    def __getitem__(self, index):
        return self.batch([index])

    def batch(self, indices):
        # Read each episode once, even for a randomly shuffled transition batch.
        groups = {}
        for row, index in enumerate(indices):
            episode, step = self.decisions.locate(int(index))
            groups.setdefault(episode, []).append((row, step))
        # Histories hold views into image arrays. Materialize in cache-sized
        # groups so a random batch cannot keep every sampled episode resident.
        groups = list(groups.items())
        limit = self.decisions.episode_cache_size
        parts, order = [], []
        for offset in range(0, len(groups), limit):
            part, rows = self._episode_group(groups[offset : offset + limit])
            parts.append(part)
            order.extend(rows)
        if len(parts) == 1 and order == list(range(len(order))):
            return parts[0]
        batch = collate_tensor_records(parts) if len(parts) > 1 else parts[0]
        return batch.select_rows(torch.argsort(torch.tensor(order)))

    def _episode_group(self, groups):
        transitions = []
        for index, steps in groups:
            episode = self.decisions.episodes[index]
            returns = (
                self.decisions._episode_labels(index)[1]
                if self.decisions.config.return_conditioned
                else None
            )
            for row, step in steps:
                decision = episode.decision(step)
                transitions.append(
                    (
                        row,
                        self.view.episode_rows(episode, step, returns),
                        self.view.successor_rows(episode, step, returns),
                        decision.action,
                        decision.reward,
                        not self._ends_at_horizon(episode, step)
                        and not decision.terminated,
                    )
                )
        rows, current, successor, actions, rewards, bootstrap = zip(*transitions)
        return (
            IQLBatch(
                self.view.batch(current),
                self.view.batch(successor),
                action_batch(actions, self.decisions.config, encoded=False),
                torch.tensor(rewards, dtype=torch.float32),
                torch.tensor(bootstrap, dtype=torch.bool),
            ),
            rows,
        )
