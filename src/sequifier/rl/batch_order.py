"""Resumable dataset permutations at complete accumulation boundaries."""

import torch


class BatchOrder:
    def __init__(self, size, group_size, seed, *, sample=None, state=None):
        if size < 1 or group_size < 1:
            raise ValueError("batch order requires positive dataset and group sizes")
        self.size, self.group_size, self.sample = size, group_size, sample
        self.generator = torch.Generator().manual_seed(seed)
        self.epoch, self.position, self.order = 0, 0, None
        self.epoch_start = None
        if state is not None:
            if state.keys() != {"epoch", "position", "generator"}:
                raise ValueError("invalid checkpoint sampler fields")
            self.epoch = state["epoch"]
            self.position = state["position"]
            self._validate()
            self.generator.set_state(state["generator"])
            if self.position:
                self.order = self._start_epoch()

    @property
    def transactions(self):
        per_epoch = (self.size + self.group_size - 1) // self.group_size
        return self.epoch * per_epoch + self.position // self.group_size

    def _validate(self):
        if (
            not isinstance(self.epoch, int)
            or isinstance(self.epoch, bool)
            or self.epoch < 0
        ):
            raise ValueError("checkpoint sampler epoch is invalid")
        if (
            not isinstance(self.position, int)
            or isinstance(self.position, bool)
            or not 0 <= self.position < self.size
            or self.position % self.group_size
        ):
            raise ValueError(
                "checkpoint sampler is not a complete accumulation boundary"
            )

    def _start_epoch(self):
        self.epoch_start = self.generator.get_state()
        return (
            list(self.sample(self.generator))
            if self.sample is not None
            else torch.randperm(self.size, generator=self.generator).tolist()
        )

    def next(self):
        if self.order is None:
            self.order = self._start_epoch()
        group = self.order[self.position : self.position + self.group_size]
        self.position += len(group)
        if self.position == self.size:
            self.epoch += 1
            self.position, self.order = 0, None
        return group

    def state_dict(self):
        return {
            "epoch": self.epoch,
            "position": self.position,
            "generator": self.epoch_start
            if self.position
            else self.generator.get_state(),
        }
