"""Deterministic batch quotas and interleaving for proportional phases."""

from collections.abc import Iterator, Sequence
from fractions import Fraction
from heapq import merge


def _bursts(index: int, quota: int, limit: int, consumed: int):
    """Sort each view's bursts by midpoint within its quota."""
    for start in range(consumed, quota, limit):
        size = min(limit, quota - start)
        yield Fraction(2 * start + size, 2 * quota), index, size


class ProportionalMix:
    def __init__(self, phase):
        self.batches_per_epoch = phase.budget.batches_per_epoch
        self.epochs = phase.budget.epochs
        self.limits = [
            source.batches_per_selection or phase.accumulation_batches
            for source in phase.sources
        ]
        # Decimal ratios keep ties identical for 0.7/0.3 and 7/3.
        weights = [Fraction(str(source.selection_weight)) for source in phase.sources]
        total = sum(weights)
        self.shares = [self.batches_per_epoch * weight / total for weight in weights]
        self.whole = [int(share) for share in self.shares]
        self.fractional = [
            i for i, share in enumerate(self.shares) if share.denominator > 1
        ]

    def quotas(self, epoch: int, prior: Sequence[int]) -> list[int]:
        """Round up the views furthest behind after assigning whole batches."""
        quotas = self.whole.copy()
        extra = self.batches_per_epoch - sum(quotas)

        def deficit(i):
            return epoch * self.shares[i] - prior[i] - self.whole[i]

        # Stable ties follow declaration order. Prior totals carry all rounding.
        for i in sorted(self.fractional, key=deficit, reverse=True)[:extra]:
            quotas[i] += 1
        return quotas

    def summary(self, epoch: int = 1) -> tuple[list[int], list[int]]:
        """Preview a single epoch and full phase totals without ordering batches."""
        if not 1 <= epoch <= self.epochs:
            raise ValueError("Requested epoch is outside the phase budget")
        if not self.fractional:
            return self.whole.copy(), [count * self.epochs for count in self.whole]
        totals = [0] * len(self.shares)
        selected = []
        for current in range(1, self.epochs + 1):
            quotas = self.quotas(current, totals)
            if current == epoch:
                selected = quotas
            for i, count in enumerate(quotas):
                totals[i] += count
        return selected, totals

    def bursts(
        self, quotas: Sequence[int], consumed: Sequence[int]
    ) -> Iterator[tuple[int, int]]:
        """Merge the next burst per view, breaking equal midpoints by source index."""
        streams = (
            _bursts(i, quota, self.limits[i], consumed[i])
            for i, quota in enumerate(quotas)
        )
        for _, index, size in merge(*streams):
            yield index, size
