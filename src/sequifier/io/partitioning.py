"""Deterministic partitions with explicit grouping constraints."""

import heapq
import random
from collections import Counter

import numpy as np
import polars as pl

from sequifier.helpers import (
    assign_sequence_to_split,
    sequence_split_rank,
    split_for_rank,
)


def split_components(records, leakage_keys, validation_fraction, seed):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be in (0,1)")
    return partition_components(
        records, leakage_keys, [1 - validation_fraction, validation_fraction], seed
    )


def partition_components(records, leakage_keys, fractions, seed):
    records = list(records)
    parents = list(range(len(records)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen = {}
    for index, record in enumerate(records):
        for key in leakage_keys(record):
            if key in seen:
                parents[root(index)] = root(seen[key])
            seen[key] = index
    groups = {}
    for index, record in enumerate(records):
        groups.setdefault(root(index), []).append(record)
    components = list(groups.values())
    if len(components) < len(fractions):
        raise ValueError(
            "splitting requires at least two independent components"
            if len(fractions) == 2
            else "splitting requires an independent component per split"
        )
    random.Random(seed).shuffle(components)
    total = len(components)
    partitions = []
    for index in reversed(range(1, len(fractions))):
        count = min(len(components) - index, max(1, int(total * fractions[index])))
        partitions.append(components[:count])
        components = components[count:]
    partitions.append(components)
    return tuple(
        [item for group in groups for item in group] for groups in reversed(partitions)
    )


def sequence_signatures(rows, static=None):
    """Hash recorded rows, including their coordinates, independently of file order."""

    def signatures(data):
        fields = sorted(
            set(data.collect_schema())
            - {"sequenceId", "sequenceName", "groupId", "__collection"}
        )
        if not fields:
            return {}
        summary = data.group_by("sequenceId").agg(
            pl.len(), pl.struct(fields).hash().sum().alias("digest")
        )
        return {
            key: (count, digest)
            for key, count, digest in summary.collect(engine="streaming").iter_rows()
        }

    features = signatures(static) if static is not None else {}
    return {key: (value, features.get(key)) for key, value in signatures(rows).items()}


def sequence_assignments(sequence_ids, group_ids, fractions, seed, content=None):
    """Assign the same population before fitting features in any learning mode."""
    groups = {
        seq: [("group", group)] for seq, group in group_ids.items() if group is not None
    }
    if content:
        counts = Counter(content.get(seq) for seq in sequence_ids)
        for seq in sequence_ids:
            if seq in content and counts[content[seq]] > 1:
                groups.setdefault(seq, []).append(("content", content[seq]))
    overrides = sequence_split_overrides(sequence_ids, groups, fractions, seed)
    return {
        seq: overrides[seq]
        if seq in overrides
        else assign_sequence_to_split(seq, fractions, seed)
        for seq in sequence_ids
    }


def sequence_split_overrides(sequence_ids, leakage_keys, fractions, seed):
    """Use supervised ID hashing unless group constraints require a component split."""
    if leakage_keys:
        partitions = partition_components(
            sorted(sequence_ids), lambda seq: leakage_keys.get(seq, ()), fractions, seed
        )
        return {seq: split for split, ids in enumerate(partitions) for seq in ids}

    # Keep only overrides needed to give every named split a sequence.
    unique_sequence_ids = sorted(set(sequence_ids))
    if len(unique_sequence_ids) < len(fractions):
        raise ValueError(
            "between_sequence splitting needs at least as many sequences as requested "
            f"splits; found {len(unique_sequence_ids)} sequences for "
            f"{len(fractions)} splits."
        )

    counts: Counter[int] = Counter()
    thresholds = np.cumsum(fractions)
    candidates: dict[int, list[tuple[bytes, int]]] = {
        split: [] for split in range(len(fractions))
    }
    candidate_limit = len(fractions)
    for sequence_id in unique_sequence_ids:
        rank = sequence_split_rank(sequence_id, seed)
        split = split_for_rank(rank, thresholds)
        counts[split] += 1
        candidate = (rank, sequence_id)
        if len(candidates[split]) < candidate_limit:
            heapq.heappush(candidates[split], candidate)
        elif candidate > candidates[split][0]:
            heapq.heapreplace(candidates[split], candidate)

    missing_splits = [split for split in range(len(fractions)) if counts[split] == 0]
    overrides = {}
    for missing_split in missing_splits:
        donor_split = max(
            (split for split, count in counts.items() if count > 1),
            key=lambda split: (counts[split], fractions[split], -split),
        )
        _, sequence_to_move = heapq.nlargest(1, candidates[donor_split])[0]
        candidates[donor_split] = [
            candidate
            for candidate in candidates[donor_split]
            if candidate[1] != sequence_to_move
        ]
        heapq.heapify(candidates[donor_split])
        overrides[sequence_to_move] = missing_split
        counts[donor_split] -= 1
        counts[missing_split] += 1

    return overrides
