"""Stored windows and worker-aware batching shared by file and folder datasets."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import cycle
from math import ceil
from typing import Any, Generic, Protocol, TypeVar

import torch
import torch.distributed as dist
from torch import Tensor
from torch.utils.data import IterableDataset, get_worker_info

from sequifier.helpers import WindowSampleIndex, validate_stored_window_width
from sequifier.io.batch import SequifierBatch, collate_sequence_batches
from sequifier.io.images import ImageStore
from sequifier.io.indexed_sequences import IndexedImageStore
from sequifier.io.iteration_state import (
    read_shared_int,
    resolve_resume_worker,
    shared_int,
    write_shared_int,
)
from sequifier.io.pt_payload import StoredTensorBatch
from sequifier.io.sample_order import (
    SampleOrderPlan,
    configured_file_order,
    curriculum_sample_positions,
    curriculum_training_enabled,
    epoch_file_order,
    logical_sample_positions,
)
from sequifier.io.static_features import table_for_config
from sequifier.io.window_sampling import (
    build_window_batch,
    index_from_coordinates,
    temporal_columns,
)


@dataclass
class WindowChunk:
    """Format-independent contents of one or more stored windows."""

    payload: StoredTensorBatch
    sample_index: WindowSampleIndex
    sample_positions: Tensor | None

    @classmethod
    def from_payload(cls, payload, config, sampling_plan, file_path):
        part = getattr(config, "part", None)
        if part is not None:
            payload = payload.with_resolved_mask(part.metadata)
        for tensor in payload.sequences.values():
            validate_stored_window_width(
                tensor, sampling_plan.resolved_view.storage.window_length
            )
        sample_index = index_from_coordinates(
            sampling_plan,
            payload.left_pad_lengths,
            payload.start_item_positions,
            payload.split_start_item_positions,
            payload.split_end_item_positions,
        )
        return cls(
            payload=replace(
                payload,
                sequences={
                    name: payload.sequences[name] for name in temporal_columns(config)
                },
                depth_valid_masks={
                    name: payload.depth_valid_masks[name]
                    for name in config.depth_layouts.root
                },
                sample_positions=None,
                curriculum_columns=(),
            ),
            sample_index=sample_index,
            sample_positions=curriculum_sample_positions(
                config,
                payload.sample_positions,
                file_path,
                payload.curriculum_columns,
            ),
        )

    def sample_order(self):
        return SampleOrderPlan.build(
            len(self.sample_index),
            logical_sample_positions(self.sample_positions, self.sample_index),
        )


def _worker_bounds(samples: int, worker: int, workers: int) -> tuple[int, int]:
    """Split a contiguous span evenly, giving the first workers any extra rows."""
    size, extra = divmod(samples, workers)
    start = worker * size + min(worker, extra)
    return start, start + size + int(worker < extra)


class WindowDataset(IterableDataset):
    sample_count: int
    target_samples: int

    def __init__(
        self,
        config,
        shuffle,
        *,
        static_frame=None,
        image_store_factory: Callable[
            ..., ImageStore | IndexedImageStore | None
        ] = ImageStore,
    ):
        super().__init__()
        # DataLoader spawn workers do not inherit the process group.
        if dist.is_initialized():
            self.world_size = dist.get_world_size()
            self.rank = dist.get_rank()
        else:
            # A preview counts per-rank batches before a process group exists.
            self.world_size = getattr(config, "world_size", 1)
            self.rank = 0
        self.config = config
        part = getattr(config, "part", None)
        self.mask_exempt_columns = (
            part.metadata.mask_exempt_columns if part is not None else ()
        )
        self.arrival_action_columns = (
            part.metadata.arrival_action_columns if part is not None else ()
        )
        self.static_table = table_for_config(config, static_frame)
        self.image_store = None
        if config.image_sources or config.preconditioning_image is not None:
            self.image_store = image_store_factory(
                config.image_sources,
                config.preconditioning_image,
                project_root=config.project_root,
            )
        self.batch_size = config.batch_size
        self.shuffle = shuffle
        self._epoch_state = shared_int(0)
        self._start_batch_state = shared_int(0)

    def set_epoch(self, epoch):
        write_shared_int(self._epoch_state, epoch)

    def set_start_batch(self, start_batch):
        write_shared_int(self._start_batch_state, start_batch)

    @property
    def epoch(self):
        return read_shared_int(self._epoch_state)

    def _worker_batch_counts(self, workers):
        return [
            ceil(len(range(i, self.target_samples, workers)) / self.batch_size)
            for i in range(workers)
        ]

    def _batch_slices(self, info, *, eager: bool) -> Iterator[slice]:
        """Yield this worker's batches in the rank's ordered sample space."""
        workers = info.num_workers if info else 1
        worker, skipped = resolve_resume_worker(
            read_shared_int(self._start_batch_state),
            info.id if info else 0,
            workers,
            self._worker_batch_counts(workers),
        )
        if workers > 1 and self.shuffle and curriculum_training_enabled(self.config):
            # DataLoader interleaves whole batches. Split each round in worker
            # order, balancing the last partial round to keep per-worker counts.
            width = workers * self.batch_size
            for offset in range(skipped * width, self.target_samples, width):
                count = min(width, self.target_samples - offset)
                start, stop = _worker_bounds(count, worker, workers)
                if start < stop:
                    yield slice(offset + start, offset + stop)
            return

        # Ordinary eager loads stride over samples. Lazy loads keep adjacent
        # samples together so workers can skip entire shards.
        if eager:
            start, stop, step = worker, self.target_samples, workers
        else:
            start, stop = _worker_bounds(self.target_samples, worker, workers)
            step = 1
        width = step * self.batch_size
        for offset in range(start + skipped * width, stop, width):
            yield slice(offset, min(offset + width, stop), step)

    def __len__(self):
        return sum(
            self._worker_batch_counts(max(1, self.config.data_loading.num_workers))
        )

    def _window_batch(self, chunk, indices, real=None):
        return build_window_batch(
            chunk,
            self.config.input_columns,
            self.config.target_columns,
            indices,
            real,
            static_table=self.static_table,
            image_store=self.image_store,
            mask_exempt_columns=self.mask_exempt_columns,
            arrival_action_columns=self.arrival_action_columns,
        )

    def _eager_batches(self, chunk, indices, *, pad_ranks=False):
        ranked = indices[self.rank :: self.world_size]
        real = None
        if pad_ranks:
            real = torch.arange(self.target_samples) < len(ranked)
            if len(ranked) < self.target_samples:
                # Round-robin sharding leaves at most one missing sample on a rank.
                ranked = torch.cat((ranked, ranked[:1] if len(ranked) else indices[:1]))

        for batch in self._batch_slices(get_worker_info(), eager=True):
            yield self._window_batch(
                chunk, ranked[batch], real[batch] if real is not None else None
            )


ChunkKey = TypeVar("ChunkKey")


@dataclass(frozen=True)
class ChunkReference(Generic[ChunkKey]):
    key: ChunkKey
    samples: int


ReadKey = TypeVar("ReadKey", contravariant=True)


class ChunkReader(Protocol[ReadKey]):
    def read(self, key: ReadKey, /) -> WindowChunk: ...


class LazyWindowDataset(WindowDataset, Generic[ChunkKey]):
    """Schedule, order, and batch streamed window chunks."""

    ram_chunk_limit: int | None = None

    def __init__(
        self,
        config,
        shuffle,
        chunks: Iterable[ChunkReference[ChunkKey]],
        reader: ChunkReader[ChunkKey],
        *,
        static_frame=None,
        image_store_factory: Callable[
            ..., ImageStore | IndexedImageStore | None
        ] = ImageStore,
    ):
        super().__init__(
            config,
            shuffle,
            static_frame=static_frame,
            image_store_factory=image_store_factory,
        )
        self.file_order = configured_file_order(config)
        self.reader = reader
        self.chunks = [chunk for chunk in chunks if chunk.samples > 0]
        if not self.chunks:
            raise ValueError("No usable model windows were found in the dataset.")
        self.sample_count = sum(chunk.samples for chunk in self.chunks)
        self.target_samples = max(
            sum(chunk.samples for chunk in self.chunks[rank :: self.world_size])
            for rank in range(self.world_size)
        )

    def __iter__(self) -> Iterator[SequifierBatch]:
        yield from self._iter_batches(get_worker_info())

    def _read_chunk(self, reference: ChunkReference[ChunkKey]) -> WindowChunk:
        chunk = self.reader.read(reference.key)
        if self.ram_chunk_limit is not None:
            from sequifier.io.memory_budget import resident_bytes

            actual = resident_bytes(chunk)
            if actual > self.ram_chunk_limit:
                raise MemoryError(
                    f"Decoded shard {reference.key!r} uses {actual / 1e9:.3f} GB, "
                    f"exceeding its planned {self.ram_chunk_limit / 1e9:.3f} GB "
                    "working allowance under max_ram_gb. Use smaller shards "
                    "or increase the data-loading RAM budget."
                )
        if len(chunk.sample_index) != reference.samples:
            raise RuntimeError(
                f"Expanded sample count mismatch for {reference.key}: "
                f"metadata={reference.samples}, loaded={len(chunk.sample_index)}."
            )
        return chunk

    def _iter_batches(self, worker_info: Any) -> Iterator[SequifierBatch]:
        batches = self._batch_slices(worker_info, eager=False)
        batch = next(batches, None)
        if batch is None:
            return

        epoch = self.epoch
        files = range(self.rank, len(self.chunks), self.world_size)
        real_files = len(files)
        if not files:
            files = [self.rank % len(self.chunks)]
        order = epoch_file_order(
            len(files),
            seed=self.config.seed,
            epoch=epoch,
            shuffle=self.shuffle,
            policy=self.file_order,
        )

        # Short ranks repeat their files for padding. Advance through files and
        # batch slices together so we only decode shards this worker touches.
        file_end = 0
        parts: list[SequifierBatch] = []
        for occurrence, i in enumerate(cycle(order)):
            file_id = files[i]
            reference = self.chunks[file_id]
            file_start = file_end
            file_end += reference.samples
            if batch.start >= file_end:
                continue

            is_real = occurrence < real_files
            chunk = self._read_chunk(reference)
            indices = chunk.sample_order().indices_for_epoch(
                seed=self.config.seed + file_id + self.rank,
                epoch=epoch,
                shuffle=self.shuffle,
            )
            while batch.start < file_end:
                start = max(batch.start, file_start)
                stop = min(batch.stop, file_end)
                parts.append(
                    self._window_batch(
                        chunk,
                        indices[start - file_start : stop - file_start],
                        torch.full((stop - start,), is_real, dtype=torch.bool),
                    )
                )
                if stop < batch.stop:
                    break  # Finish this batch in the next shard.
                yield parts[0] if len(parts) == 1 else collate_sequence_batches(parts)
                parts.clear()
                batch = next(batches, None)
                if batch is None:
                    return

            # Do not retain the previous chunk while decoding its successor.
            del chunk, indices
