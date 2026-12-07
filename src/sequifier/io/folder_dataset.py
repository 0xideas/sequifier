"""Shared folder-dataset setup and distributed batch bookkeeping."""

import json
import math
import os
from collections.abc import Iterator
from pathlib import Path

from loguru import logger

from sequifier.config.metadata import validate_persisted_metadata_versions
from sequifier.helpers import (
    configured_window_stride,
    normalize_path,
    resolve_window_sampling_plan,
    stored_window_layout_from_metadata,
)
from sequifier.io.folder_shards import folder_shard_reader
from sequifier.io.pt_payload import concatenate_pt_batches
from sequifier.io.sample_order import (
    concatenate_file_orders,
    configured_file_order,
    validate_curriculum_columns,
)
from sequifier.io.window_dataset import (
    ChunkReference,
    LazyWindowDataset,
    WindowChunk,
    WindowDataset,
)
from sequifier.io.window_sampling import index_from_coordinates


def folder_shards(directory, metadata):
    """The selected files in the manifest's declared order."""
    entries = metadata["batch_files"]
    seen = set()
    for entry in entries:
        name = entry["path"]
        member = Path(name)
        if (
            member.is_absolute()
            or ".." in member.parts
            or member.suffix not in {".pt", ".parquet"}
            or name in seen
        ):
            raise ValueError(f"{directory}: invalid prepared shard {name!r}")
        seen.add(name)
    return entries


class FolderShards:
    """Read the layout and shard order from a prepared folder manifest."""

    def __init__(self, path, config):
        self.data_dir = normalize_path(path, config.project_root)
        with open(os.path.join(self.data_dir, "metadata.json")) as stream:
            metadata = json.load(stream)
        validate_persisted_metadata_versions(metadata)
        validate_curriculum_columns(
            config, metadata.get("curriculum_column"), self.data_dir
        )
        self.entries = folder_shards(self.data_dir, metadata)
        self.sampling_plan = resolve_window_sampling_plan(
            stored_window_layout_from_metadata(metadata),
            config.window_view,
            configured_window_stride(config),
            config.generation_steps,
        )
        self.file_order = configured_file_order(config)
        self.reader = folder_shard_reader(config, metadata, self.sampling_plan)

    def files(self):
        entries = self.entries
        if self.file_order == "name":
            entries = sorted(entries, key=lambda entry: entry["path"])
        for entry in entries:
            yield os.path.join(self.data_dir, entry["path"]), entry

    def chunks(self) -> Iterator[ChunkReference[str]]:
        for path, entry in self.files():
            count = int(entry["samples"])
            if self.sampling_plan.generation_steps is not None:
                count = len(self.reader.read_index(path))
            elif not self.sampling_plan.single_window:
                count = (
                    self.sampling_plan.sample_count_from_target_valid_from_histogram(
                        entry["target_valid_from_histogram"]
                    )
                )
            yield ChunkReference(path, count)


def load_folder_dataset(path, config, shuffle):
    shards = FolderShards(path, config)
    if config.data_loading.load_full_data_to_ram:
        dataset = EagerFolderDataset(config, shuffle, shards)
    else:
        dataset = LazyWindowDataset(config, shuffle, shards.chunks(), shards.reader)
    logger.info(
        f"Dataset loaded from {path} with {dataset.target_samples} samples and "
        f"{len(dataset)} batches."
    )
    return dataset


class EagerFolderDataset(WindowDataset):
    """Shared sample sharding for fully materialized folders."""

    def __init__(self, config, shuffle, shards):
        super().__init__(config, shuffle)
        self.file_order = shards.file_order
        payloads = []
        self.file_sample_orders = []
        offset = 0
        for path, _ in shards.files():
            chunk = shards.reader.read(path)
            index = chunk.sample_index
            self.file_sample_orders.append((offset, chunk.sample_order()))
            offset += len(index)
            payloads.append(chunk.payload)
        if not offset:
            raise ValueError("No usable model windows were found in the dataset.")
        payload = concatenate_pt_batches(payloads)
        for tensor in (
            *payload.sequences.values(),
            *payload.depth_valid_masks.values(),
        ):
            tensor.share_memory_()
        self.chunk = WindowChunk(
            payload,
            index_from_coordinates(
                shards.sampling_plan,
                payload.left_pad_lengths,
                payload.start_item_positions,
                payload.split_start_item_positions,
                payload.split_end_item_positions,
            ).share_memory_(),
            sample_positions=None,
        )
        self.sample_count = offset
        self.target_samples = math.ceil(offset / self.world_size)

    def __iter__(self):
        indices = concatenate_file_orders(
            self.file_sample_orders,
            seed=self.config.seed,
            epoch=self.epoch,
            shuffle=self.shuffle,
            file_order=self.file_order,
        )
        yield from self._eager_batches(self.chunk, indices, pad_ranks=True)
