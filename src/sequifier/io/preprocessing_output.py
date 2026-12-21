"""Preprocessing destinations for materialized windows and indexed sequences."""

import json
import os
import shutil
from functools import cached_property
from pathlib import Path
from typing import Literal, cast

import polars as pl

from sequifier.config.column_names import INCOMING_ACTION_PRESENT
from sequifier.io.pt_payload import load_pt_payload
from sequifier.io.window_placement import indexed_ranges
from sequifier.preprocess import (
    SPLIT_VALUE_COLUMN,
    WindowWritePlan,
    _batch_to_arrays,
    _process_batches_single_file,
    merge_window_outputs,
)


def _add_static_metadata(metadata, path, columns, fields):
    metadata.update(static_features_path=str(path), static_columns=columns)
    for name, additions in fields.items():
        metadata.setdefault(name, {}).update(additions)


class WindowOutput:
    indexed: Literal[False] = False
    prediction = False

    def __init__(self, run):
        self.run = run
        self.fragments = []
        self.summaries = {}
        from sequifier.planning.preprocessing import destination

        self.directory = destination(run.config)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.published_directory = run.config._published_directory or self.directory
        run.target_dir = str(self.directory / "scratch")
        self.metadata_path = self.directory / "metadata.json"
        self.time_index_name = (
            self.directory / f"{run.data_name_root}-image-time-index.parquet"
        )
        self.video_index_dir = self.directory / f"{run.data_name_root}-video-indexes"

    def member_name(self, path):
        return os.path.relpath(
            self.published_directory / Path(path).relative_to(self.directory),
            self.run.config.project_root,
        )

    def bind_media_paths(self, image_manifest):
        for source in image_manifest.get("image_sources", {}).values():
            if path := source.get("time_index_path"):
                source["time_index_path"] = self.member_name(path)
            source["video_index_paths"] = {
                key: self.member_name(path)
                for key, path in source.get("video_index_paths", {}).items()
            }

    def training_sequence_ids(self):
        run = self.run
        path = Path(run.split_paths[0])
        folder = path.with_suffix("")
        files = (
            sorted(folder.glob(f"*.{run.config.write_format}"))
            if not run.config.merge_output
            else [path]
        )
        ids: set[int] = set()
        for file in files:
            if run.config.write_format == "pt":
                payload = load_pt_payload(file, layouts=run.config.depth_layouts)
                ids.update(payload.sequence_ids.tolist())
            else:
                scan = (
                    pl.scan_parquet(file)
                    if run.config.write_format == "parquet"
                    else pl.scan_csv(file)
                )
                ids.update(
                    scan.select(pl.col("sequenceId").cast(pl.Int64).unique())
                    .collect()
                    .get_column("sequenceId")
                    .to_list()
                )
        return ids

    def write_metadata(self, metadata, columns):
        self.feature_columns = columns
        if self.run.sequence_manifest_path:
            metadata["provenance"] = self.run.source_provenance()
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.write_text(json.dumps(metadata))

    @cached_property
    def schema(self):
        return self.run._create_schema(
            self.run.output_features.col_types, self.run.storage_layout.window_length
        )

    def worker_plan(self, assignments):
        run = self.run
        return WindowWritePlan(
            run.config,
            run.data_name_root,
            run.split_paths,
            run.target_dir,
            self.schema,
            run.window_plan,
            self.feature_columns,
            run.output_features.col_types,
            assignments,
        )

    def write_sequences(self, data, assignments, *, bucket=None, pool=None):
        run = self.run
        plan = self.worker_plan(assignments)
        fragment = bucket is not None
        if fragment:
            plan = plan.named(f"{plan.name}-fragment-{bucket}")
        shards = _process_batches_single_file(plan, data, run.num_workers, pool)
        if not run.config.merge_output:
            self.record_summaries(shards)
        else:
            paths = plan.intermediate_paths if fragment else plan.split_paths
            merge_window_outputs(
                cast(list[list[str]], shards), paths, run.config.write_format
            )
            if fragment:
                self.fragments.append(paths)

    def record_summaries(self, batches):
        for batch in batches:
            for summary in batch:
                self.summaries[summary["path"]] = summary

    def write_static(self, static, fields):
        run = self.run
        path = self.directory / f"{run.data_name_root}-static.parquet"
        static.write_parquet(path)
        files = [self.metadata_path]
        if not run.config.merge_output:
            files.extend(
                Path(split).with_suffix("") / "metadata.json"
                for split in run.split_paths
            )
        columns = list(fields["column_data_types"])
        for file in files:
            metadata = json.loads(file.read_text())
            _add_static_metadata(metadata, self.member_name(path), columns, fields)
            file.write_text(json.dumps(metadata, separators=(",", ":")))

    def finish(self):
        run = self.run
        if self.fragments:
            merge_window_outputs(
                self.fragments, run.split_paths, run.config.write_format
            )
        run._cleanup(run.config.write_format)
        if run._static_source is not None:
            run._finalize_static_source()
            shutil.rmtree(Path(run.config.project_root) / "data" / run.target_dir)


class IndexedOutput:
    indexed: Literal[True] = True

    def __init__(self, run, writer, *, prediction=False):
        self.prediction = prediction
        self.run = run
        self.writer = writer
        self.metadata = {}
        self.time_index_name = (
            None if run.config.embed_media else writer.root / "item-times.parquet"
        )
        self.video_index_dir = (
            None if run.config.embed_media else writer.root / "video-indexes"
        )
        run.target_dir = str(writer.root / "scratch")

    def training_sequence_ids(self):
        return self.writer.split_sequence_ids(0)

    def write_static(self, static, fields):
        self.writer.add_static(static)
        columns = list(fields["column_data_types"])
        _add_static_metadata(self.metadata, "static.parquet", columns, fields)

    def write_metadata(self, metadata, columns):
        run = self.run
        self.feature_columns = columns
        passthrough = run.config.indexed_passthrough
        if run.raw_prediction_columns:
            passthrough = sorted(run.raw_prediction_columns.union(passthrough))
        flag = INCOMING_ACTION_PRESENT
        if run.output_features.feedback_columns and flag not in columns + passthrough:
            passthrough = [*passthrough, flag]
        metadata.update(
            indexed_passthrough=passthrough,
            fit_split_indices=(
                []
                if run._frozen_metadata is not None
                else (
                    list(range(run.n_splits))
                    if run.config.normalize_on_all_data
                    else [0]
                )
            ),
        )
        self.metadata.update(metadata)

    def write_sequences(self, data, assignments, *, bucket=None, pool=None):
        run = self.run
        arrays = _batch_to_arrays(data, [])
        self.metadata["indexed_curriculum_columns"] = list(arrays.curriculum_values)
        for start, stop in zip(arrays.run_starts.tolist(), arrays.run_stops.tolist()):
            seq = int(arrays.sequence_ids[start])
            views = {}
            if not self.prediction:
                ranges = arrays.ranges(start, stop, run.window_plan, assignments)
                views = indexed_ranges(ranges, seq, arrays.curriculum(start, stop))
            episode, group = run.sequence_identities.get(seq, (str(seq), None))
            self.writer.add(
                data.slice(start, stop - start).drop(SPLIT_VALUE_COLUMN, strict=False),
                views,
                episode_id=episode,
                group_id=group,
            )

    def finish(self):
        run = self.run

        if run._static_source is not None:
            run._finalize_static_source()
        shutil.rmtree(Path(run.config.project_root) / "data" / run.target_dir)
        if run.media:
            self.metadata.update(run.media.publish(self.writer, run.config))
        self.writer.publish(
            self.metadata,
            feature_columns=self.feature_columns,
            provenance=run.source_provenance(),
            prediction=self.prediction,
        )
