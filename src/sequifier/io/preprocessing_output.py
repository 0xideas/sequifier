"""Preprocessing destinations for materialized windows and indexed sequences."""

import json
import re
import shutil
from functools import cached_property
from pathlib import Path
from typing import Literal

import polars as pl

from sequifier.config.column_names import ARRIVAL_AUXILIARY_COLUMNS
from sequifier.io.atomic import atomic_path, write_json_atomic
from sequifier.io.pt_payload import load_pt_payload
from sequifier.io.sequence import DOMAIN_OBSERVATIONS
from sequifier.preprocess import (
    SPLIT_VALUE_COLUMN,
    WindowWritePlan,
    _batch_to_arrays,
    _place_sequence_windows_for_splits,
    _process_batches_single_file,
    merge_window_outputs,
)


def _add_static_metadata(metadata, path, columns, fields):
    metadata.update(static_features_path=str(path), static_columns=columns)
    for name, additions in fields.items():
        metadata[name].update(additions)


def store_source_rows(scratch, part, rows, mask_column=None, auxiliary=()):
    path = Path(scratch) / "source-items" / (part + ".parquet")
    with atomic_path(path) as temporary:
        rows.select(
            "sequenceId",
            "itemPosition",
            DOMAIN_OBSERVATIONS,
            *auxiliary,
            *([mask_column] if mask_column else []),
        ).write_parquet(temporary)


class WindowOutput:
    indexed: Literal[False] = False

    def __init__(self, run):
        self.run = run
        self.fragments = []
        self.source_path = Path("data") / f"{run.data_name_root}-source-items.parquet"
        self.metadata_path = (
            Path(run.config.project_root)
            / "configs"
            / "metadata_configs"
            / f"{run.data_name_root}.json"
        )
        self.time_index_name = f"data/{run.data_name_root}-image-time-index.parquet"
        self.video_index_dir = f"data/{run.data_name_root}-video-indexes"

    def time_index_path(self):
        return Path(self.run.config.project_root) / self.time_index_name

    @property
    def cleanup_checkpoint(self):
        scratch = Path(self.run.config.project_root) / "data" / self.run.target_dir
        return scratch / "windows-complete.json"

    def capture_source(self, data, captured, part):
        auxiliary = []
        actions = self.run.sequence_table_provenance.get("action_columns")
        if actions:
            source = pl.scan_parquet(self.run.config.preprocessing_data_path)
            fields = (
                *actions.values(),
                *ARRIVAL_AUXILIARY_COLUMNS,
            )
            auxiliary = [
                name
                for name in fields
                if name in source.collect_schema() and name not in captured.columns
            ]
            if auxiliary:
                coords = ["sequenceId", "itemPosition"]
                captured = captured.join(
                    source.select(*coords, *auxiliary).collect(),
                    on=coords,
                    how="left",
                    validate="1:1",
                )
        store_source_rows(
            self.cleanup_checkpoint.parent,
            part,
            captured,
            self.run.config.mask_column,
            auxiliary,
        )
        return data

    def bind_media(self, manifest):
        """Materialized media references already use project-relative paths."""

    def training_sequence_ids(self):
        run = self.run
        path = Path(run.split_paths[0])
        folder = path.with_suffix("")
        files = (
            sorted(folder.glob(f"*.{run.config.write_format}"))
            if folder.is_dir()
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
        metadata["source_observations_path"] = str(self.source_path)
        if self.run.sequence_identities:
            metadata["sequence_identities"] = {
                str(seq): {"episode_id": episode, "group_id": group}
                for seq, (episode, group) in self.run.sequence_identities.items()
            }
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
        if run.config.merge_output:
            paths = plan.intermediate_paths if fragment else plan.split_paths
            merge_window_outputs(shards, paths, run.config.write_format)
            if fragment:
                self.fragments.append(paths)

    def write_static(self, static, fields):
        run = self.run
        path = Path("data") / f"{run.data_name_root}-static.parquet"
        static.write_parquet(Path(run.config.project_root) / path)
        files = [self.metadata_path]
        if not run.config.merge_output:
            files.extend(
                Path(split).with_suffix("") / "metadata.json"
                for split in run.split_paths
            )
        columns = list(fields["column_data_types"])
        for file in files:
            metadata = json.loads(file.read_text())
            _add_static_metadata(metadata, path, columns, fields)
            file.write_text(json.dumps(metadata, indent=4))

    def finish(self):
        run = self.run
        source_parts = self.cleanup_checkpoint.parent / "source-items"
        if source_parts.is_dir():
            destination = Path(run.config.project_root) / self.source_path
            source = Path(run.config.preprocessing_data_path).resolve()
            if (
                destination.resolve() == source
                or source in destination.resolve().parents
                or (
                    run.config.static_data_path
                    and destination.resolve()
                    == Path(run.config.static_data_path).resolve()
                )
            ):
                raise ValueError(
                    f"Source observation output overlaps preprocessing input: {destination}"
                )
            with atomic_path(destination) as temporary:
                pl.scan_parquet(source_parts / "*.parquet").sink_parquet(temporary)
        if self.fragments:
            merge_window_outputs(
                self.fragments, run.split_paths, run.config.write_format
            )
        if not run.config.depth_layouts and not self.cleanup_checkpoint.exists():
            # Only prune before any shards move. A retry of cleanup may find
            # valid shards in the final folder and no longer in scratch.
            if not run.config.merge_output:
                for index, split in enumerate(run.split_paths):
                    folder = Path(split).with_suffix("")
                    if not folder.is_dir():
                        continue
                    pattern = re.compile(
                        rf"{re.escape(run.data_name_root)}(?:-.*)?-split{index}"
                        rf"-\d+-\d+\.{re.escape(run.config.write_format)}"
                    )
                    for part in folder.iterdir():
                        if (
                            pattern.fullmatch(part.name)
                            and not (
                                self.cleanup_checkpoint.parent / part.name
                            ).is_file()
                        ):
                            if part.absolute() not in run.config._owned_window_outputs:
                                raise FileExistsError(
                                    f"Unowned preprocessing output: {part}"
                                )
                            part.unlink()
            write_json_atomic(
                self.cleanup_checkpoint,
                {
                    "data_columns": run.output_features.data_columns,
                    "has_sample_positions": run.has_sample_positions,
                    **run.output_features.metadata(),
                },
                allow_nan=True,
            )
        run._cleanup(run.config.write_format)
        if run._static_source is not None:
            run._finalize_static_source()
            shutil.rmtree(Path(run.config.project_root) / "data" / run.target_dir)


class IndexedOutput:
    indexed: Literal[True] = True
    time_index_name = "item-times.parquet"

    def capture_source(self, data, captured, part):
        return captured

    def __init__(self, run, writer):
        self.run = run
        self.writer = writer
        self.metadata = {}
        self.video_index_dir = str(writer.root / "video-indexes")
        run.target_dir = str(writer.root / "scratch")

    def training_sequence_ids(self):
        return self.writer.split_sequence_ids(0)

    def time_index_path(self):
        path = self.writer.root / self.time_index_name
        self.writer.files.append(path)
        return path

    def bind_media(self, manifest):
        run = self.run
        import os

        destination = run.config._published_directory or self.writer.destination

        def media_path(path):
            return os.path.relpath(Path(run.config.project_root) / path, destination)

        for name, source in manifest["image_sources"].items():
            source["path"] = media_path(run.config.image_sources[name].path)
            paths = source.get("video_index_paths", {})
            for sequence, path in paths.items():
                index_path = Path(path)
                self.writer.files.append(index_path)
                paths[sequence] = str(index_path.relative_to(self.writer.root))
        if prefix := manifest.get("preconditioning_image"):
            assert run.config.preconditioning_image is not None
            prefix["paths"] = {
                name: media_path(path)
                for name, path in run.config.preconditioning_image.paths.items()
            }

    def write_static(self, static, fields):
        self.writer.write_static(static)
        columns = list(fields["column_data_types"])
        _add_static_metadata(self.metadata, "static.parquet", columns, fields)

    def write_metadata(self, metadata, columns):
        run = self.run
        self.feature_columns = columns
        names = (
            ["predict"]
            if run.indexed_prediction
            else [str(index) for index in range(run.n_splits)]
        )
        metadata.update(
            split_paths=[f"{name}.split.json" for name in names],
            indexed_views=names,
            split_names=["predict"]
            if run.indexed_prediction
            else list(run.config.splits),
            indexed_passthrough=run.config.indexed_passthrough,
            fit_split_indices=(
                []
                if run.config.metadata_config_path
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
            views = (
                {}
                if run.indexed_prediction
                else _place_sequence_windows_for_splits(
                    arrays,
                    start,
                    stop,
                    run.config,
                    run.window_plan,
                    assignments,
                )
            )
            seq = int(arrays.sequence_ids[start])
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
        original = (
            Path(run.config.project_root) / run.config.metadata_config_path
            if run.config.metadata_config_path
            else None
        )
        self.writer.publish(
            self.metadata,
            feature_columns=self.feature_columns,
            original_metadata=original,
            provenance=run.source_provenance(),
        )
