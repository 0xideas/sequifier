"""Resolve sequence source files, manifests, and declared formats."""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from sequifier.artifacts.dependencies import DependencyManifest
from sequifier.config.metadata import DatasetMetadata, load_dataset_metadata
from sequifier.config.policy_train_config import SequenceSourceConfig
from sequifier.io.action_record import RecordedActions
from sequifier.trajectory.manifest import committed_member, read_sequence_manifest

if TYPE_CHECKING:
    from sequifier.io.indexed_sequences import IndexedView


def _source_files(source, root, metadata, dependencies, include_static):
    manifest = None
    recorded = None
    static_path = (
        root / source.static_data_path
        if include_static and source.static_data_path
        else None
    )
    if source.split is not None:
        index = metadata.named_split_index(source.split)
        paths = [root / metadata.split_paths[index]]
    elif source.manifest_path is None:
        paths = [root / path for path in source.paths]
    else:
        manifest_path = root / source.manifest_path
        manifest = read_sequence_manifest(manifest_path, dependencies)
        directory = manifest_path.parent
        paths = [
            committed_member(directory, shard["path"]) for shard in manifest["shards"]
        ]
        metadata_entry = manifest.get("sequence_metadata")
        recorded = (
            manifest_path
            if include_static and "static_records" in manifest
            else committed_member(directory, metadata_entry["path"])
            if include_static and metadata_entry is not None
            else None
        )
        static_path = static_path or recorded
    if not paths or len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("sources require nonempty, unique paths")
    return paths, manifest, static_path, recorded


@dataclass(frozen=True)
class ResolvedSequenceSource:
    declaration: SequenceSourceConfig
    project_root: Path
    paths: tuple[Path, ...]
    view: "IndexedView | None"
    metadata: DatasetMetadata | None
    static_path: Path | None
    dependencies: DependencyManifest
    manifest: dict | None = None
    recorded_static: Path | None = None

    @property
    def source_provenance(self):
        source = self.view.dataset if self.view else self.manifest or {}
        return (
            source.get("provenance") or getattr(self.metadata, "provenance", None) or {}
        )

    @property
    def recorded_action_columns(self):
        recorded = (self.manifest or {}).get("action_columns")
        return recorded or self.source_provenance.get("action_columns")

    def action_mapping(self, policy):
        mask_column = (
            (self.manifest or {}).get("mask_column")
            or self.declaration.mask_column
            or (self.metadata and self.metadata.raw_mask_column)
            or policy.raw_mask_column
        )
        return RecordedActions(
            policy,
            self.declaration.action_columns,
            self.recorded_action_columns,
            mask_column=mask_column,
        )

    def provenance(self):
        """Confirm the published dataset still describes the inputs we read."""
        self.dependencies.revalidate()
        from sequifier.planning.settings import portable_settings

        project = self.dependencies.project
        return {
            "source": portable_settings(
                self.declaration.model_dump(mode="json"), project
            ),
            "files": sorted(project.name(path) for path in self.dependencies.identity),
        }


def _require_item_table(path):
    """Distinguish raw item tables from window files using only their schema."""
    import polars as pl

    suffix = path.suffix.lower()
    if not path.is_dir() and suffix in {".csv", ".parquet"}:
        schema = (
            pl.read_parquet_schema(path)
            if suffix == ".parquet"
            else pl.scan_csv(path, infer_schema_length=0).collect_schema()
        )
        if {"sequenceId", "itemPosition"} <= schema.keys():
            return
    raise ValueError(
        f"{path}: select a CSV/Parquet item table with sequenceId and itemPosition, "
        "an indexed split manifest, or a sequence dataset using manifest_path"
    )


def resolve_source(
    source: SequenceSourceConfig,
    project_root: str | Path = ".",
    *,
    include_static: bool = True,
) -> ResolvedSequenceSource:
    from sequifier.io.indexed_sequences import IndexedView, is_indexed_view

    root = Path(project_root).resolve()
    dependencies = DependencyManifest(root)
    metadata_path = (
        root / source.metadata_config_path if source.metadata_config_path else None
    )
    metadata = None
    if metadata_path is not None:
        dependencies.add(metadata_path)
        metadata = load_dataset_metadata(str(metadata_path))
    # Keep manifest-relative locations for symlink revalidation.
    paths, manifest, static_path, recorded = _source_files(
        source, root, metadata, dependencies, include_static
    )

    view = None
    if manifest is not None:
        assert source.manifest_path is not None
        if source.encoding != "raw" or source.episode_end != "unknown":
            raise ValueError(
                "committed sequence data already declares its encoding and boundaries"
            )
    elif (
        source.split is not None
        or source.format == "prepared"
        or (source.format == "auto" and len(paths) == 1 and is_indexed_view(paths[0]))
    ):
        if len(paths) != 1 or not is_indexed_view(paths[0]):
            raise ValueError(
                "Prepared policy sources require one indexed split manifest"
            )
        view = IndexedView.load(paths[0])
        for label, configured, stored in (
            ("metadata", metadata_path, view.metadata_path),
            ("static data", static_path, view.static_path),
        ):
            if configured and (
                not stored or configured.resolve() != Path(stored).resolve()
            ):
                raise ValueError(f"Indexed sources resolve {label} from the view")
        dependencies.add_indexed_view(view, include_media=True)
        metadata = view.metadata()
        static_path = Path(view.static_path) if view.static_path else None
    if view is None:
        if source.encoding == "model" and metadata is None:
            raise ValueError("Model-encoded tables require metadata_config_path")
        for path in paths:
            dependencies.add(path)
            if manifest is None:
                _require_item_table(path)
        for table in {static_path, recorded} - {None}:
            dependencies.add(table)
    return ResolvedSequenceSource(
        source,
        root,
        tuple(path.absolute() for path in paths),
        view,
        metadata,
        static_path,
        dependencies,
        manifest,
        recorded,
    )
