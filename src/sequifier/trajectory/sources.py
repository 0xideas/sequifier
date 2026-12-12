"""Resolve sequence source files, manifests, and declared formats."""

from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG
from typing import TYPE_CHECKING

from sequifier.artifacts.dependencies import DependencyManifest
from sequifier.config.metadata import DatasetMetadata, load_dataset_metadata
from sequifier.config.policy_train_config import SequenceSourceConfig
from sequifier.contract_versions import ContractVersions, require_contract_version

if TYPE_CHECKING:
    from sequifier.io.images import ImageStore
    from sequifier.io.indexed_sequences import IndexedView


def committed_parquet_path(directory, entry):
    if (
        not isinstance(entry, dict)
        or not isinstance(entry.get("path"), str)
        or not entry["path"]
    ):
        raise ValueError("each manifest entry requires a nonempty path")
    path = directory / entry["path"]
    if Path(entry["path"]).is_absolute() or not path.resolve().is_relative_to(
        directory.resolve()
    ):
        raise ValueError(f"Invalid manifest member: {entry['path']}")
    stat = path.stat()
    if not S_ISREG(stat.st_mode):
        raise ValueError(f"Expected a committed Parquet file: {path}")
    return path


def _source_files(source, root, metadata, dependencies):
    manifest = None
    if source.split is not None:
        index = metadata.named_split_index(source.split)
        paths = [root / metadata.split_paths[index]]
    elif source.manifest_path is None:
        paths = [root / path for path in source.paths]
    else:
        manifest_path = root / source.manifest_path
        manifest = dependencies.read_json(manifest_path)
        if not isinstance(manifest, dict):
            raise ValueError("Source manifest must be a mapping")
        manifest_format = manifest.get("format")
        if manifest_format != "sequifier.sequence-data":
            raise ValueError(f"Unsupported source manifest format {manifest_format!r}")

        require_contract_version(
            manifest_format,
            manifest.get("version"),
            ContractVersions.SEQUENCE_DATA_MANIFEST,
        )
        entries = manifest.get("shards")
        if not isinstance(entries, list) or not entries:
            raise ValueError("source manifest requires a nonempty shards list")
        dependencies.sequences[str(manifest_path)] = [
            e["path"] for e in [manifest["sequence_metadata"], *entries]
        ]
        paths = [
            committed_parquet_path(manifest_path.parent, entry) for entry in entries
        ]
    if not paths or len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("sources require nonempty, unique paths")
    return paths, manifest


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
    image_store: "ImageStore | None" = None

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
) -> ResolvedSequenceSource:
    from sequifier.io.indexed_sequences import IndexedView, is_indexed_view

    root = Path(project_root).resolve()
    dependencies = DependencyManifest(root)
    metadata_path = (
        root / source.metadata_config_path if source.metadata_config_path else None
    )
    static_path = root / source.static_data_path if source.static_data_path else None
    metadata = None
    if metadata_path is not None:
        dependencies.add(metadata_path)
        metadata = load_dataset_metadata(str(metadata_path))
    # Keep manifest-relative locations for symlink revalidation.
    paths, manifest = _source_files(source, root, metadata, dependencies)

    view = None
    if manifest is not None:
        assert source.manifest_path is not None
        if source.encoding != "raw" or source.episode_end != "unknown":
            raise ValueError(
                "committed sequence data already declares its encoding and boundaries"
            )
        static_path = committed_parquet_path(
            (root / source.manifest_path).parent, manifest["sequence_metadata"]
        )
    elif (
        source.split is not None
        or source.format == "prepared"
        or (source.format == "auto" and len(paths) == 1 and is_indexed_view(paths[0]))
    ):
        if len(paths) != 1 or paths[0].suffix.lower() != ".json":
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
        if static_path is not None:
            dependencies.add(static_path)
    return ResolvedSequenceSource(
        source,
        root,
        tuple(path.absolute() for path in paths),
        view,
        metadata,
        static_path,
        dependencies,
        manifest,
    )
