"""Filesystem versions and locations of inputs consumed by training."""

import json
import os
from pathlib import Path

from sequifier.diagnostics import InputError, brief, field_diff
from sequifier.planning.artifacts import ProjectFiles, require_same_inputs

GROUPS = ("folders", "views", "media", "sequences")


def dependency_path(path):
    """Match checkpoint inventory normalization without dereferencing symlinks."""
    return os.path.abspath(path)


def portable_groups(selection, project):
    return {
        kind: {
            project.name(path): members
            for path, members in selection.get(kind, {}).items()
        }
        for kind in GROUPS
        if selection.get(kind)
    }


def changed_groups(groups, project):
    """Read only the directory entries or small manifest that selects each group."""
    from sequifier.io.folder_dataset import folder_shards
    from sequifier.io.images import media_files
    from sequifier.io.indexed_sequences import IndexedView

    for kind in GROUPS:
        for name, previous in groups.get(kind, {}).items():
            path = project.path(name)
            if kind == "views":
                current = IndexedView.load(path).selected_members()
            elif kind == "folders":
                manifest = json.loads((path / "metadata.json").read_bytes())
                current = [entry["path"] for entry in folder_shards(path, manifest)]
            elif kind == "media":
                current = [
                    member.name for member in media_files(str(path), str(project.root))
                ]
            else:
                from sequifier.trajectory.manifest import sequence_members

                if not path.is_file():
                    yield name
                    continue
                current = sequence_members(json.loads(path.read_bytes()))
            if current != previous:
                yield name


class DependencyManifest:
    def __init__(self, root: str | Path = "."):
        self.project = ProjectFiles(root)
        self.folders = {}
        self.views = {}
        self.sequences = {}
        self.identity: dict[str, dict] = {}
        self.roots: set[Path] = set()
        self._media: dict[Path, tuple[str, ...]] = {}
        self._paths: dict[Path, Path] = {}
        self._embedded_references: set[str] = set()

    @property
    def protected_paths(self):
        return self.roots | {Path(path) for path in self.identity}

    def selection(self):
        return {
            "folders": self.folders,
            "views": self.views,
            "sequences": self.sequences,
            "media": {str(path): list(names) for path, names in self._media.items()},
        }

    def _record(self, path, resolved, version):
        name = str(path)
        if self._paths.setdefault(path, resolved) != resolved:
            raise InputError(f"Training dependency moved: {path}")
        if self.identity.setdefault(name, version) != version:
            raise InputError(f"Training dependency changed during preparation: {path}")

    def add(self, path, version=None):
        path = Path(dependency_path(path))
        resolved = path.resolve()
        if version is None:
            version = self.project.require([path])[self.project.name(path)]
        self._record(path, resolved, version)
        return version

    def read_json(self, path: Path):
        self.add(path)
        return json.loads(path.read_bytes())

    def include(self, versions):
        for path, version in versions.items():
            self.add(path, version)

    def include_files(self, other, paths):
        for path in paths:
            path = Path(dependency_path(path))
            resolved = other._paths[path]
            self._record(
                path,
                resolved,
                other.identity[str(path)],
            )

    def add_reference(self, path, checkpoint_version):
        name = dependency_path(path)
        if checkpoint_version is None and name in self._embedded_references:
            # A later phase can still need this same file to create its reference.
            self.add(path)
            self._embedded_references.remove(name)
            return
        try:
            self.add(path)
        except FileNotFoundError:
            if checkpoint_version is None:
                raise
            self.add(path, checkpoint_version)
            self._embedded_references.add(name)

    def add_prepared_split(self, path: Path, *, storage_form=None) -> None:
        """Resolve the split's physical inputs and record what selected them."""
        from sequifier.config.metadata import validate_persisted_metadata_versions
        from sequifier.io.indexed_sequences import IndexedView, prepared_split_form

        form = storage_form or prepared_split_form(path)
        if form == "folder":
            self.roots.add(path.resolve())
            metadata = self.read_json(path / "metadata.json")
            validate_persisted_metadata_versions(metadata)
            from sequifier.io.folder_dataset import folder_shards

            members = [shard["path"] for shard in folder_shards(path, metadata)]
            self.folders[dependency_path(path)] = members
            files = tuple(path / member for member in members)
        elif form == "indexed":
            self.add_indexed_view(IndexedView.load(path))
            return
        else:
            files = (path,)
        for file in files:
            self.add(file)

    def add_indexed_view(self, view, *, include_media=False):
        self.views[dependency_path(view.path)] = view.selected_members()
        for file in view.input_files(include_media=include_media):
            self.add(file)

    def add_sequence_manifest(self, path, members):
        self.sequences[dependency_path(path)] = members

    def add_media_directory(self, directory, files):
        self.roots.add(directory.resolve())
        self._media[Path(dependency_path(directory))] = tuple(
            file.name for file in files
        )
        for path in files:
            self.add(path)

    def merge(self, other):
        self.include_files(other, other._paths)
        self.roots.update(other.roots)
        self._media.update(other._media)
        self.folders.update(other.folders)
        self.views.update(other.views)
        self.sequences.update(other.sequences)
        self._embedded_references.update(other._embedded_references)

    def substitute_prepared_inputs(self, directory, sources):
        """A transient view depends on the collected data and its preparation recipe."""

        def exclude_workspace(mapping: dict):
            for path in list(mapping):
                if Path(path).is_relative_to(directory):
                    del mapping[path]

        for mapping in (
            self.identity,
            self._paths,
            self._media,
            self.folders,
            self.views,
            self.sequences,
        ):
            exclude_workspace(mapping)
        self.roots = {path for path in self.roots if not path.is_relative_to(directory)}
        self.merge(sources)

    def validate(self, expected, *, extending=False):
        actual = self.identity
        if extending:
            from sequifier.artifacts.extension import prefix_items

            actual = prefix_items(expected, actual)
        require_same_inputs(
            expected, actual, "Training dependencies differ from checkpoint"
        )

    def revalidate(self):
        from sequifier.io.images import media_files

        for directory, files in self._media.items():
            current = media_files(str(directory), str(directory.parent))
            names = tuple(file.name for file in current)
            if names != files:
                raise InputError(
                    f"Training media directory changed: {directory}. {field_diff(files, names)}"
                )
        for path, resolved in self._paths.items():
            if path.resolve() != resolved:
                raise InputError(f"Training dependency moved: {path}")
        for path, version in self.identity.items():
            current = self.project.inventory([path])[self.project.name(path)]
            if current is None and path in self._embedded_references:
                continue
            if current != version:
                reason = (
                    "missing"
                    if current is None
                    else brief(
                        key
                        for key in sorted(version.keys() | current.keys())
                        if version.get(key) != current.get(key)
                    )
                )
                raise InputError(f"Training dependency changed: {path} ({reason})")


def add_initialization(manifest, config, incoming=None):
    if path := incoming or config.initialize_from:
        manifest.add(Path(config.project_root) / path)


def _add_loader_media(manifest, view):
    from sequifier.io.images import media_files

    root = Path(view.project_root)
    if view.static_columns and view.static_features_path:
        manifest.add(root / view.static_features_path)
    media = []
    for source in view.image_sources.values():
        if source.path:
            media.append(source.path)
        if source.time_index_path:
            manifest.add(root / source.time_index_path)
        for path in source.video_index_paths.values():
            manifest.add(root / path)
    if view.preconditioning_image and view.preconditioning_image.paths:
        media.extend(view.preconditioning_image.paths.values())
    for path in media:
        manifest.add_media_directory(root / path, media_files(path, view.project_root))


def supervised_dependencies(config, incoming=None):
    from sequifier.config.train_config import dataset_part_view

    manifest = DependencyManifest(config.project_root)
    root = Path(config.project_root)
    add_initialization(manifest, config, incoming)
    for path in config.model_metadata_paths.values():
        manifest.add(path)
    for name, dataset in config.dataset_training.items():
        for part_name, part in dataset.parts.items():
            if part.metadata_from_file:
                manifest.add(root / part.metadata_config_path)
            for split in set(part.split_paths.values()):
                manifest.add_prepared_split(Path(split), storage_form=part.storage_form)
            _add_loader_media(
                manifest,
                dataset_part_view(
                    config, name, part_name, batch_size=1, window_stride=None
                ),
            )
    return manifest


def policy_dependencies(
    config, prepared, inputs, *, saved=None, committed_reference_count=0
):
    manifest = DependencyManifest(config.project_root)
    add_initialization(manifest, config)
    if path := config.parent.model_metadata_paths.get(config.policy.interface_name):
        manifest.add(path)
    for index, phase in enumerate(config.phases):
        _, _, data = prepared.phase_dependencies(
            config.parent.policy_data, phase, inputs
        )
        manifest.merge(data)
        reference = phase.reference_config
        if reference and reference.path:
            path = Path(config.project_root) / reference.path
            version = (
                saved.get(dependency_path(path))
                if saved is not None and index < committed_reference_count
                else None
            )
            manifest.add_reference(path, version)
    return manifest


def add_backbone_revision(manifest, config, revision_id):
    repository = config.execution.backbone.repository
    if repository is not None and revision_id is not None:
        directory = Path(config.backbone_repository_path) / "revisions" / revision_id
        manifest.add(directory / "manifest.json")
        manifest.add(directory / "weights.pt")
