"""Filesystem versions and locations of inputs consumed by training."""

import json
from pathlib import Path

from sequifier.planning.artifacts import ProjectFiles, differences

GROUPS = ("folders", "views", "media", "sequences")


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
                manifest = json.loads(path.read_bytes())
                current = [
                    entry["path"]
                    for entry in [manifest["sequence_metadata"], *manifest["shards"]]
                ]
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
        self.validation_only: set[str] = set()
        self._embedded_references: set[str] = set()

    @property
    def protected_paths(self):
        return self.roots | {Path(path) for path in self.identity}

    def selection(self):
        return {
            "validation_only": sorted(self.validation_only),
            "folders": self.folders,
            "views": self.views,
            "sequences": self.sequences,
            "media": {
                str(path.absolute()): list(names) for path, names in self._media.items()
            },
        }

    def _record(self, path, resolved, version, *, validation_only=False):
        name = str(path)
        if validation_only and name not in self.identity:
            self.validation_only.add(name)
        elif not validation_only:
            self.validation_only.discard(name)
        if self._paths.setdefault(path, resolved) != resolved:
            raise ValueError(f"Training dependency moved: {path}")
        if self.identity.setdefault(name, version) != version:
            raise ValueError(f"Training dependency changed during preparation: {path}")

    def add(self, path, version=None, *, validation_only=False):
        path = Path(path).absolute()
        resolved = path.resolve()
        if version is None:
            version = self.project.require([path])[self.project.name(path)]
        self._record(path, resolved, version, validation_only=validation_only)
        return version

    def read_json(self, path: Path):
        self.add(path)
        return json.loads(path.read_bytes())

    def include(self, versions):
        for path, version in versions.items():
            self.add(path, version)

    def include_files(self, other, paths):
        for path in paths:
            path = Path(path).absolute()
            resolved = other._paths[path]
            self._record(
                path,
                resolved,
                other.identity[str(path)],
                validation_only=str(path) in other.validation_only,
            )

    def add_reference(self, path, checkpoint_version):
        resolved = str(path.absolute())
        if checkpoint_version is None and resolved in self._embedded_references:
            # A later phase can still need this same file to create its reference.
            self.add(path)
            self._embedded_references.remove(resolved)
            return
        try:
            self.add(path)
        except FileNotFoundError:
            if checkpoint_version is None:
                raise
            self.add(path, checkpoint_version)
            self._embedded_references.add(resolved)

    def add_prepared_split(
        self, path: Path, *, storage_form=None, include_media=False
    ) -> tuple[Path, ...]:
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
            self.folders[str(path.absolute())] = members
            files = tuple(path / member for member in members)
        elif form == "indexed":
            view = IndexedView.load(path)
            self.views[str(path.absolute())] = view.selected_members()
            files = view.input_files(include_media=include_media)
            checked = view.validation_only_files()
            for file in files:
                self.add(file, validation_only=file in checked)
            return (path,)
        else:
            files = (path,)
        for file in files:
            self.add(file)
        return files

    def add_media_directory(self, directory, files):
        self.roots.add(directory.resolve())
        self._media[directory] = tuple(file.name for file in files)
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

    def validate(self, expected):
        if changed := [
            p
            for p in differences(expected, self.identity)
            if p not in self.validation_only
        ]:
            raise ValueError(
                f"Training dependencies differ from checkpoint: {changed[:10]}"
            )

    def revalidate(self):
        from sequifier.io.images import media_files

        for directory, files in self._media.items():
            current = media_files(str(directory), str(directory.parent))
            if tuple(file.name for file in current) != files:
                raise ValueError(f"Training media directory changed: {directory}")
        for path, resolved in self._paths.items():
            if path.resolve() != resolved:
                raise ValueError(f"Training dependency moved: {path}")
        for path, version in self.identity.items():
            current = self.project.inventory([path])[self.project.name(path)]
            if current is None and path in self._embedded_references:
                continue
            if current != version:
                raise ValueError(f"Training dependency changed: {path}")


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
                saved.get(str(path.absolute()))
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
