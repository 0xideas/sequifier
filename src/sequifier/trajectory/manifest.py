"""Locations selected by a sequence manifest or its public commit pointer."""

import json
from pathlib import Path
from stat import S_ISREG

from sequifier.contract_versions import ContractVersions, require_contract_version


def committed_member(directory, name):
    if not isinstance(name, str) or not name:
        raise ValueError("Each manifest entry requires a nonempty path")
    path = directory / name
    if Path(name).is_absolute() or not path.resolve().is_relative_to(
        directory.resolve()
    ):
        raise ValueError(f"Invalid manifest member: {name}")
    stat = path.stat()
    if not S_ISREG(stat.st_mode):
        raise ValueError(f"Expected a committed file: {path}")
    return path


def sequence_members(manifest, *, include_static=True):
    if "commit" in manifest:
        return [manifest["commit"]]
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError("Source manifest requires a nonempty shards list")
    metadata = manifest.get("sequence_metadata")
    entries = [metadata, *shards] if include_static and metadata is not None else shards
    return [entry["path"] for entry in entries]


def read_sequence_manifest(path, dependencies=None):
    def read(member):
        manifest = (
            dependencies.read_json(member)
            if dependencies is not None
            else json.loads(member.read_bytes())
        )
        if (
            not isinstance(manifest, dict)
            or manifest.get("format") != "sequifier.sequence-data"
        ):
            raise ValueError(f"Expected a sequence manifest at {member}")
        require_contract_version(
            manifest["format"],
            manifest.get("version"),
            ContractVersions.SEQUENCE_DATA_MANIFEST,
        )
        if dependencies is not None:
            dependencies.sequences[str(member)] = sequence_members(manifest)
        return manifest

    manifest = read(path)
    if "commit" in manifest:
        path = committed_member(path.parent, manifest["commit"])
        manifest = read(path)
        if "commit" in manifest:
            raise ValueError("A sequence commit must directly describe its shards")
    return path, manifest


def sequence_files(public, *, include_static=True):
    """Enumerate both manifests and the data selected by the immutable commit."""
    commit, manifest = read_sequence_manifest(public)
    yield public
    if public != commit:
        yield commit
    for name in sequence_members(manifest, include_static=include_static):
        yield committed_member(commit.parent, name)
