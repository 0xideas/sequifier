import contextlib
import json
import uuid
from collections import Counter
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeGuard

import torch
from pydantic import BaseModel
from torch import Tensor, nn

from sequifier.contract_versions import ContractVersions, require_contract_version
from sequifier.diagnostics import InputError, brief, field_diff
from sequifier.io.atomic import atomic_save, write_json_atomic
from sequifier.planning.artifacts import setting_difference
from sequifier.planning.ownership import output_directory, published
from sequifier.typechecking import beartype

ARTIFACT_TYPE = "sequifier_backbone"
SUPPORTED_DTYPES = {
    torch.bool,
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
}


@beartype
def canonical_architecture(architecture: Any) -> dict[str, Any]:
    if isinstance(architecture, BaseModel):
        return architecture.model_dump(mode="json")
    if not isinstance(architecture, dict):
        raise TypeError("Backbone architecture must be a mapping or Pydantic model.")
    return architecture


@beartype
def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Unable to read backbone repository metadata {path}: {exc}"
        ) from exc
    if not isinstance(value, dict):
        raise ValueError(f"Backbone repository metadata {path} must be an object.")
    return value


def _valid_revision_id(value: object) -> TypeGuard[str]:
    return (
        isinstance(value, str)
        and value not in {"", ".", ".."}
        and Path(value).name == value
    )


@beartype
def latest_pointer(repository_path: Path) -> dict[str, Any] | None:
    path = repository_path / "latest.json"
    if not path.exists():
        return None
    pointer = _read_json(path)
    if not isinstance(pointer.get("revision_id"), str):
        raise ValueError(f"Backbone latest pointer {path} has no revision_id.")
    revision_id = pointer["revision_id"]
    if not _valid_revision_id(revision_id):
        raise ValueError(f"Backbone latest pointer {path} has an unsafe revision_id.")
    parent = pointer["parent_revision_id"]
    if parent is not None and not isinstance(parent, str):
        raise ValueError(
            f"Backbone latest pointer {path} has an invalid parent_revision_id."
        )
    return pointer


def _read_manifest(path):
    manifest = _read_json(path)
    require_contract_version(
        "backbone repository manifest",
        manifest.get("format_version"),
        ContractVersions.BACKBONE_MANIFEST,
    )
    return manifest


@beartype
def select_revision(
    backbone_config: Any, directory: str | None, *, revision_id: str | None = None
) -> dict[str, Any] | None:
    repository = backbone_config.repository
    if repository is None:
        return None

    if directory is None:
        raise ValueError("A configured backbone repository requires a directory.")
    repository_path = Path(directory)
    pointer = latest_pointer(repository_path) if revision_id is None else None
    if revision_id is None and pointer is None:
        if repository.load_policy == "required":
            raise FileNotFoundError(
                f"Required backbone revision does not exist in {repository_path}."
            )
        return None

    if pointer is not None:
        revision_id = pointer["revision_id"]
    if not _valid_revision_id(revision_id):
        raise ValueError("Invalid backbone revision identity")
    revision_path = repository_path / "revisions" / revision_id
    manifest_path = revision_path / "manifest.json"
    weights_path = revision_path / "weights.pt"
    if not manifest_path.is_file() or not weights_path.is_file():
        raise ValueError(
            f"Backbone revision {revision_id!r} is incomplete in {revision_path}."
        )
    manifest = _read_manifest(manifest_path)
    checks = {
        "artifact_type": (manifest.get("artifact_type"), ARTIFACT_TYPE),
        "backbone_id": (manifest.get("backbone_id"), repository.backbone_id),
        "revision_id": (manifest.get("revision_id"), revision_id),
        "architecture": (
            manifest.get("architecture"),
            canonical_architecture(backbone_config.architecture),
        ),
    }
    if pointer is not None:
        checks["parent_revision_id"] = (
            manifest["parent_revision_id"],
            pointer["parent_revision_id"],
        )
    mismatches = [
        diff
        for name, (actual, expected) in checks.items()
        if (diff := setting_difference(actual, expected, name))
    ]
    if mismatches:
        raise ValueError(
            f"Incompatible backbone revision {revision_id!r}: " + "; ".join(mismatches)
        )
    return {
        "repository_path": str(repository_path),
        "revision_id": revision_id,
        "parent_revision_id": manifest["parent_revision_id"],
        "manifest": manifest,
        "weights_path": str(weights_path),
    }


def _validate_dtypes(state_dict: dict[str, Tensor]) -> None:
    invalid_dtypes = {
        key: str(value.dtype)
        for key, value in state_dict.items()
        if value.dtype not in SUPPORTED_DTYPES
    }
    if invalid_dtypes:
        counts = Counter(invalid_dtypes.values())
        raise InputError(
            f"Backbone state dict contains unsupported dtypes: {dict(counts)}. "
            f"Affected parameters: {brief(invalid_dtypes)}"
        )


@beartype
def _validate_state_dict(backbone: nn.Module, state_dict: Any) -> None:
    if not isinstance(state_dict, dict) or not all(
        isinstance(key, str) and isinstance(value, Tensor)
        for key, value in state_dict.items()
    ):
        raise ValueError(
            "Backbone weights must be a string-to-tensor state dictionary."
        )

    expected = backbone.state_dict()
    if set(state_dict) != set(expected):
        raise InputError(
            f"Backbone state-dict keys do not match exactly: {field_diff(expected, state_dict)}"
        )
    _validate_dtypes(state_dict)
    shape_mismatches = {
        key: (tuple(value.shape), tuple(expected[key].shape))
        for key, value in state_dict.items()
        if value.shape != expected[key].shape
    }
    if shape_mismatches:
        examples = (
            f"{key}: expected {expected_shape}, found {actual_shape}"
            for key, (actual_shape, expected_shape) in shape_mismatches.items()
        )
        raise InputError(
            f"Backbone state dict contains incompatible shapes ({len(shape_mismatches)}): {brief(examples)}"
        )


@beartype
def load_revision(backbone: nn.Module, selected_revision: dict[str, Any]) -> None:
    state_dict = torch.load(
        selected_revision["weights_path"], map_location="cpu", weights_only=True
    )
    _validate_state_dict(backbone, state_dict)
    backbone.load_state_dict(state_dict, strict=True)


@beartype
def _new_revision_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{timestamp}-{uuid.uuid4().hex[:12]}"


@contextlib.contextmanager
def _publication_lock(repository_path: Path) -> Iterator[None]:
    """Serialize the parent check and publication across processes on POSIX."""
    import fcntl

    # Keep the lock file: unlinking it can let writers lock different inodes.
    with (repository_path / ".publish.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _publication_result(directory, parent_revision_id):
    return {
        "success": True,
        "revision_id": directory.name,
        "parent_revision_id": parent_revision_id,
        "manifest_path": str(directory / "manifest.json"),
        "weights_path": str(directory / "weights.pt"),
    }


@beartype
def publish_revision(
    backbone: nn.Module,
    backbone_config: Any,
    directory: str | None,
    *,
    parent_revision_id: str | None,
    source_run_id: str,
    source_epoch: int,
) -> dict[str, Any]:
    return _publish_state(
        backbone.state_dict(),
        backbone_config,
        directory,
        parent_revision_id,
        source_run_id,
        {"source_epoch": source_epoch},
    )


def publish_selected_backbone(config, model_state, parent_revision_id, run_id, commits):
    """Publish the backbone of the committed handoff, including on recovery replay."""
    state = {
        name.removeprefix("backbone."): tensor
        for name, tensor in model_state.items()
        if name.startswith("backbone.")
    }
    # A phase can select an earlier phase's best weights. Identify the actual
    # handoff by its committing session and phase, even when weights coincide.
    phase = commits[-1].result
    return _publish_state(
        state,
        config.execution.backbone,
        config.backbone_repository_path,
        parent_revision_id,
        run_id,
        {
            "completed_phase_index": phase["index"],
            "source_session_id": phase["provenance"]["session_id"],
            "source_phase_index": phase["selected_phase_index"],
            "selected_transaction": phase["selected_transaction"],
        },
        prefix={
            (commit.result["index"], commit.result["provenance"]["session_id"])
            for commit in commits[:-1]
        },
    )


def _committed_history(revisions_path, revision_id, stop):
    """Return committed revisions since initialization, oldest first."""
    history = {}
    while revision_id is not None and revision_id != stop:
        if not _valid_revision_id(revision_id) or revision_id in history:
            raise ValueError("Invalid backbone repository revision ancestry")
        directory = revisions_path / revision_id
        manifest = _read_manifest(directory / "manifest.json")
        history[revision_id] = manifest
        revision_id = manifest["parent_revision_id"]
    return reversed(history.items())


def _publish_state(
    state,
    backbone_config,
    directory,
    parent_revision_id,
    source_run_id,
    selection,
    *,
    prefix=(),
):
    repository = backbone_config.repository
    if repository is None:
        return {"success": False, "reason": "repository_not_configured"}

    if not repository.publish:
        return {"success": False, "reason": "publication_disabled"}

    repository_path = Path(directory)
    revisions_path = repository_path / "revisions"
    output_directory(revisions_path)

    with _publication_lock(repository_path):
        pointer = latest_pointer(repository_path)
        current_revision_id = pointer["revision_id"] if pointer else None
        # Only the checkpoint's own earlier handoffs can advance its parent.
        # On replay the published selection may precede a newer writer.
        for revision_id, previous in _committed_history(
            revisions_path, current_revision_id, parent_revision_id
        ):
            if (
                previous["parent_revision_id"] != parent_revision_id
                or previous["source_run_id"] != source_run_id
                or previous["backbone_id"] != repository.backbone_id
            ):
                break
            if selection.items() <= previous.items():
                return _publication_result(
                    revisions_path / revision_id, parent_revision_id
                )
            handoff = (
                previous.get("completed_phase_index"),
                previous.get("source_session_id"),
            )
            if handoff not in prefix:
                break
            parent_revision_id = revision_id
        if current_revision_id != parent_revision_id:
            return {
                "success": False,
                "reason": "compare_and_swap_conflict",
                "expected_parent_revision_id": parent_revision_id,
                "current_revision_id": current_revision_id,
            }

        if not state:
            raise ValueError("Cannot publish an empty backbone state dictionary")
        _validate_dtypes(state)
        revision_id = _new_revision_id()
        revision_path = revisions_path / revision_id
        revision_path.mkdir(exist_ok=False)
        published([revision_path])
        weights_path = revision_path / "weights.pt"
        state_dict = {key: value.detach().cpu().clone() for key, value in state.items()}
        atomic_save(weights_path, state_dict)

        architecture = canonical_architecture(backbone_config.architecture)
        manifest = {
            "artifact_type": ARTIFACT_TYPE,
            "format_version": ContractVersions.BACKBONE_MANIFEST,
            "backbone_id": repository.backbone_id,
            "revision_id": revision_id,
            "parent_revision_id": parent_revision_id,
            "architecture": architecture,
            "source_run_id": source_run_id,
            **selection,
        }
        write_json_atomic(revision_path / "manifest.json", manifest)
        write_json_atomic(
            repository_path / "latest.json",
            {
                "revision_id": revision_id,
                "parent_revision_id": parent_revision_id,
            },
        )
        return _publication_result(revision_path, parent_revision_id)
