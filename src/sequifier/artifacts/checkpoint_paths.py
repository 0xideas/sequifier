"""Rebind checkpoint-local paths when an exact recovery moves to another project root."""

from pathlib import Path
from typing import Any

from sequifier.config.identifiers import CHECKPOINT_INVENTORIES
from sequifier.planning.artifacts import ProjectFiles
from sequifier.planning.settings import OPAQUE_FIELDS, PATH_FIELDS

# Runtime configs contain both project-bound paths and paths relative to a dataset.
# Mark the former so loading a checkpoint preserves the base of each reference.
_PATH_VALUES = PATH_FIELDS | {"project_root", "collection_snapshot"}
_OPAQUE = OPAQUE_FIELDS | {
    "command_identity",
    "model_state_dict",
    "last_weights",
    "candidate_weights",
    "optimizer",
    "optimization",
    "random",
    "random_by_rank",
    "random_state",
    "integration_state",
    "networks",
    "incoming_actor",
    "frozen_reference_weights",
    "adapter_config",
    "environment_state",
    "id_maps",
    "config",
    "adapter_kwargs",
    "kwargs",
}


def recovery_paths(value: dict, project_root, *, loading) -> dict:
    project = ProjectFiles(project_root)

    def bindings(value):
        if isinstance(value, str) and not loading and Path(value).is_absolute():
            return {"project_path": project.name(value)}
        if isinstance(value, dict):
            if loading and value.keys() == {"project_path"}:
                return str(project.path(value["project_path"]))
            return {k: bindings(v) for k, v in value.items()}
        if isinstance(value, list):
            return [bindings(item) for item in value]
        return value

    def inventory(entries):
        return {
            (str(project.path(p)) if loading else project.name(p)): stamp
            for p, stamp in entries.items()
        }

    def visit(value, parent=None) -> Any:
        if isinstance(value, (tuple, list)):
            return type(value)(visit(v) for v in value)
        if not isinstance(value, dict):
            return value
        result = {}
        for key, entry in value.items():
            if key in _OPAQUE:
                result[key] = entry
            elif isinstance(entry, dict) and (
                key in CHECKPOINT_INVENTORIES
                or parent == "input_selection"
                and key in {"media", "folders", "views", "sequences"}
            ):
                result[key] = inventory(entry)
            elif key == "deferred_dependencies":
                result[key] = {i: inventory(files) for i, files in entry.items()}
            elif key in _PATH_VALUES:
                result[key] = bindings(entry)
            else:
                result[key] = visit(entry, key)
        return result

    return visit(value)


def checkpoint_paths(envelope, project_root, *, loading):
    return {
        **envelope,
        **recovery_paths(
            {key: envelope[key] for key in ("phase_boundary", "recovery")},
            project_root,
            loading=loading,
        ),
    }
