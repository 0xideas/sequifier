"""Project-bound fields in the public stage configuration schemas."""

from typing import Any

# Only values in path-bearing schema fields are interpreted as filesystem entries.
PATH_FIELDS = {
    "path",
    "paths",
    "initialize_from",
    "preprocessing_data_path",
    "indexed_output_path",
    "static_data_path",
    "metadata_config_path",
    "metadata_path",
    "model_path",
    "model_paths",
    "model_metadata_paths",
    "data_path",
    "preprocessing_config_path",
    "preferences",
    "report_path",
    "manifest_path",
    "output_path",
    "config_path",
    "split_paths",
    "static_features_path",
    "image_paths",
    "preconditioning_image_paths",
    "time_index_path",
    "video_index_paths",
    "training_config_path",
    "backbone_repository_path",
    "view_path",
    "source_observations_path",
    "checkpoint_path",
    "actor_path",
    "weights_path",
    "sequence_manifest",
    "committed_sequence_manifest",
    "source_path",
}
OPAQUE_FIELDS = {
    "config",
    "configuration",
    "environment_kwargs",
    "selected_columns_statistics",
    "cardinality_config",
    "adapter_kwargs",
    "kwargs",
    "column_data_types",
    "target_column_types",
    "id_maps",
    "params",
    "parameters",
    "options_by_component",
}


def _paths(value, convert):
    if isinstance(value, dict):
        return {key: _paths(entry, convert) for key, entry in value.items()}
    if isinstance(value, list):
        return [_paths(entry, convert) for entry in value]
    return convert(value) if isinstance(value, str) and value else value


def portable_settings(value, project) -> Any:
    if isinstance(value, list):
        return [portable_settings(entry, project) for entry in value]
    if not isinstance(value, dict):
        return value
    return {
        key: "."
        if key == "project_root"
        else _paths(entry, project.name)
        if key in PATH_FIELDS
        else entry
        if key in OPAQUE_FIELDS
        else portable_settings(entry, project)
        for key, entry in value.items()
    }


def declaration_order(settings, names):
    """Encode the maps whose declaration order the stage actually consumes."""
    if isinstance(settings, list):
        return [declaration_order(entry, names) for entry in settings]
    if not isinstance(settings, dict):
        return settings
    return {
        key: [[name, declaration_order(item, names)] for name, item in value.items()]
        if key in names and isinstance(value, dict)
        else declaration_order(value, names)
        for key, value in settings.items()
    }
