"""Select the project and config owners for the purge command."""

from pathlib import Path

from sequifier.config.canonical_hyperparameter_search_config import (
    resolve_base_config_path,
)
from sequifier.config.composition import load_composed_yaml_config
from sequifier.planning.ownership import purge_outputs


def _config_root(path):
    config = load_composed_yaml_config(path)
    root = config.get("run", {}).get("project_root")
    if root is None and "base_config_path" in config:
        base = resolve_base_config_path(path, config["base_config_path"])
        root = load_composed_yaml_config(base).get("run", {}).get("project_root")
    return root or "."


def purge(
    config_path: str | None, *, project_root: str | None = None, replacement=False
) -> int:
    if config_path is None:
        return purge_outputs(Path.cwd())
    if not Path(config_path).is_file():
        raise ValueError(f"Config file does not exist: {config_path}")
    root = Path(project_root or _config_root(config_path))
    if not root.is_dir():
        raise ValueError(f"Project directory does not exist: {root}")
    return purge_outputs(root, config_path, replacement=replacement)
