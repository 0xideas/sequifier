"""Shared preprocessing staging and dataset naming."""

from pathlib import Path

WORKSPACE_DIR = ".sequifier-preprocessing"


def window_data_name(path):
    source = Path(path).absolute()
    return source.parent.name if source.name == "manifest.json" else source.stem
