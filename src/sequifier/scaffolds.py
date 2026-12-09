"""Read packaged configuration templates."""

from importlib.resources import files


def template_text(name, directory=None):
    if directory is None:
        directory = files("sequifier").joinpath("templates")
    template = directory.joinpath(f"{name}.yaml")
    return template.read_text(encoding="utf-8")
