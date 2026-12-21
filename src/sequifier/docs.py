"""Read the documentation bundled with the installed sequifier package."""

import re
from importlib.resources import files
from pathlib import Path
from urllib.parse import urljoin

GUIDES = {
    "overview": "README.md",
    "workflows": "documentation/workflows.md",
    "preprocess": "documentation/configs/preprocess.md",
    "train": "documentation/configs/train.md",
    "infer": "documentation/configs/infer.md",
    "visualize-training": "documentation/commands/visualize-training.md",
    "hyperparameter-search": "documentation/configs/hyperparameter-search.md",
    "naming": "documentation/configs/naming.md",
    "ownership": "documentation/configs/ownership.md",
    "artifacts": "documentation/training/artifacts.md",
    "resource-controls": "documentation/training/resource-controls.md",
    "multi-gpu-training": "documentation/training/multi-gpu-training.md",
    "policy": "documentation/policy-learning.md",
    "supervised-policy-learning": "documentation/supervised-policy-learning.md",
    "rollout": "documentation/rollout.md",
    "learning-architecture": "documentation/learning-architecture.md",
    "runtime-architecture": "documentation/training/runtime-architecture.md",
}


def source_documentation(root: Path) -> str:
    """Build a standalone manual with explicit boundaries between guides."""
    sections = []
    for topic, path in GUIDES.items():
        content = (root / path).read_text(encoding="utf-8")
        # A saved manual has no adjacent source tree.
        base = f"https://github.com/0xideas/sequifier/blob/main/{path}"
        content = re.sub(
            r"\]\(([^:#()\s]+\.(?:md|yaml|py))(?=[#)])",
            lambda match: "](" + urljoin(base, match[1]),
            content,
        )
        if path == "README.md":
            content = content.replace(
                'src="./design/',
                'src="https://raw.githubusercontent.com/0xideas/sequifier/main/design/',
            )
        sections.append(f"<!-- sequifier docs {topic} -->\n{content}")
    return "\n\n".join(sections)


def docs(topic: str | None = None) -> None:
    """Print the complete manual or one bundled guide."""
    resource = files("sequifier").joinpath("consolidated-docs.md")
    content = (
        resource.read_text(encoding="utf-8")
        if resource.is_file()
        else source_documentation(Path(__file__).resolve().parents[2])
    )

    if topic is not None:
        marker = f"<!-- sequifier docs {topic} -->\n"
        start = content.index(marker) + len(marker)
        content = content[start:].partition("\n<!-- sequifier docs ")[0]
    else:
        print(
            "Read one guide with `sequifier docs TOPIC`. "
            "Start with `sequifier docs workflows`.\n"
        )
        print("Topics: " + ", ".join(GUIDES) + "\n")

    print(content.rstrip("\n"))
