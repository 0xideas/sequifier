"""Public CLI guide selection must agree in the checkout and the wheel."""

from pathlib import Path

import pytest

from sequifier import docs
from sequifier.sequifier import run_command, setup_parser

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("bundled", [False, True])
def test_docs_topics(tmp_path, monkeypatch, capsys, bundled):
    manual = docs.source_documentation(ROOT)
    if bundled:
        (tmp_path / "consolidated-docs.md").write_text(manual, encoding="utf-8")
    monkeypatch.setattr(docs, "files", lambda package: tmp_path)
    parser = setup_parser()
    run_command(parser, parser.parse_args(["docs"]))
    output = capsys.readouterr().out
    assert manual.rstrip() in output

    for topic, path in docs.GUIDES.items():
        run_command(parser, parser.parse_args(["docs", topic]))
        guide = capsys.readouterr().out.strip()
        source = (ROOT / path).read_text(encoding="utf-8").strip()
        assert guide.splitlines()[0] == source.splitlines()[0]
        assert len(guide.splitlines()) == len(source.splitlines())
        assert guide in output
        assert "<!-- sequifier docs " not in guide


def test_published_guide_inventory():
    index = (ROOT / "docs/source/index.rst").read_text(encoding="utf-8")
    for path in docs.GUIDES.values():
        if path == "README.md":
            continue
        page = "guides/" + Path(path).stem
        assert f"<{page}>" in index
        wrapper = ROOT / "docs/source" / f"{page}.rst"
        assert f"../../../{path}" in wrapper.read_text(encoding="utf-8")
