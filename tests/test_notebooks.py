"""Verify that all 30 stored notebooks are executed, error-free, properly captioned, and synced with `myst.yml` and `docs/references.md`."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
LESSON_NOTEBOOKS = sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb"))
SOLUTION_NOTEBOOKS = sorted((ROOT / "solutions").glob("[0-9][0-9]_*.ipynb"))


def test_notebook_counts_and_myst_toc():
    assert len(LESSON_NOTEBOOKS) == 15
    assert len(SOLUTION_NOTEBOOKS) == 15
    myst_text = (ROOT / "myst.yml").read_text(encoding="utf-8")
    for nb in LESSON_NOTEBOOKS + SOLUTION_NOTEBOOKS:
        rel = nb.relative_to(ROOT).as_posix()
        assert rel in myst_text, f"{rel} missing from myst.yml TOC"


@pytest.mark.parametrize("nb_path", LESSON_NOTEBOOKS + SOLUTION_NOTEBOOKS, ids=lambda p: p.name)
def test_stored_notebook_outputs_captions_and_ast(nb_path: Path):
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    is_lesson = nb_path.parent.name == "notebooks"
    num = int(nb_path.name[:2])

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    md_text = "\n\n".join(c.source for c in nb.cells if c.cell_type == "markdown")

    assert len(code_cells) >= 3
    png_count = 0
    assert_count = 0
    for idx, cell in enumerate(code_cells):
        tree = ast.parse(cell.source, filename=f"{nb_path.name}#cell-{idx}")
        assert_count += sum(isinstance(node, ast.Assert) for node in ast.walk(tree))
        assert cell.get("execution_count") is not None, f"Unexecuted cell {idx} in {nb_path.name}"
        for out in cell.get("outputs", []):
            assert out.get("output_type") != "error", f"Saved error in {nb_path.name} cell {idx}"
            if out.get("output_type") == "stream":
                assert out.get("name") != "stderr", f"Saved stderr warning in {nb_path.name} cell {idx}: {out.get('text')}"
            if "image/png" in out.get("data", {}):
                png_count += 1

    assert assert_count >= 3
    assert png_count >= 1

    md_words = sum(len(c.source.split()) for c in nb.cells if c.cell_type == "markdown")
    if is_lesson:
        assert 1000 <= md_words <= 2200, f"Lesson {nb_path.name} has {md_words} prose words (expected 1000..2200)"
        expected_caption = f"**Figure {num}.1.**"
        assert expected_caption in md_text, f"Missing {expected_caption} in {nb_path.name}"
        exercises = re.findall(rf"\*\*Exercise {num}\.[123] \[(?:Verify|Diagnose|Extend)\]:\*\*", md_text)
        assert len(exercises) == 3, f"Expected 3 graded exercises in {nb_path.name}, found {exercises}"
    else:
        assert 650 <= md_words <= 1500, f"Solution tutorial {nb_path.name} has {md_words} prose words (expected 650..1500)"
        expected_caption = f"**Figure S{num}.1.**"
        assert expected_caption in md_text, f"Missing {expected_caption} in {nb_path.name}"


def test_every_lesson_reference_is_in_docs_references():
    bib_text = (ROOT / "docs" / "references.md").read_text(encoding="utf-8")
    for nb_path in LESSON_NOTEBOOKS:
        nb = nbformat.read(nb_path, as_version=4)
        md_text = "\n\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
        assert "### References" in md_text, f"Missing '### References' section in {nb_path.name}"
        ref_block = md_text.split("### References", 1)[1]
        for line in ref_block.splitlines():
            line = line.strip()
            if line.startswith("- "):
                m = re.match(r"-\s+([A-Za-zÀ-ÿ-]+),.*?\((\d{4})\)", line)
                assert m is not None, f"Unparseable citation in {nb_path.name}: {line}"
                surname, year = m.group(1), m.group(2)
                assert surname in bib_text and year in bib_text, f"Citation {surname} ({year}) missing from docs/references.md"
