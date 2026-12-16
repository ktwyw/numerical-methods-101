"""Run all 150 checks in `docs/validate.py` inside `pytest` across Linux, Windows, and macOS."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_all_150_stratified_validation_checks_pass():
    spec = importlib.util.spec_from_file_location("nm101_validate", ROOT / "docs" / "validate.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    results = mod.run_all_checks()
    assert len(results) == 150
    failed = [(r["domain"], r["description"], r["computed"], r["expected"]) for r in results if not r["ok"]]
    assert not failed, f"Failed validation checks: {failed}"

    validation_md = ROOT / "docs" / "VALIDATION.md"
    assert validation_md.is_file(), "docs/VALIDATION.md is missing"
    existing = validation_md.read_text(encoding="utf-8")
    assert "(`150 / 150` checks passing)" in existing and "**FAIL**" not in existing
    for r in results:
        desc_escaped = str(r["description"]).replace("|", "\\|")
        assert f"| {desc_escaped} |" in existing, f"Check {r['description']!r} missing from docs/VALIDATION.md"
