"""Validate CommonMark/MathJax hygiene, prose tone, structure, assertions, and fresh-kernel execution of all 30 notebooks."""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]

BAD_MATH_PATTERNS = [
    (re.compile(r"\(\$"), "adjacent opening paren before inline math '($'"),
    (re.compile(r"\$\)"), "adjacent closing paren after inline math '$)'"),
    (re.compile(r"\w-\$|\S\$-[A-Za-z0-9]"), "hyphen touching inline math delimiter (e.g. 'word-$x$' or '$x$-word')"),
    (re.compile(r"/\$|\$/"), "slash touching inline math delimiter '/$' or '$/'"),
    (re.compile(r"\^\*"), "unbraced superscript asterisk '^*' (use '^{\\ast}')"),
    (re.compile(r"\$[–—]|[–—]\$"), "en/em-dash touching math delimiter"),
    (re.compile(r"\\,|\\;|\\!"), "LaTeX thin/negative space '\\,', '\\;', or '\\!'"),
    (re.compile(r"<summary>(?:(?!</summary>).)*?\$(?:(?!</summary>).)*?</summary>", re.DOTALL), "raw '$' math inside <summary>...</summary>"),
    (re.compile(r"[0-9)]\s*\\text\{[A-Za-z\\]"), "missing leading space inside '\\text{ ...}'"),
]

PROMO_WORDS = re.compile(
    r"\b(flagship|world-class|cutting-edge|groundbreaking|revolutionary|state-of-the-art|game-changing|astonishing|Nobel-caliber|miracles?|dead on)\b",
    flags=re.IGNORECASE,
)

REQUIRED_COURSE_SECTIONS = (
    "Learning Objectives",
    "Physical Principles",
    "Inside the Algorithm",
    "Exercises",
)

MARKDOWN_DOCS = (
    "README.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "DATA_LICENSE.md",
    "notebooks/README.md",
    "solutions/README.md",
    "docs/intro.md",
    "docs/cheatsheet.md",
    "docs/atlas.md",
    "docs/syllabus.md",
    "docs/notation.md",
    "docs/VALIDATION.md",
    "docs/references.md",
)


def strip_code_fences_and_spans(md: str) -> str:
    text = re.sub(r"```.*?```", "", md, flags=re.DOTALL)
    text = re.sub(r"`[^`]*`", "", text)
    return text


def check_markdown_hygiene(md: str, label: str) -> None:
    cleaned = strip_code_fences_and_spans(md)
    for regex, description in BAD_MATH_PATTERNS:
        match = regex.search(cleaned)
        if match:
            raise AssertionError(f"MathJax hygiene violation in {label}: {description} near {match.group(0)!r}")
    for bold_match in re.finditer(r"\*\*([^*\n]+?)\*\*", cleaned):
        if re.search(r"\$[^$\n]+\$", bold_match.group(1)):
            raise AssertionError(
                f"MathJax hygiene violation in {label}: inline math nested inside **bold** delimiters near {bold_match.group(0)!r}"
            )
    for line in cleaned.splitlines():
        if line.lstrip().startswith("|"):
            for match in re.finditer(r"\$[^$]+\$", line):
                if "|" in match.group(0):
                    raise AssertionError(f"GFM table pipe inside inline math in {label}: {match.group(0)!r}")
    for match in re.finditer(r"\$\$.*?\$\$|\$[^$\n]+\$", cleaned, flags=re.DOTALL):
        span = match.group(0)
        for bad_ch in ("–", "—", "°", "−", "×", "²", "³", "⁴", "⁵"):
            if bad_ch in span:
                raise AssertionError(f"Raw Unicode character {bad_ch!r} inside LaTeX math in {label}: {span[:60]!r}")
    no_display = re.sub(r"\$\$.*?\$\$", "", cleaned, flags=re.DOTALL)
    for match in re.finditer(r"\$([^$\n]+)\$", no_display):
        inner = match.group(1)
        if inner.startswith(" ") or inner.endswith(" "):
            raise AssertionError(f"Leading or trailing space inside inline math delimiter in {label}: ${inner}$")
        if re.search(r"[)\]}']_", inner) and inner.count("_") >= 2:
            raise AssertionError(
                f"CommonMark underscore emphasis collision risk inside inline math in {label}: ${inner}$"
            )
        if re.search(r"\[[^\]\n]+\]\([^)\n]+\)", inner):
            raise AssertionError(f"CommonMark link syntax '[...](...)' inside inline math in {label}: ${inner}$")
    prose_no_math = re.sub(r"\$[^$]*\$", "", no_display)
    prose_no_links = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", prose_no_math)
    if "!" in prose_no_links:
        raise AssertionError(f"Exclamation mark in prose of {label}")
    promo = PROMO_WORDS.search(prose_no_links)
    if promo:
        raise AssertionError(f"Promotional adjective {promo.group(0)!r} in prose of {label}")
    for ch in md:
        if "\u4e00" <= ch <= "\u9fff" or ch == "\ufffd" or "\u0080" <= ch <= "\u009f":
            raise AssertionError(f"Possible UTF-8 mojibake character {ch!r} (U+{ord(ch):04X}) in {label}")


def check_markdown_files() -> int:
    for rel in MARKDOWN_DOCS:
        path = ROOT / rel
        text = path.read_text(encoding="utf-8")
        check_markdown_hygiene(text, rel)
        cleaned = strip_code_fences_and_spans(text)
        for m in re.finditer(r"\]\(([^)#]+)(?:#[^)]*)?\)", cleaned):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            if (set(target) == {"."} and len(target) >= 3) or not (path.parent / target).resolve().exists():
                raise AssertionError(f"Broken relative Markdown link {target!r} in {rel}")
        for m in re.finditer(r'<img\s+[^>]*src="([^"]+)"', cleaned):
            target = m.group(1).strip()
            if not target.startswith(("http://", "https://")) and not (path.parent / target).resolve().exists():
                raise AssertionError(f"Broken HTML <img src={target!r}> in {rel}")
    return len(MARKDOWN_DOCS)


def discover_notebooks(pattern: str) -> list[Path]:
    paths = sorted((ROOT / "notebooks").rglob(pattern)) + sorted((ROOT / "solutions").rglob(pattern))
    return [p for p in paths if ".ipynb_checkpoints" not in p.parts]


def check_one(path: Path, execute: bool) -> str:
    start = time.perf_counter()
    rel = path.relative_to(ROOT).as_posix()
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    assert_count = 0
    md_words = 0
    md_all = []
    for idx, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            tree = ast.parse(cell.source, filename=f"{rel}#cell-{idx}")
            assert_count += sum(isinstance(node, ast.Assert) for node in ast.walk(tree))
            for line in cell.source.splitlines():
                stripped = line.lstrip()
                if stripped.startswith("#") and not stripped.startswith("#!") and "!" in stripped:
                    raise AssertionError(f"Exclamation mark in code comment of {rel}#cell-{idx}: {stripped}")
        elif cell.cell_type == "markdown":
            check_markdown_hygiene(cell.source, f"{rel}#cell-{idx}")
            md_words += len(cell.source.split())
            md_all.append(cell.source)

    is_course = rel.startswith("notebooks/")
    if is_course:
        joined_md = "\n".join(md_all).lower()
        for req in REQUIRED_COURSE_SECTIONS:
            if req.lower() not in joined_md:
                raise AssertionError(f"Missing required section {req!r} in {rel}")
        if not (1000 <= md_words <= 2200):
            raise AssertionError(f"Expected 1000..2200 sophomore prose words in {rel}, found {md_words}")
    else:
        if not (650 <= md_words <= 1500):
            raise AssertionError(f"Expected 650..1500 worked-solution tutorial prose words in {rel}, found {md_words}")

    min_asserts = 3
    if assert_count < min_asserts:
        raise AssertionError(f"Expected >= {min_asserts} assert statements in {rel}, found {assert_count}")

    if execute:
        subprocess.run(
            [sys.executable, str(ROOT / "tools" / "execute_inprocess.py"), str(path)],
            check=True,
            timeout=300,
        )
        notebook = nbformat.read(path, as_version=4)

    code_cells = [c for c in notebook.cells if c.cell_type == "code"]
    figures = 0
    for idx, cell in enumerate(code_cells):
        if cell.get("execution_count") is None:
            raise AssertionError(f"Unexecuted code cell in {rel} (code cell {idx})")
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                raise AssertionError(f"Error output in {rel} (code cell {idx})")
            if "image/png" in out.get("data", {}):
                figures += 1
    if figures < 1:
        raise AssertionError(f"Expected >= 1 embedded PNG figure in {rel}, found {figures}")
    elapsed = time.perf_counter() - start
    return f"PASS {rel}: {md_words} words, {assert_count} asserts, {figures} figs ({elapsed:.2f}s)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--pattern", default="[0-9][0-9]_*.ipynb")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()

    os.environ["MPLBACKEND"] = "Agg"
    notebooks = discover_notebooks(args.pattern)
    if not notebooks:
        raise SystemExit(f"No notebooks matched pattern {args.pattern!r}")

    if args.jobs > 1 and args.execute:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(check_one, p, True) for p in notebooks]
            for fut in futures:
                print(fut.result(), flush=True)
    else:
        for path in notebooks:
            print(check_one(path, args.execute), flush=True)

    md_count = check_markdown_files()
    print(f"Passed {len(notebooks)} notebooks and {md_count} Markdown documentation files.")


if __name__ == "__main__":
    main()
