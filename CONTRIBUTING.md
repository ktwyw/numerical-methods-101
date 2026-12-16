# Contributing to `numerical-methods-101`

Contributions that improve pedagogical clarity for second-year students, fix bugs, or expand test coverage are welcome via [GitHub Issues](https://github.com/ktwyw/numerical-methods-101/issues) and Pull Requests.

## Pedagogical and Code Principles

1. **Beginner-First Loop Clarity (`src/nm101/` and `lessons/`)**:
   - Every core algorithm in `src/nm101/` and Section 3 (*Inside the Algorithm*) of each lesson is written with explicit `for` or `while` loops and descriptive variable names so a second-year student can trace every step by hand before comparing with `scipy`.
   - Keep `pyproject.toml` runtime dependencies strictly minimal (`dependencies = ["numpy>=1.24"]`); lazy-load `nm101.plotting`.
2. **Modular Plain-Text Notebook Sources (`lessons/` and `solution_lessons/`)**:
   - Edit percent-format Python sources in `lessons/00_*.py .. 14_*.py` and `solution_lessons/00_solutions.py .. 14_solutions.py`, then rebuild and execute `.ipynb` files deterministically via `python tools/build_notebooks.py --execute`. Never hand-edit `.ipynb` JSON directly.
3. **Verification Gates**:
   - Every change must pass `ruff check .`, `pytest -q`, `python docs/validate.py --strict`, `python tools/build_notebooks.py --check`, and `python tools/check_notebooks.py`.

## Local Build & Verification Commands

```bash
pip install -e ".[dev,book]"
ruff check .
pytest -q
python docs/validate.py --strict
python tools/build_notebooks.py --check
python tools/check_notebooks.py --execute
python tools/make_readme_gallery.py
python tools/make_readme_map.py
python tools/prepare_myst_book.py
jupyter-book build --html
python tools/build_notebooks.py
```
