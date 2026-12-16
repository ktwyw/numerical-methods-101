# Changelog

All notable changes to `numerical-methods-101` are documented in this file.

## [1.0.0] - 2026-12-16

### Added
- **15 Sophomore Lessons & 15 Worked-Solution Notebooks (`lessons/`, `solution_lessons/`, `notebooks/`, `solutions/`)**:
  - Authored 15 concise, single-method lessons across five parts (Floating-Point Rounding, Bisection, Newton & Secant, $3 \times 3$ Gaussian Elimination, Pivoting & Conditioning, Jacobi & Gauss–Seidel, Linear & Quadratic Least Squares, Piecewise Linear & Cubic Spline Interpolation, Finite-Difference Derivatives, Trapezoid & Simpson Integration, Golden-Section 1D Optimization, Euler's Method, Classical `RK4`, 1D Finite-Difference BVPs, and 1D Explicit Heat Conduction with a bridge to `engnumeric`).
  - Every lesson walks through a 3-step by-hand calculation, a 10–18 line plain `for`/`while` loop implementation, a side-by-side comparison with the corresponding `scipy` routine, a numbered two-panel geometric figure, collapsible `<details>` self-check cards, and 3 graded exercises (`[Verify]`, `[Diagnose]`, `[Extend]`) with complete worked solutions (`45` solved exercises total).
- **Beginner-Readable Pure-NumPy Package (`src/nm101/`)**:
  - Implemented `errors`, `roots`, `linear`, `fitting`, `calculus`, `odes`, `datasets` (including `atlas()` for the 15 core methods and 4 `[SYNTHETIC TEACHING DATASET]` CSV tables), and lazy-loaded `plotting` (`josey2024` palette).
- **150-Check Stratified Validation, 15-Method Atlas, 15-Week Syllabus & Live MyST Book (`docs/`, `myst.yml`, `tests/`)**:
  - Added `docs/validate.py` and `docs/VALIDATION.md` verifying all 15 loop implementations against closed-form formulas, hand arithmetic, asymptotic error ratios, and `scipy` routines across 150 checks.
  - Added `docs/intro.md`, `docs/atlas.md`, `docs/syllabus.md`, `docs/notation.md`, `docs/references.md`, animated `hero.gif`, 15-chapter gallery (`gallery_00.png`–`gallery_14.png`), `methods_atlas.png`, and `checks_overview.png`.
