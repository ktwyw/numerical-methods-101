# Changelog

All notable changes to `numerical-methods-101` are documented in this file.

## [1.1.1] - 2026-12-17

### Fixed
- **Prose-vs-Output Numerical Parity Across Lessons and Worked Solutions (`lessons/`, `solution_lessons/`, `notebooks/`, `solutions/`)**:
  - Synchronized by-hand walkthrough arithmetic in Lessons 01, 07, and 13 (`f(1.125) = -0.5269`, steam-table linear lookup `2718.87` vs. `2720.45 kJ/kg`, and exact insulated fin tip temperature `64.22 degC`) and fixed a Section 4 prose/code description in Lesson 04 and a display-text typo in Lesson 12.
  - Synchronized every prose commentary and figure reading-guide number across Worked Solutions `00`, `01`, `02`, `04`, `05`, `06`, `07`, `09`, `10`, `11`, `12`, `13`, and `14` with the exact executed cell outputs, added explicit finite-grid $k = 19$ sawtooth-mode amplitude tracking in `14_solutions.ipynb`, and converted NumPy scalar ratio printing in `11_solutions.ipynb` to native Python `float`.
- **Figure Layout & Typography Polish (`lessons/08`, `solution_lessons/02, 03, 05, 07, 08, 11, 13, 14`, `tools/make_images.py`)**:
  - Eliminated Matplotlib scientific-notation math-mode spacing (`5e - 06`, `1e - 04`) in V-curve legends, moved overlapping legends into open figure regions, set explicit integer/decimal tick labels on narrow log axes, and adjusted slope-triangle anchors in `07_solutions`, `08`, and `checks_overview.png`.
- **Editorial Tone**:
  - Replaced promotional/conversational phrasing and removed academic-year labels across lessons, solutions, figures, and documentation so the text focuses directly on numerical methods and physical models.

## [1.1.0] - 2026-12-16

### Added
- **Full Step-by-Step Worked-Solution Tutorials (`solution_lessons/00_solutions.py`–`14_solutions.py`, `solutions/*.ipynb`)**:
  - Expanded all 15 worked-solution notebooks from brief code-focused keys into 720–880-word self-study tutorials featuring physical motivation, step-by-step by-hand derivations, plain-loop and `SciPy` cross-checks, practical engineering interpretations, and *"How to Read Figure SX.1"* reading guides.
- **One-Page Quick-Reference Cheat Sheet (`docs/cheatsheet.md`)**:
  - Added a printable problem-to-method decision map, a 15-lesson formula/scaling/failure-mode/`SciPy` reference table, and four pocket rules of thumb (conditioning digit loss, optimal finite-difference step sizes, empirical convergence-order testing, and explicit stability barriers), integrated into the MyST online textbook.
- **Curriculum Helpers & 48 Runnable Module Doctests (`src/nm101/`)**:
  - Added `nm101.linear.sor` (Successive Over-Relaxation), `nm101.calculus.observed_order` (empirical grid-refinement exponent $p$ ), and `nm101.odes.heun_solve` (second-order predictor-corrector `RK2` bridging Euler and `RK4`), plus `"residuals"` arrays in `fitting.linear_regression` and `fitting.polynomial_fit`.
  - Added runnable `>>>` doctests to every public function across all 7 numerical modules (`48` doctests verified automatically by `pytest --doctest-modules`).
- **Dedicated Falsifiability Suite & 200-Check Stratified Validation (`tests/test_falsifiability.py`, `docs/validate.py`)**:
  - Added `tests/test_falsifiability.py` testing pure-NumPy import isolation, $10^{\pm 6}$ unit-scale covariance, $37^\circ$, $45^\circ$, and $128^\circ$ frame-rotation invariance, odd/even parity and coordinate-shift symmetries, 3-level grid-refinement orders, conservation laws, and discrete maximum principles.
  - Expanded `docs/validate.py` and `docs/VALIDATION.md` from `150 / 150` to `200 / 200` passing checks (`40` per part across Parts I–V).

### Changed
- **Lesson Study Banners, Verified Citations & Visual Polish (`lessons/00_*.py`–`14_*.py`, `src/nm101/plotting.py`)**:
  - Added structured study metadata banners (course part, prerequisites, study time, and direct worked-solutions link) and specific textbook section numbers + primary algorithm papers (`Brent 1973`, `Courant-Friedrichs-Lewy 1928`, `Runge 1895`, `Kutta 1901`, `Young 1954`, `Thomas 1949`) across all 15 lessons and `docs/references.md`.
  - Upgraded `plotting.slope_triangle` to use point-offset text anchoring across narrow and 18-decade log-log axes, cleaned Matplotlib legend placements and log tick labels, and aligned every caption and `README.md` benchmark row with executed outputs.
  - Enforced prose word-count bounds (`1000..2200` words for lessons, `650..1500` words for worked-solution tutorials) in `tools/check_notebooks.py` and `tests/test_notebooks.py`.

## [1.0.0] - 2026-12-16

### Added
- **15 Single-Method Lessons & 15 Worked-Solution Notebooks (`lessons/`, `solution_lessons/`, `notebooks/`, `solutions/`)**:
  - Authored 15 concise, single-method lessons across five parts (Floating-Point Rounding, Bisection, Newton & Secant, $3 \times 3$ Gaussian Elimination, Pivoting & Conditioning, Jacobi & Gauss–Seidel, Linear & Quadratic Least Squares, Piecewise Linear & Cubic Spline Interpolation, Finite-Difference Derivatives, Trapezoid & Simpson Integration, Golden-Section 1D Optimization, Euler's Method, Classical `RK4`, 1D Finite-Difference BVPs, and 1D Explicit Heat Conduction with a bridge to `engnumeric`).
  - Every lesson walks through a 3-step by-hand calculation, a 10–18 line plain `for`/`while` loop implementation, a side-by-side comparison with the corresponding `scipy` routine, a numbered two-panel geometric figure, collapsible `<details>` self-check cards, and 3 graded exercises (`[Verify]`, `[Diagnose]`, `[Extend]`) with complete worked solutions (`45` solved exercises total).
- **Beginner-Readable Pure-NumPy Package (`src/nm101/`)**:
  - Implemented `errors`, `roots`, `linear`, `fitting`, `calculus`, `odes`, `datasets` (including `atlas()` for the 15 core methods and 4 `[SYNTHETIC TEACHING DATASET]` CSV tables), and lazy-loaded `plotting` (`josey2024` palette).
- **150-Check Stratified Validation, 15-Method Atlas, 15-Week Syllabus & Live MyST Book (`docs/`, `myst.yml`, `tests/`)**:
  - Added `docs/validate.py` and `docs/VALIDATION.md` verifying all 15 loop implementations against closed-form formulas, hand arithmetic, asymptotic error ratios, and `scipy` routines across 150 checks.
  - Added `docs/intro.md`, `docs/atlas.md`, `docs/syllabus.md`, `docs/notation.md`, `docs/references.md`, animated `hero.gif`, 15-chapter gallery (`gallery_00.png`–`gallery_14.png`), `methods_atlas.png`, and `checks_overview.png`.
