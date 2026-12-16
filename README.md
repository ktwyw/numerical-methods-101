<div align="center">

# Numerical Methods 101 in Python

## A gentle second-year engineering introduction — one method per short notebook, plain loops first, geometric intuition, and SciPy side by side

**An open sophomore textbook of 30 executed notebooks — 15 single-method lessons and 15 worked-solution tutorials — bridging first-year Python programming to upper-division scientific computing.**

[![book](https://github.com/ktwyw/numerical-methods-101/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/numerical-methods-101/)
[![tests](https://github.com/ktwyw/numerical-methods-101/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/numerical-methods-101/actions/workflows/tests.yml)
[![validation](https://img.shields.io/badge/validation-200%2F200%20checks-brightgreen)](docs/VALIDATION.md)
[![notebooks](https://img.shields.io/badge/notebooks-15%20lessons%20%2B%2015%20solutions-007ec6)](#whats-inside)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![code license](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![content license](https://img.shields.io/badge/text%20%26%20figures-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--8488--9833-a6ce39)](https://orcid.org/0000-0002-8488-9833)

<a href="https://ktwyw.github.io/numerical-methods-101/">
  <img src="docs/images/hero.gif" width="700" alt="Left: Bisection shrinking the sign-change bracket around the liquid depth of a spherical tank. Right: Newton-Raphson sliding down tangent lines to the exact depth in 5 steps">
</a>

<sub>Finding the liquid depth $h$ in a $1.50\ \text{m}$ radius spherical tank holding $5.00\ \text{m}^3$ of solvent: $V(h) = \frac{\pi h^2}{3}(3R - h) = 5.00$. Left: <strong>Bisection</strong> (<a href="notebooks/01_bisection_method.ipynb">Lesson 01</a>) halves the shaded sign-change bracket at every step. Right: <strong>Newton–Raphson</strong> (<a href="notebooks/02_newton_and_secant_methods.ipynb">Lesson 02</a>) slides down local tangent lines to reach $h^{\ast} = 1.20349\ \text{m}$ to 12 digits in 5 steps (<code>tools/make_images.py</code>).</sub>

**Read the interactive book:** [**https://ktwyw.github.io/numerical-methods-101/**](https://ktwyw.github.io/numerical-methods-101/)

</div>

Most numerical-methods books rush from basic loops into twenty matrix factorizations, abstract convergence theorems, and research-level solvers inside a single chapter. If you are a **second-year undergraduate engineering student** who knows Calculus I–II and how to write a Python `for` loop, this book was built specifically as your missing bridge:

- **Year 1 (Intro Python):** [`python-for-engineers`](https://github.com/ktwyw/python-for-engineers) and [`from-formulas-to-programs`](https://github.com/ktwyw/from-formulas-to-programs)
- **Year 2 (This Book — `numerical-methods-101`):** **15 short, single-method lessons** across five parts (`~45` minutes each), with **45 graded exercises** and **15 full worked-solution tutorials** in [`solutions/`](solutions/), a beginner-readable pure-NumPy loop library (**`nm101`**), a [one-page formula & SciPy cheat sheet](docs/cheatsheet.md), a [15-method loop-to-SciPy atlas](docs/atlas.md), and a [15-week semester syllabus](docs/syllabus.md).
- **Year 3–4 & Graduate (Next Step):** [`engnumeric`](https://github.com/ktwyw/engnumeric) (LU/Cholesky/QR/SVD, Krylov & Multigrid, FFT, Automatic Differentiation, BFGS/SQP, Stiff Radau IIA, Spectral BVPs & 2D Finite Elements).

> **Start in 60 seconds:** open [Lesson 01 — The Bisection Method](notebooks/01_bisection_method.ipynb) right here on GitHub (all 30 notebooks are stored executed with outputs and figures): trace 3 bracket halvings by hand on a spherical storage tank, read a 14-line `while` loop, and match `scipy.optimize.bisect` to 10 decimal places.

> **Status:** version `1.1.0`. All 15 sophomore lessons and 15 worked-solution tutorials are complete, executed, and verified against 200 automated checks and 48 runnable module doctests.

## Why this book?

- **One method per short notebook.** Lesson 01 teaches *only* Bisection. Lesson 03 teaches *only* $3 \times 3$ Gaussian elimination. Lesson 09 teaches *only* Trapezoid and Simpson integration. Lesson 11 teaches *only* Euler's method.
- **By hand first, plain `for` loops second, `SciPy` third.** Every lesson walks through 2–3 steps with pocket-calculator arithmetic, builds a 10–18 line plain `for` or `while` loop with zero obscure array tricks, and then shows the 1-line `scipy` routine real engineers call in practice.
- **Everyday single-equation ChE and ME problems.** Liquid height in a spherical tank, real $\mathrm{CO}_2$ gas volume in a $6\ \text{MPa}$ cylinder, salt balances across three mixing tanks, two-cable bracket tensions, Type-K thermocouple calibration, saturated-steam enthalpy lookup, furnace-wall heat flux, pump startup discharge, economic steam-pipe insulation thickness, stirred-vessel cooling, $A \to B \to C$ batch harvest timing, cooling-fin temperatures, and a quenched steel rod.
- **Every lesson breaks a shortcut on purpose.** Each lesson's second exercise (`[Diagnose]`) triggers a concrete failure mode — subtracting nearly equal numbers, a touching root without a sign change, a zero or $10^{-18}$ pivot, a loose-wire outlier tilting a regression line, a degree-10 polynomial wiggling at table edges, finite-difference round-off below $h = 10^{-6}$, or an explicit heat step crossing $r = 0.5$.
- **Clear data provenance.** The four CSV tables in `src/nm101/data/` are deterministic synthetic teaching logs generated by [`tools/make_course_data.py`](tools/make_course_data.py) and tagged `[SYNTHETIC TEACHING DATASET]` in every header.

## What the checks show

<div align="center">
<a href="docs/VALIDATION.md">
  <img src="docs/images/checks_overview.png" width="720" alt="200 out of 200 passing automated verification checks across Parts I-V alongside Order-1, Order-2, and Order-4 convergence slopes">
</a>
</div>

Representative comparisons between `nm101`'s plain-loop functions, hand calculations, and `scipy` / analytical solutions:

| Check | Plain-Loop `nm101` | Hand / `SciPy` Reference | Agreement |
|---|---|---|---|
| Machine epsilon `while 1 + eps/2 > 1` ([Lesson 00](notebooks/00_floating_point_and_rounding_error.ipynb)) | `2.220446049250313e-16` (52 halvings) | `np.finfo(float).eps` ( $2^{-52}$ ) | exact (`0.0` diff) |
| Thin-pipe wall quadratic at $p/\sigma = 10^{-16}$ ([Lesson 00](notebooks/00_floating_point_and_rounding_error.ipynb)) | safe `2.500000e-17` m (naive `0.0` m) | exact `2.500000e-17` m | 16 digits vs. 100% wipeout |
| Spherical tank depth for $V = 5.00\ \text{m}^3$, $R = 1.50\ \text{m}$ ([Lesson 01](notebooks/01_bisection_method.ipynb)) | `1.2034934185` m (35 halvings) | `scipy.optimize.bisect` | $< 2 \times 10^{-10}\ \text{m}$ |
| Real $\mathrm{CO}_2$ molar volume at $6\ \text{MPa}, 320\ \text{K}$ ([Lesson 02](notebooks/02_newton_and_secant_methods.ipynb)) | `321.7545` $\text{cm}^3/\text{mol}$ (5 Newton steps) | `scipy.optimize.root_scalar` | $10^{-15}$ relative |
| Three-tank steady salt balance ([Lesson 03](notebooks/03_gaussian_elimination.ipynb)) | `[6.59375, 6.37500, 8.68750]` $\text{kg/m}^3$ | hand fractions & `scipy.linalg.solve` | $10^{-15}$ |
| Forsythe–Moler $10^{-18}$ top-left pivot ([Lesson 04](notebooks/04_pivoting_and_conditioning.ipynb)) | pivoted `[1.0, 1.0]` (unswapped `[0.0, 1.0]`) | exact $[1/(1-10^{-18}),\ 1]$ | 16 digits vs. total loss |
| 5-node copper bar relaxation sweeps to $10^{-10}$ ([Lesson 05](notebooks/05_jacobi_and_gauss_seidel.ipynb)) | Gauss–Seidel `76` vs. Jacobi `152` (SOR `21`) | `scipy.linalg.solve` | $2\times$ faster ( $3 \times 10^{-8}\ ^\circ\text{C}$ ) |
| Type-K thermocouple Seebeck slope ([Lesson 06](notebooks/06_least_squares_line_and_polynomial.ipynb)) | `0.041219` $\text{mV}/^\circ\text{C}$ ( $R^2 = 0.99986$ ) | `scipy.stats.linregress` | $10^{-15}$ |
| Saturated-steam enthalpy at $152\ ^\circ\text{C}$ ([Lesson 07](notebooks/07_linear_and_cubic_spline_interpolation.ipynb)) | spline `2720.37` $\text{kJ/kg}$ (linear `2718.87`) | `scipy.interpolate.CubicSpline` | $10^{-12}\ \text{kJ/kg}$ |
| Pump startup 60 s discharge volume ([Lesson 09](notebooks/09_trapezoid_and_simpson_integration.ipynb)) | Simpson `881.41` L (Trapezoid `878.74` L) | `scipy.integrate.simpson` & `quad` (`881.42` L) | $0.012\ \text{L}$ ( $0.0014\%$ ) |
| Optimal steam-pipe insulation thickness ([Lesson 10](notebooks/10_golden_section_optimization.ipynb)) | `7.2664` cm (`1,163.42` USD/yr) | `scipy.optimize.minimize_scalar` | $< 10^{-7}\ \text{m}$ |
| Consecutive batch reaction $C_B(t)$ via `RK4` ([Lesson 12](notebooks/12_runge_kutta_rk4.ipynb)) | mole sum `1.00000000000000` | exact analytical & `solve_ivp` | $1.32 \times 10^{-6}\ \text{mol/L}$ |

Every push runs **200 automated checks** (`40` per part across Parts I–V) in [`docs/VALIDATION.md`](docs/VALIDATION.md) plus dedicated invariance, symmetry, conservation, and 3-level convergence-order falsifiability tests across Linux, Windows, and macOS (Python 3.10–3.13).

## Gallery

One figure from each of the 15 lessons (`tools/make_readme_gallery.py`). Click any panel to open its notebook:

| | |
|---|---|
| [<img src="docs/images/gallery_00.png" width="420" alt="Lesson 00: Taylor truncation vs alternating cancellation and safe pipe-wall quadratic">](notebooks/00_floating_point_and_rounding_error.ipynb)<br>**Lesson 00 · Floating-Point & Rounding Error**: Alternating Taylor cancellation and the safe `c / q` quadratic rewrite | [<img src="docs/images/gallery_01.png" width="420" alt="Lesson 01: Bisection nested brackets on spherical tank curve and factor-of-2 error decay">](notebooks/01_bisection_method.ipynb)<br>**Lesson 01 · The Bisection Method**: Nested brackets on a spherical storage tank and $(b_0 - a_0)/2^k$ decay |
| [<img src="docs/images/gallery_02.png" width="420" alt="Lesson 02: Newton tangent lines on CO2 van der Waals curve and quadratic vs linear convergence">](notebooks/02_newton_and_secant_methods.ipynb)<br>**Lesson 02 · Newton–Raphson & Secant**: Tangent lines on $6\ \text{MPa}$ $\mathrm{CO}_2$ and quadratic digit doubling | [<img src="docs/images/gallery_03.png" width="420" alt="Lesson 03: Forward elimination rotating tilted balance lines horizontal and 2/3 n^3 operation scaling">](notebooks/03_gaussian_elimination.ipynb)<br>**Lesson 03 · Naive Gaussian Elimination**: Rotating tilted tank-balance lines horizontal and $\frac{2}{3}n^3$ scaling |
| [<img src="docs/images/gallery_04.png" width="420" alt="Lesson 04: Well-angled vs nearly parallel lines and condition-number noise amplification">](notebooks/04_pivoting_and_conditioning.ipynb)<br>**Lesson 04 · Partial Pivoting & Conditioning**: Crisp vs. grazing line intersections and $\kappa(\mathbf{A})$ magnification | [<img src="docs/images/gallery_05.png" width="420" alt="Lesson 05: Heated copper bar relaxing to steady state and Gauss-Seidel vs Jacobi sweep decay">](notebooks/05_jacobi_and_gauss_seidel.ipynb)<br>**Lesson 05 · Jacobi & Gauss–Seidel**: 5-node copper bar relaxation and Gauss–Seidel's $2\times$ sweep advantage |
| [<img src="docs/images/gallery_06.png" width="420" alt="Lesson 06: Type-K thermocouple calibration line and microvolt residual scatter">](notebooks/06_least_squares_line_and_polynomial.ipynb)<br>**Lesson 06 · Least-Squares Curve Fitting**: Type-K thermocouple line fit and microvolt residual diagnostics | [<img src="docs/images/gallery_07.png" width="420" alt="Lesson 07: Saturated-steam enthalpy lookup and cubic spline vs Runge degree-10 wiggles">](notebooks/07_linear_and_cubic_spline_interpolation.ipynb)<br>**Lesson 07 · Linear & Cubic Spline Lookup**: Steam-table enthalpy interpolation without Runge edge oscillations |
| [<img src="docs/images/gallery_08.png" width="420" alt="Lesson 08: Forward vs centered chord geometry and finite-difference truncation-roundoff V-curve">](notebooks/08_finite_difference_derivatives.ipynb)<br>**Lesson 08 · Finite-Difference Derivatives**: Centered chord symmetry and the $h \approx 10^{-5}$ V-curve sweet spot | [<img src="docs/images/gallery_09.png" width="420" alt="Lesson 09: Centrifugal pump startup trapezoid panels and Simpson O(h^4) convergence">](notebooks/09_trapezoid_and_simpson_integration.ipynb)<br>**Lesson 09 · Trapezoid & Simpson Integration**: Pump startup discharge panels and $16\times$ Simpson error drop |
| [<img src="docs/images/gallery_10.png" width="420" alt="Lesson 10: Economic steam-pipe insulation U-curve and golden-ratio 0.618 bracket shrinkage">](notebooks/10_golden_section_optimization.ipynb)<br>**Lesson 10 · Golden-Section 1D Optimization**: Steam-pipe heat-loss vs. capital trade-off and $(0.618)^k$ brackets | [<img src="docs/images/gallery_11.png" width="420" alt="Lesson 11: Forward Euler tangent steps undershooting cooling curve and O(dt) slope-1 decay">](notebooks/11_euler_method_for_odes.ipynb)<br>**Lesson 11 · Euler's Method for ODEs**: Tangent steps on Newton's law of cooling and $\mathcal{O}(\Delta t)$ convergence |
| [<img src="docs/images/gallery_12.png" width="420" alt="Lesson 12: Consecutive batch reaction A -> B -> C harvest peak and RK4 vs Euler equal-cost accuracy">](notebooks/12_runge_kutta_rk4.ipynb)<br>**Lesson 12 · Classical Fourth-Order `RK4`**: Batch reactor $A \to B \to C$ harvest peak and $\mathcal{O}(\Delta t^4)$ accuracy | [<img src="docs/images/gallery_13.png" width="420" alt="Lesson 13: Air-cooled aluminum pin-fin BVP profile and ghost-node O(dx^2) grid convergence">](notebooks/13_finite_difference_boundary_value_problems.ipynb)<br>**Lesson 13 · 1D Finite-Difference BVPs**: Air-cooled aluminum pin fin and ghost-node $\mathcal{O}(\Delta x^2)$ convergence |
| [<img src="docs/images/gallery_14.png" width="420" alt="Lesson 14: Quenched steel rod smooth FTCS cooling at r = 0.45 vs sawtooth blowup at r = 0.54">](notebooks/14_transient_heat_rod_and_next_steps.ipynb)<br>**Lesson 14 · Transient 1D Heat Rod & Bridge**: Smooth FTCS diffusion at $r = 0.45$ vs. sawtooth blow-up at $r = 0.54$ | [<img src="docs/images/methods_atlas.png" width="420" alt="Visual map of all 15 core sophomore methods linking each plain-loop nm101 function to its SciPy counterpart">](docs/atlas.md)<br>**15 Core Methods Atlas**: Complete loop-to-`SciPy` map ([`docs/atlas.md`](docs/atlas.md)) and 15-week course plan ([`docs/syllabus.md`](docs/syllabus.md)) |

## Installation

```bash
# With SciPy, Matplotlib, and JupyterLab for running all 30 notebooks
pip install "numerical-methods-101[notebooks] @ git+https://github.com/ktwyw/numerical-methods-101.git"

# Editable clone + full test suite
git clone https://github.com/ktwyw/numerical-methods-101.git
cd numerical-methods-101
pip install -e ".[dev,book]"
pytest -q
```

Every notebook also runs standalone in **Google Colab** (auto-installing the package on first run) via [`notebooks/README.md`](notebooks/README.md) and [`solutions/README.md`](solutions/README.md).

## Quick start: Plain loop side by side with `SciPy`

```python
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve as scipy_solve
from scipy.optimize import bisect
from nm101 import linear, odes, roots

# 1. Lesson 01 — Spherical tank depth (R = 1.50 m, V = 5.00 m^3): plain loop vs SciPy
tank = lambda h: (math.pi * h**2 / 3.0) * (4.5 - h) - 5.0
h_loop = roots.bisection(tank, 0.0, 3.0, tol=1e-10)["root"]
h_scipy = bisect(tank, 0.0, 3.0, xtol=1e-10)
# round(h_loop, 8) == round(h_scipy, 8) == 1.20349342

# 2. Lesson 04 — 3x3 system with a zero top-left pivot: row-swapping loop vs SciPy
A = [[0.0, 2.0, 1.0], [4.0, 1.0, -1.0], [2.0, -1.0, 3.0]]
b = [8.0, 5.0, 9.0]
x_loop = linear.gaussian_elimination_pivoting(A, b)
x_scipy = scipy_solve(A, b)
# np.allclose(x_loop, x_scipy) == True -> [1.35294, 2.52941, 2.94118]

# 3. Lesson 12 — Consecutive batch reaction A -> B -> C: 4-stage RK4 loop vs solve_ivp
rates = lambda t, c: np.array([-0.8 * c[0], 0.8 * c[0] - 0.25 * c[1], 0.25 * c[1]])
rk = odes.rk4_solve(rates, 0.0, 8.0, [1.0, 0.0, 0.0], n_steps=50)
sp = solve_ivp(rates, (0.0, 8.0), [1.0, 0.0, 0.0], t_eval=rk["t"], rtol=1e-10)
# max |rk["y"] - sp.y.T| == 1.36e-6 mol/L
```

## What's inside

**Part I. Numbers, Errors and Root-Finding (Weeks 1–3)**

| Lesson | Solutions | Core Method & Engineering Problem | `SciPy` / Reference Checked Against |
|---|:-:|---|---|
| [00. Floating-Point Numbers and Rounding Error](notebooks/00_floating_point_and_rounding_error.ipynb) | [Sol&nbsp;00](solutions/00_solutions.ipynb) | `while` halving loop for $\varepsilon_{\text{mach}}$; alternating Taylor sums; safe Vieta quadratic for thin-pipe wall thickness | `np.finfo(float).eps` ( $2^{-52}$ ); `math.exp`; cancellation-free rationalized root |
| [01. The Bisection Method](notebooks/01_bisection_method.ipynb) | [Sol&nbsp;01](solutions/01_solutions.ipynb) | Sign-change bracket halving for liquid depth in a spherical solvent storage tank | `scipy.optimize.bisect`; exact step formula $\lceil\log_2((b-a)/\text{tol})\rceil$ |
| [02. Newton–Raphson and Secant Root-Finding](notebooks/02_newton_and_secant_methods.ipynb) | [Sol&nbsp;02](solutions/02_solutions.ipynb) | Tangent-line & chord iterations for real-gas $\mathrm{CO}_2$ molar volume at $6\ \text{MPa}$ | `scipy.optimize.root_scalar` (`newton`, `brentq`); quadratic convergence |

**Part II. Small Linear Systems (Weeks 4–6)**

| Lesson | Solutions | Core Method & Engineering Problem | `SciPy` / Reference Checked Against |
|---|:-:|---|---|
| [03. Naive Gaussian Elimination and Back-Substitution](notebooks/03_gaussian_elimination.ipynb) | [Sol&nbsp;03](solutions/03_solutions.ipynb) | Row-by-row forward elimination & upward back-substitution on three coupled mixing tanks | exact hand fractions `[6.59375, 6.375, 8.6875]`; `scipy.linalg.solve` |
| [04. Partial Pivoting and Ill-Conditioning](notebooks/04_pivoting_and_conditioning.ipynb) | [Sol&nbsp;04](solutions/04_solutions.ipynb) | Row swapping on zero/ $10^{-18}$ pivots & condition number $\kappa(\mathbf{A})$ on a two-cable bracket | Forsythe–Moler benchmark; `np.linalg.cond`; `scipy.linalg.solve` |
| [05. Jacobi and Gauss–Seidel Iteration](notebooks/05_jacobi_and_gauss_seidel.ipynb) | [Sol&nbsp;05](solutions/05_solutions.ipynb) | Neighbor-averaging sweeps on a 5-node heated copper bar & strict diagonal dominance | hand Sweep-1 trace; $2\times$ sweep ratio; `scipy.linalg.solve` |

**Part III. Curve Fitting and Interpolation (Weeks 7–8)**

| Lesson | Solutions | Core Method & Engineering Problem | `SciPy` / Reference Checked Against |
|---|:-:|---|---|
| [06. Straight-Line and Quadratic Least-Squares Fitting](notebooks/06_least_squares_line_and_polynomial.ipynb) | [Sol&nbsp;06](solutions/06_solutions.ipynb) | Centered least-squares sums & microvolt residual diagnostics on Type-K thermocouple data (`thermocouple_calibration.csv`) | `scipy.stats.linregress`; `scipy.optimize.curve_fit`; zero-sum residual identity |
| [07. Piecewise Linear and Cubic Spline Interpolation](notebooks/07_linear_and_cubic_spline_interpolation.ipynb) | [Sol&nbsp;07](solutions/07_solutions.ipynb) | Linear table lookup & $C^2$ natural cubic splines on saturated-steam enthalpy (`steam_saturation_table.csv`) vs. Runge wiggles | `scipy.interpolate.CubicSpline(..., bc_type="natural")`; $\mathcal{O}(h^4)$ rate |

**Part IV. Numerical Calculus and 1D Optimization (Weeks 9–11)**

| Lesson | Solutions | Core Method & Engineering Problem | `SciPy` / Reference Checked Against |
|---|:-:|---|---|
| [08. Finite-Difference Derivatives](notebooks/08_finite_difference_derivatives.ipynb) | [Sol&nbsp;08](solutions/08_solutions.ipynb) | Forward, backward, and central differences for furnace-wall heat flux $q'' = -k \mathrm{d}T/\mathrm{d}x$ & the truncation–roundoff V-curve | `np.gradient`; quadratic exactness; $h_{\text{opt}} \sim \varepsilon_{\text{mach}}^{1/3}$ |
| [09. Trapezoidal and Simpson's Rules for Integration](notebooks/09_trapezoid_and_simpson_integration.ipynb) | [Sol&nbsp;09](solutions/09_solutions.ipynb) | Composite Trapezoid & Simpson's 1/3 integration of pump startup flow logs (`pump_flow_rate.csv`) and smooth $C_p(T)$ | `scipy.integrate.trapezoid`, `simpson`, `quad`; cubic exactness at $n = 2$ |
| [10. 1D Optimization with Golden-Section Search](notebooks/10_golden_section_optimization.ipynb) | [Sol&nbsp;10](solutions/10_solutions.ipynb) | Derivative-free $(0.618)^k$ bracket search for economic steam-pipe insulation thickness | `scipy.optimize.minimize_scalar(..., method="bounded")`; exact $\tau^{k-1}$ width |

**Part V. Differential Equations and What Comes Next (Weeks 12–15)**

| Lesson | Solutions | Core Method & Engineering Problem | `SciPy` / Reference Checked Against |
|---|:-:|---|---|
| [11. Euler's Method for Initial-Value ODEs](notebooks/11_euler_method_for_odes.ipynb) | [Sol&nbsp;11](solutions/11_solutions.ipynb) | Forward Euler tangent stepping on Newton's law of cooling (`coffee_cooling.csv`) & $k\Delta t \le 2$ stability | exact exponential cooling; $\mathcal{O}(\Delta t)$ halving ratio `2.0x` |
| [12. Classical Fourth-Order Runge–Kutta (`RK4`)](notebooks/12_runge_kutta_rk4.ipynb) | [Sol&nbsp;12](solutions/12_solutions.ipynb) | 4-stage `RK4` vector loop on $A \to B \to C$ pharmaceutical batch harvest timing | closed-form Bateman kinetics; `scipy.integrate.solve_ivp`; exact mole balance |
| [13. 1D Boundary-Value Problems by Finite Differences](notebooks/13_finite_difference_boundary_value_problems.ipynb) | [Sol&nbsp;13](solutions/13_solutions.ipynb) | Central differences + ghost-node insulated tip + $\mathcal{O}(N)$ Thomas tridiagonal loop on an aluminum cooling fin | exact $\cosh$ fin formula; `scipy.integrate.solve_bvp`; $\mathcal{O}(\Delta x^2)$ rate |
| [14. 1D Transient Heat Conduction and What Comes Next](notebooks/14_transient_heat_rod_and_next_steps.ipynb) | [Sol&nbsp;14](solutions/14_solutions.ipynb) | Explicit FTCS 1D heat diffusion on a quenched steel rod, $r = \alpha\Delta t/\Delta x^2 \le 0.5$ limit & roadmap into [`engnumeric`](https://github.com/ktwyw/engnumeric) | exact Fourier sine mode; Method-of-Lines `solve_ivp(..., method="BDF")` |

<div align="center">
<a href="docs/atlas.md">
  <img src="docs/images/methods_atlas.png" width="840" alt="The 15 core sophomore numerical methods across Parts I-V showing each lesson, its nm101 plain-loop function, and its SciPy counterpart">
</a>
<br>
<sub>The 15 core sophomore methods across Parts I–V, pairing each plain-loop <code>nm101</code> function with its standard <code>SciPy</code> / <code>NumPy</code> counterpart (<a href="docs/atlas.md"><code>docs/atlas.md</code></a>, <code>tools/make_readme_map.py</code>).</sub>
</div>

## Package Architecture (`src/nm101/`)

Every solver in `src/nm101/` depends on **NumPy alone** (`dependencies = ["numpy>=1.24"]`) and is intentionally written with explicit `for` and `while` loops so second-year students can read and trace every line:

| Module | Purpose |
|---|---|
| `errors` | `machine_eps_loop`, `round_sig`, `absolute_error`, `relative_error`, `percent_error`, `taylor_exp`, `quadratic_roots_naive`, `quadratic_roots_safe` |
| `roots` | `bisection`, `newton`, `secant` (returning step-by-step iteration history tuples) |
| `linear` | `back_substitution`, `gaussian_elimination`, `gaussian_elimination_pivoting`, `residual_norm`, `condition_number_2`, `is_strictly_diagonally_dominant`, `jacobi`, `gauss_seidel`, `sor` |
| `fitting` | `linear_regression`, `polynomial_fit`, `evaluate_polynomial`, `r_squared`, `piecewise_linear`, `natural_cubic_spline` |
| `calculus` | `forward_diff`, `backward_diff`, `central_diff`, `second_diff`, `discrete_derivative`, `trapezoid_rule`, `trapezoid_table`, `simpson_rule`, `simpson_table`, `golden_section_min`, `observed_order` |
| `odes` | `euler_solve`, `heun_solve`, `rk4_solve`, `tridiagonal_solve`, `pin_fin_bvp`, `heat_rod_ftcs` |
| `datasets` | 15-method curriculum catalog (`atlas`, `METHODS_ATLAS`), pure-NumPy CSV loader (`load`, `available`, `describe`, `path`), and 4 `[SYNTHETIC TEACHING DATASET]` CSV logs |
| `plotting` | Lazy-loaded Matplotlib figure helpers (`josey2024` palette, boxed axes, inward ticks, `figure`, `panel_label`, `slope_triangle`) |

## Repository layout

```text
src/nm101/           beginner-readable plain-loop Python package and 4 synthetic teaching CSVs
lessons/             percent-format Python sources for Lessons 00-14
solution_lessons/    percent-format Python sources for Worked Solutions 00-14
notebooks/           15 executed lesson notebooks (.ipynb) with stored outputs and figures
solutions/           15 executed worked-solution notebooks (.ipynb) covering all 45 exercises
docs/                welcome guide, one-page formula/SciPy cheat sheet, 15-method atlas,
                     15-week syllabus, notation, 200-check validation report, references, and figures
tests/               unit/doctest/falsifiability tests, 200-check cross-platform validation, and notebook checks
tools/               deterministic notebook builder, hygiene/execution checker, MyST preprocessor,
                     dataset generator, and gallery/atlas/hero image scripts
myst.yml             Jupyter Book 2 (MyST) online textbook configuration
```

## Where to go next & companion books

- **Prerequisite (Year 1 Python):** [`python-for-engineers`](https://github.com/ktwyw/python-for-engineers), [`from-formulas-to-programs`](https://github.com/ktwyw/from-formulas-to-programs), and [`sympy-for-engineers`](https://github.com/ktwyw/sympy-for-engineers).
- **Direct Sequel (Year 3–4 & Graduate Numerical Methods):** [**`engnumeric`**](https://github.com/ktwyw/engnumeric) — 18 upper-division chapters covering IEEE 754 bit layout, safeguarded Brent & nonlinear Newton/Broyden systems, LU/Cholesky/QR/SVD, preconditioned Krylov & geometric Multigrid, Chebyshev/Remez approximation & FFTs, Automatic Differentiation, Gauss–Kronrod/tanh–sinh quadrature, BFGS/SQP/Interior-Point optimization, stiff Radau IIA/`BDF1`–`BDF6`, spectral BVPs, Sweby TVD shock PDEs, and 2D Galerkin Finite Elements.
- **Computational Thinking, Error Analysis & Regression:** [`engthink`](https://github.com/ktwyw/engthink), [`error-analysis`](https://github.com/ktwyw/error-analysis), [`engregress`](https://github.com/ktwyw/engregress), and [`engdoe`](https://github.com/ktwyw/engdoe).
- **Transport Phenomena & Fluid Simulation:** [`engtransport`](https://github.com/ktwyw/engtransport) and [`engcfd`](https://github.com/ktwyw/engcfd).

## Scope and limitations

- **Designed for clarity on a first encounter, not speed or advanced edge cases.** Functions in `src/nm101/` use explicit Python `for` loops on small vectors and matrices ( $n \le 100$ ) so students can trace every index by hand. Production scripts should call the paired `scipy` routines introduced in Section 4 of each lesson; upper-division solver internals belong to [`engnumeric`](https://github.com/ktwyw/engnumeric).
- **Single-variable roots/optimization and low-degree fits.** Multivariable Newton/Broyden root systems, QR/SVD least squares for high-degree polynomials, multivariable BFGS/constrained optimization, stiff implicit ODE integrators, and 2D PDEs/FEM are intentionally deferred to [`engnumeric`](https://github.com/ktwyw/engnumeric).
- **Synthetic teaching CSVs.** All four CSV datasets in `src/nm101/data/` are deterministic pedagogical logs generated with known reference equations so learners can verify exact error magnitudes.

## Roadmap

Planned additions include interactive browser parameter-slider widgets (`ipywidgets` / JupyterLite) and optional laboratory hardware appendices (Arduino thermocouple + cooling-bath logging). Feedback and suggestions are welcome via [GitHub Issues](https://github.com/ktwyw/numerical-methods-101/issues).

## Author

Yanwei Wang · School of Engineering, Nazarbayev University, Astana, Kazakhstan · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · [wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · [GitHub @ktwyw](https://github.com/ktwyw)

## Citing

If you use this book or its code in teaching or self-study, please cite it via [`CITATION.cff`](CITATION.cff) or:

```bibtex
@software{Wang2026nm101,
  author  = {Wang, Yanwei},
  title   = {Numerical Methods 101 in Python --- A Gentle Second-Year Engineering Introduction},
  year    = {2026},
  version = {1.1.0},
  url     = {https://github.com/ktwyw/numerical-methods-101}
}
```

## License

- **Code** (`src/nm101/*.py`, `tests/`, `tools/`, `lessons/`, `solution_lessons/`): MIT ([`LICENSE`](LICENSE))
- **Text, figures, notebook outputs, and synthetic teaching datasets** (`docs/`, `notebooks/`, `solutions/`, `src/nm101/data/*.csv`): CC BY 4.0 ([`DATA_LICENSE.md`](DATA_LICENSE.md))
