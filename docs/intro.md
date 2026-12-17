# Numerical Methods 101 in Python

**One Method per Lesson, Plain Loops First, Geometric Intuition, and SciPy Side by Side**

```{image} images/hero.gif
:alt: Left: Bisection shrinking the bracket around the liquid depth of a spherical tank. Right: Newton-Raphson sliding down tangent lines to the exact depth in 5 steps
:width: 680px
:align: center
```

## Approach and Structure

Standard numerical analysis textbooks often introduce dozens of matrix factorizations, convergence proofs, and solver variants inside a single chapter. On a first course in numerical methods — armed with single-variable calculus and basic Python loops — that density can obscure the simple geometric ideas underneath each algorithm.

`numerical-methods-101` organizes the subject into 15 focused lessons:

1. **One method per lesson (~45 minutes).** Lesson 01 covers Bisection. Lesson 03 covers $3 \times 3$ Gaussian elimination. Lesson 09 covers Trapezoid and Simpson integration. Lesson 11 covers Euler's method.
2. **By hand first, plain `for` loops second, `SciPy` third.** Each lesson traces 2–3 steps by hand, implements the method in a 10–18 line `for` or `while` loop without opaque array idioms, and compares the result directly against the standard `scipy` or `numpy` routine.
3. **Concrete engineering problems.** Lessons solve for liquid depth in a spherical storage tank, real-gas $\mathrm{CO}_2$ molar volume at $6\ \text{MPa}$, steady salt balances across three mixing tanks, tensions in a two-cable bracket, Type-K thermocouple calibration, saturated-steam enthalpy lookup, furnace-wall heat flux, centrifugal pump startup volume, economic pipe-insulation thickness, batch-reactor harvest timing, pin-fin temperature profiles, and transient steel-rod cooling.
4. **Failure-mode diagnostics.** The second exercise (`[Diagnose]`) in every lesson isolates a concrete numerical failure mode — subtractive cancellation, an even-multiplicity root without a sign change, a zero or $10^{-18}$ pivot, outlier leverage in least squares, Runge oscillations on equispaced polynomial interpolation, finite-difference round-off below $h = 10^{-6}$, or explicit diffusion instability past $r = 0.5$.

---

## Prerequisites and Companion Textbooks

```mermaid
flowchart LR
    Y1["Python Foundations<br/>python-for-engineers<br/>from-formulas-to-programs"] --> Y2["Numerical Methods 101<br/>numerical-methods-101<br/>15 single-method loop + SciPy lessons"]
    Y2 --> Y3["Comprehensive Numerical Methods<br/>engnumeric<br/>LU/QR/SVD, Krylov, Multigrid, FFT,<br/>AD, Stiff Radau, Spectral & 2D FEM"]
```

- **Prerequisites:** Single-variable calculus (derivatives, Taylor series, definite integrals) and introductory Python (`for`/`while` loops, functions, basic plots), as covered in [`python-for-engineers`](https://github.com/ktwyw/python-for-engineers) or [`from-formulas-to-programs`](https://github.com/ktwyw/from-formulas-to-programs).
- **Starting point:** Begin with [Lesson 00 — Floating-Point Numbers and Rounding Error](../notebooks/00_floating_point_and_rounding_error.ipynb).
- **Continuation:** For matrix factorizations (`LU`, `Cholesky`, `QR`, `SVD`), Krylov and multigrid solvers, `FFT` spectral analysis, automatic differentiation, constrained optimization, stiff `Radau` / `BDF` integrators, spectral boundary-value solvers, and 2D finite elements, continue to [**`engnumeric`**](https://ktwyw.github.io/engnumeric/).

---

## Method Selection Guide

| Computational Task | Lesson | Plain-Loop Function (`nm101`) | Standard `SciPy` / `NumPy` Routine |
|---|---|---|---|
| Diagnose rounding error and subtractive cancellation | [Lesson 00](../notebooks/00_floating_point_and_rounding_error.ipynb) | `errors.quadratic_roots_safe` | `np.finfo(float).eps` |
| Solve one nonlinear equation $f(x) = 0$ with a sign-change bracket | [Lesson 01](../notebooks/01_bisection_method.ipynb) | `roots.bisection` | `scipy.optimize.bisect` |
| Solve $f(x) = 0$ with tangent or secant iterations | [Lesson 02](../notebooks/02_newton_and_secant_methods.ipynb) | `roots.newton`, `roots.secant` | `scipy.optimize.root_scalar` |
| Solve coupled linear balance equations $\mathbf{A}\mathbf{x} = \mathbf{b}$ | [Lesson 03](../notebooks/03_gaussian_elimination.ipynb)–[04](../notebooks/04_pivoting_and_conditioning.ipynb) | `linear.gaussian_elimination_pivoting` | `scipy.linalg.solve`, `np.linalg.cond` |
| Relax steady nodal values across a grid of neighbors | [Lesson 05](../notebooks/05_jacobi_and_gauss_seidel.ipynb) | `linear.jacobi`, `gauss_seidel`, `sor` | `scipy.sparse.linalg.spsolve` |
| Fit a low-degree curve through noisy experimental data | [Lesson 06](../notebooks/06_least_squares_line_and_polynomial.ipynb) | `fitting.linear_regression` | `scipy.stats.linregress`, `curve_fit` |
| Interpolate intermediate values in a reference table | [Lesson 07](../notebooks/07_linear_and_cubic_spline_interpolation.ipynb) | `fitting.natural_cubic_spline` | `scipy.interpolate.CubicSpline` |
| Estimate derivatives from a function or discrete grid | [Lesson 08](../notebooks/08_finite_difference_derivatives.ipynb) | `calculus.central_diff` | `np.gradient` |
| Integrate area or volume from discrete logs or a formula | [Lesson 09](../notebooks/09_trapezoid_and_simpson_integration.ipynb) | `calculus.trapezoid_rule`, `simpson_rule` | `scipy.integrate.trapezoid`, `simpson`, `quad` |
| Minimize a 1D objective function $C(x)$ on $[a, b]$ | [Lesson 10](../notebooks/10_golden_section_optimization.ipynb) | `calculus.golden_section_min` | `scipy.optimize.minimize_scalar` |
| Integrate an initial-value ODE $\mathrm{d}\mathbf{y}/\mathrm{d}t = \mathbf{f}(t, \mathbf{y})$ | [Lesson 11](../notebooks/11_euler_method_for_odes.ipynb)–[12](../notebooks/12_runge_kutta_rk4.ipynb) | `odes.euler_solve`, `heun_solve`, `rk4_solve` | `scipy.integrate.solve_ivp` |
| Solve a 1D boundary-value problem or transient heat PDE | [Lesson 13](../notebooks/13_finite_difference_boundary_value_problems.ipynb)–[14](../notebooks/14_transient_heat_rod_and_next_steps.ipynb) | `odes.pin_fin_bvp`, `odes.heat_rod_ftcs` | `scipy.integrate.solve_bvp` |

---

## Verification and Course Resources

```{image} images/checks_overview.png
:alt: 200 out of 200 passing automated verification checks across Parts I-V alongside Order-1, Order-2, and Order-4 error slopes
:width: 680px
:align: center
```

Every plain-loop function in `nm101` is verified against **200 automated checks** across Parts I–V in the [Stratified Validation Report](VALIDATION.md). Additional reference pages include the [Formula & SciPy Quick Reference](cheatsheet.md), the [15 Core Methods Atlas](atlas.md), the [15-Week Semester Syllabus](syllabus.md), [Symbols & Notation](notation.md), and [References](references.md).
