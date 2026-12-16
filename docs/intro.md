# Numerical Methods 101 in Python

**A Gentle Second-Year Engineering Introduction — One Method per Short Notebook, Plain Loops First, Geometric Intuition, and SciPy Side by Side**

```{image} images/hero.gif
:alt: Left: Bisection shrinking the bracket around the liquid depth of a spherical tank. Right: Newton-Raphson sliding down tangent lines to the exact depth in 5 steps
:width: 680px
:align: center
```

## Welcome: Built Specifically for Second-Year Engineering Students

If you know basic Calculus (`d/dx`, $\int f(x) \mathrm{d}x$ ) and how to write a Python `for` loop, **this book was written for you**.

Many numerical analysis textbooks jump straight into abstract matrix factorizations, dense theorems, and twenty variants of every algorithm in a single chapter. When you are seeing numerical computing for the first time in Year 2, that pace hides the simple geometric pictures underneath.

`numerical-methods-101` takes the opposite path:

1. **One method per short lesson (~45 minutes).** Lesson 01 teaches *only* Bisection. Lesson 03 teaches *only* $3 \times 3$ Gaussian elimination. Lesson 11 teaches *only* Euler's method.
2. **By hand first, plain `for` loops second, `SciPy` third.** Before calling any library function, you trace 2–3 steps with a pocket calculator, write a 10–15 line `for` or `while` loop with clear variable names, and then verify that your loop matches professional `scipy` routines to 15 decimal digits.
3. **One everyday engineering problem per lesson.** You will find the liquid depth in a spherical tank, real $\mathrm{CO}_2$ gas volume at $6\ \text{MPa}$, salt concentrations in three mixing tanks, tensions in a two-cable bracket, Type-K thermocouple calibration, steam-table enthalpy lookup, furnace-wall heat flux, pump startup volume, optimal steam-pipe insulation thickness, batch-reactor harvest timing, cooling-fin temperatures, and transient steel-rod cooling.
4. **Every lesson diagnoses what can go wrong.** Every second exercise (`[Diagnose]`) lets you trigger and fix a classic failure mode safely — subtracting nearly equal numbers, a touching root with no sign change, a zero or $10^{-18}$ pivot, an outlier pulling a calibration line, a wiggly degree-10 polynomial, finite-difference round-off below $h = 10^{-6}$, or an oversized heat-equation time step crossing $r = 0.5$.

---

## Where This Book Sits in Your Engineering Journey

```mermaid
flowchart LR
    Y1["Year 1: Intro Python<br/>python-for-engineers<br/>from-formulas-to-programs"] --> Y2["Year 2: THIS BOOK<br/>numerical-methods-101<br/>15 single-method loop + SciPy lessons"]
    Y2 --> Y3["Year 3-4 & Graduate<br/>engnumeric (v1.2.0)<br/>LU/QR/SVD, Krylov, Multigrid, FFT,<br/>AD, Stiff Radau, Spectral & 2D FEM"]
```

- **New to Python loops and plots?** Start with [`python-for-engineers`](https://github.com/ktwyw/python-for-engineers) or [`from-formulas-to-programs`](https://github.com/ktwyw/from-formulas-to-programs).
- **Ready for Year-2 Engineering Numerical Methods?** Start right here at [Lesson 00](../notebooks/00_floating_point_and_rounding_error.ipynb).
- **Finished Lesson 14 and ready for research-grade solvers (LU/Cholesky/QR/SVD, Krylov & Multigrid, FFT, Automatic Differentiation, BFGS/SQP, Stiff Radau IIA, Spectral BVPs & 2D Finite Elements)?** Step smoothly into [**`engnumeric`**](https://ktwyw.github.io/engnumeric/).

---

## Which Lesson Solves My Problem?

| What Do You Want to Compute? | Start Here | Plain-Loop Function (`nm101`) | Standard `SciPy` / `NumPy` Routine |
|---|---|---|---|
| Why did subtracting two close numbers lose accuracy? | [Lesson 00](../notebooks/00_floating_point_and_rounding_error.ipynb) | `errors.quadratic_roots_safe` | `np.finfo(float).eps` |
| Solve one nonlinear equation $f(x) = 0$ safely with a bracket | [Lesson 01](../notebooks/01_bisection_method.ipynb) | `roots.bisection` | `scipy.optimize.bisect` |
| Solve $f(x) = 0$ in 5 fast tangent or chord steps | [Lesson 02](../notebooks/02_newton_and_secant_methods.ipynb) | `roots.newton`, `roots.secant` | `scipy.optimize.root_scalar` |
| Solve 3 to 50 coupled linear balance equations $\mathbf{A}\mathbf{x} = \mathbf{b}$ | [Lesson 03](../notebooks/03_gaussian_elimination.ipynb)–[04](../notebooks/04_pivoting_and_conditioning.ipynb) | `linear.gaussian_elimination_pivoting` | `scipy.linalg.solve`, `np.linalg.cond` |
| Relax steady temperatures across a grid of neighbors | [Lesson 05](../notebooks/05_jacobi_and_gauss_seidel.ipynb) | `linear.jacobi`, `gauss_seidel`, `sor` | `scipy.sparse.linalg.spsolve` |
| Fit a clean calibration line/curve through **noisy** lab data | [Lesson 06](../notebooks/06_least_squares_line_and_polynomial.ipynb) | `fitting.linear_regression` | `scipy.stats.linregress`, `curve_fit` |
| Look up intermediate values in an **exact** property table | [Lesson 07](../notebooks/07_linear_and_cubic_spline_interpolation.ipynb) | `fitting.natural_cubic_spline` | `scipy.interpolate.CubicSpline` |
| Estimate a derivative or heat flux from discrete readings | [Lesson 08](../notebooks/08_finite_difference_derivatives.ipynb) | `calculus.central_diff` | `np.gradient` |
| Integrate area/volume under sensor logs or a formula | [Lesson 09](../notebooks/09_trapezoid_and_simpson_integration.ipynb) | `calculus.trapezoid_rule`, `simpson_rule` | `scipy.integrate.trapezoid`, `simpson`, `quad` |
| Minimize a 1D engineering cost function $C(x)$ | [Lesson 10](../notebooks/10_golden_section_optimization.ipynb) | `calculus.golden_section_min` | `scipy.optimize.minimize_scalar` |
| March an initial-value ODE $\mathrm{d}\mathbf{y}/\mathrm{d}t = \mathbf{f}(t, \mathbf{y})$ in time | [Lesson 11](../notebooks/11_euler_method_for_odes.ipynb)–[12](../notebooks/12_runge_kutta_rk4.ipynb) | `odes.euler_solve`, `heun_solve`, `rk4_solve` | `scipy.integrate.solve_ivp` |
| Solve a 1D steady fin/beam BVP or transient heat-rod PDE | [Lesson 13](../notebooks/13_finite_difference_boundary_value_problems.ipynb)–[14](../notebooks/14_transient_heat_rod_and_next_steps.ipynb) | `odes.pin_fin_bvp`, `odes.heat_rod_ftcs` | `scipy.integrate.solve_bvp` |

---

## Verification and Course Resources

```{image} images/checks_overview.png
:alt: 200 out of 200 passing automated verification checks across Parts I-V alongside Order-1, Order-2, and Order-4 error slopes
:width: 680px
:align: center
```

Every plain-loop function in `nm101` is tested against **200 automated checks** across Parts I–V in the [Stratified Validation Report](VALIDATION.md). Keep the [One-Page Formula & SciPy Cheat Sheet](cheatsheet.md) open alongside the [15 Core Methods Atlas](atlas.md), the [15-Week Semester Syllabus](syllabus.md), [Symbols & Notation](notation.md), and [Suggested References](references.md).
