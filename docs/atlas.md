# The 15 Core Sophomore Methods (`nm101` Loop vs. `SciPy`)

Every lesson in `numerical-methods-101` teaches **one** foundational method in two stages:
1. **Build it yourself** in 10–18 lines of plain `for` or `while` loops so there are zero black boxes.
2. **Call the standard library routine** (`scipy` or `numpy`) side by side and verify that both give the same engineering answer.

```{image} images/methods_atlas.png
:alt: The 15 core sophomore numerical methods across Parts I-V showing each lesson, its nm101 plain-loop function, and its SciPy counterpart
:width: 820px
:align: center
```

| # | Part | Lesson | Core Numerical Method | Plain-Loop Idea | `nm101` Loop Function | Standard `SciPy` / `NumPy` Call |
|---:|:-:|---|---|---|---|---|
| 1 | I | [Lesson 00](../notebooks/00_floating_point_and_rounding_error.ipynb) | Floating-Point Rounding & Safe Quadratic | Halve `eps` until `1 + eps/2 == 1`; use Vieta's $c / q$ to avoid subtracting nearly equal roots | `errors.machine_eps_loop`, `errors.quadratic_roots_safe` | `np.finfo(float).eps` |
| 2 | I | [Lesson 01](../notebooks/01_bisection_method.ipynb) | Bisection Bracket Halving | Keep the half-interval where $f(a)\cdot f(b) < 0$; uncertainty halves every step | `roots.bisection` | `scipy.optimize.bisect` |
| 3 | I | [Lesson 02](../notebooks/02_newton_and_secant_methods.ipynb) | Newton–Raphson & Secant | Slide down the local tangent (or two-point chord) to $y = 0$; accurate digits double per step | `roots.newton`, `roots.secant` | `scipy.optimize.root_scalar` |
| 4 | II | [Lesson 03](../notebooks/03_gaussian_elimination.ipynb) | Naive Gaussian Elimination | Zero sub-diagonal entries row by row in $\frac{2}{3}n^3$ ops, then back-substitute upward | `linear.gaussian_elimination`, `linear.back_substitution` | `scipy.linalg.solve` |
| 5 | II | [Lesson 04](../notebooks/04_pivoting_and_conditioning.ipynb) | Partial Pivoting & Conditioning | Swap the largest column entry onto the pivot before dividing; check $\kappa(\mathbf{A})$ for parallel lines | `linear.gaussian_elimination_pivoting`, `linear.condition_number_2` | `scipy.linalg.solve`, `np.linalg.cond` |
| 6 | II | [Lesson 05](../notebooks/05_jacobi_and_gauss_seidel.ipynb) | Jacobi & Gauss–Seidel Iteration | Relax each node from its neighbors; in-place Gauss–Seidel converges in half the sweeps | `linear.jacobi`, `linear.gauss_seidel` | `scipy.sparse.linalg.spsolve` |
| 7 | III | [Lesson 06](../notebooks/06_least_squares_line_and_polynomial.ipynb) | Straight-Line & Quadratic Least Squares | Minimize $\sum (y_i - \hat{y} _i)^2$ via centered sums; always inspect residual scatter | `fitting.linear_regression`, `fitting.polynomial_fit` | `scipy.stats.linregress`, `scipy.optimize.curve_fit` |
| 8 | III | [Lesson 07](../notebooks/07_linear_and_cubic_spline_interpolation.ipynb) | Piecewise Linear & Cubic Splines | Join reference table rows with local chords or smooth $C^2$ cubics rather than wiggly global polynomials | `fitting.piecewise_linear`, `fitting.natural_cubic_spline` | `scipy.interpolate.CubicSpline` |
| 9 | IV | [Lesson 08](../notebooks/08_finite_difference_derivatives.ipynb) | Finite-Difference Derivatives | Centered $(f(x+h) - f(x-h))/(2h)$ gives $\mathcal{O}(h^2)$ accuracy above the $h \approx 10^{-5}$ V-curve floor | `calculus.forward_diff`, `calculus.central_diff`, `calculus.second_diff` | `np.gradient` |
| 10 | IV | [Lesson 09](../notebooks/09_trapezoid_and_simpson_integration.ipynb) | Trapezoid & Simpson's 1/3 Integration | Sum straight-top trapezoids $\mathcal{O}(h^2)$ or 3-point parabolas $\mathcal{O}(h^4)$ over even panels | `calculus.trapezoid_rule`, `calculus.simpson_rule` | `scipy.integrate.trapezoid`, `simpson`, `quad` |
| 11 | IV | [Lesson 10](../notebooks/10_golden_section_optimization.ipynb) | Golden-Section 1D Optimization | Place interior probes at $\tau \approx 0.618$ so each step narrows the valley with one new call | `calculus.golden_section_min` | `scipy.optimize.minimize_scalar` |
| 12 | V | [Lesson 11](../notebooks/11_euler_method_for_odes.ipynb) | Forward Euler ODE Time-Stepping | Step along current slope $y_{n+1} = y_n + \Delta t f(t_n, y_n)$; global error scales as $\mathcal{O}(\Delta t)$ | `odes.euler_solve` | `scipy.integrate.solve_ivp` |
| 13 | V | [Lesson 12](../notebooks/12_runge_kutta_rk4.ipynb) | Classical Fourth-Order `RK4` | Blend start, two midpoint, and end slopes $(1, 2, 2, 1)/6$ for $\mathcal{O}(\Delta t^4)$ accuracy | `odes.rk4_solve` | `scipy.integrate.solve_ivp(..., method="RK45")` |
| 14 | V | [Lesson 13](../notebooks/13_finite_difference_boundary_value_problems.ipynb) | 1D Finite-Difference BVP | Replace $T''(x)$ at grid nodes by central differences and solve in $\mathcal{O}(N)$ via Thomas loops | `odes.pin_fin_bvp`, `odes.tridiagonal_solve` | `scipy.integrate.solve_bvp` |
| 15 | V | [Lesson 14](../notebooks/14_transient_heat_rod_and_next_steps.ipynb) | Explicit FTCS 1D Heat PDE | March temperatures forward explicitly when mesh Fourier number $r = \alpha\Delta t / \Delta x^2 \le 0.5$ | `odes.heat_rod_ftcs` | [`engnumeric.pde.heat_1d`](https://github.com/ktwyw/engnumeric) |
