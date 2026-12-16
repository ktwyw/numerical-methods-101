# Stratified Validation Report (`150 / 150` Automated Checks)

Generated deterministically by `python docs/validate.py --strict` (`150 / 150` checks passing).
Every plain-loop implementation in `src/nm101/` is verified against closed-form analytical solutions,
by-hand walkthrough values, asymptotic grid-halving error ratios, edge-case guards, and `scipy` reference routines.

## Summary by Course Part

| Course Part | Lessons Covered | Checks Passed | Representative Verifications |
|---|---|---:|---|
| **Part I: Numbers, Errors & Root-Finding** | Lessons 00–02 | `30 / 30` | IEEE 754 `2^-52` halving loop, Vieta cancellation-safe quadratic, Bisection step bound, Newton & Secant vs. `scipy.optimize` |
| **Part II: Small Linear Systems** | Lessons 03–05 | `30 / 30` | 3-tank & Kirchhoff exact rationals, Forsythe–Moler `1e-18` pivot rescue, $37^\circ$ rotation invariance, Jacobi vs. Gauss–Seidel sweeps |
| **Part III: Curve Fitting & Interpolation** | Lessons 06–07 | `30 / 30` | Centered regression on `1e8`-shifted data, `linregress` parity, steam-table lookup, `CubicSpline` parity & $\mathcal{O}(h^4)$ rate |
| **Part IV: Numerical Calculus & 1D Optimization** | Lessons 08–10 | `30 / 30` | $\mathcal{O}(h)$ vs. $\mathcal{O}(h^2)$ differences, `numpy.gradient`, Trapezoid $\mathcal{O}(h^2)$ vs. Simpson $\mathcal{O}(h^4)$, golden-ratio `0.618` shrinkage |
| **Part V: Differential Equations** | Lessons 11–14 | `30 / 30` | Euler $\mathcal{O}(\Delta t)$ vs. `RK4` $\mathcal{O}(\Delta t^4)$, `solve_ivp` mole balance, Thomas pin-fin BVP vs. `solve_bvp`, FTCS $r = 0.5$ threshold |
| **Total** | **All 15 Lessons (`00`–`14`)** | **`150 / 150`** | **Verified on Linux, Windows, and macOS (Python 3.10–3.13)** |

## Part I: Numbers, Errors & Root-Finding (`30 / 30`)

| # | Check | Reference | Computed | Expected | `|Diff|` | Status |
|---:|---|---|---:|---:|---:|:-:|
| 1 | machine_eps_loop equals 2^-52 (numpy.finfo(float).eps) | IEEE 754 binary64 | `2.22045e-16` | `2.22045e-16` | `0.00e+00` | **PASS** |
| 2 | 1.0 + machine_eps_loop() > 1.0 | definition of eps | `1` | `1` | `0.00e+00` | **PASS** |
| 3 | 1.0 + machine_eps_loop() / 2.0 == 1.0 | round-to-even tie | `1` | `1` | `0.00e+00` | **PASS** |
| 4 | round_sig(3.14159265, 4) == 3.142 | 4 significant figures | `3.142` | `3.142` | `0.00e+00` | **PASS** |
| 5 | round_sig(0.0045678, 3) == 0.00457 | leading zeros ignored | `0.00457` | `0.00457` | `0.00e+00` | **PASS** |
| 6 | percent_error(9.8, 10.0) == 2.0% | exact formula | `2` | `2` | `7.33e-15` | **PASS** |
| 7 | taylor_exp(1.5, 25) matches math.exp(1.5) | math.exp | `4.48169` | `4.48169` | `1.78e-15` | **PASS** |
| 8 | reciprocal 1/taylor_exp(12, 55) beats alternating taylor_exp(-12, 55) | cancellation test | `6.14421e-06` | `6.14421e-06` | `2.54e-21` | **PASS** |
| 9 | quadratic_roots_safe Vieta product r1 * r2 == c / a at b = 1e8 | Vieta identity | `1` | `1` | `0.00e+00` | **PASS** |
| 10 | quadratic_roots_safe degenerates cleanly when a = 0 | linear limit -c/b | `2.5` | `2.5` | `0.00e+00` | **PASS** |
| 11 | bisection spherical tank depth matches scipy.optimize.bisect | SciPy bisect | `1.20349` | `1.20349` | `3.41e-12` | **PASS** |
| 12 | bisection iteration count equals ceil(log2((b - a) / tol)) | exact halving count | `39` | `39` | `0.00e+00` | **PASS** |
| 13 | bisection returns exact left endpoint when f(a) == 0 | endpoint root | `2` | `2` | `0.00e+00` | **PASS** |
| 14 | bisection returns exact right endpoint when f(b) == 0 | endpoint root | `5` | `5` | `0.00e+00` | **PASS** |
| 15 | bisection accepts reversed bracket order (a > b) | symmetry | `1.20349` | `1.20349` | `0.00e+00` | **PASS** |
| 16 | bisection odd-function parity on sin(x - 0.3) vs -sin(-x - 0.3) | odd symmetry | `0.5` | `0.5` | `0.00e+00` | **PASS** |
| 17 | bisection raises ValueError when f(a)*f(b) > 0 | bracket guard | `1` | `1` | `0.00e+00` | **PASS** |
| 18 | bisection solves Colebrook turbulent pipe friction | SciPy bisect | `0.0221745` | `0.0221745` | `1.57e-12` | **PASS** |
| 19 | bisection final bracket half-width <= tol | error guarantee | `1` | `1` | `0.00e+00` | **PASS** |
| 20 | bisection converges on steep cubic x^3 - 2x - 5 = 0 | Wallis cubic | `2.09455` | `2.09455` | `2.14e-13` | **PASS** |
| 21 | Newton reaches sqrt(2) to 1e-15 in <= 6 steps | math.sqrt(2) | `1.41421` | `1.41421` | `2.22e-16` | **PASS** |
| 22 | Newton step count on sqrt(2) from 1.5 is <= 6 | quadratic speed | `1` | `1` | `0.00e+00` | **PASS** |
| 23 | Newton CO2 van der Waals molar volume matches SciPy root_scalar | SciPy newton | `0.000321755` | `0.000321755` | `5.01e-17` | **PASS** |
| 24 | Secant CO2 van der Waals molar volume matches Newton without derivative | Newton parity | `0.000321755` | `0.000321755` | `5.01e-17` | **PASS** |
| 25 | Secant Colebrook friction factor converges in <= 8 steps | superlinear speed | `1` | `1` | `0.00e+00` | **PASS** |
| 26 | Secant Colebrook friction factor matches SciPy brentq | SciPy brentq | `0.0221745` | `0.0221745` | `4.16e-16` | **PASS** |
| 27 | Newton raises ZeroDivisionError when f'(x0) == 0 | zero-slope guard | `1` | `1` | `0.00e+00` | **PASS** |
| 28 | Secant raises ZeroDivisionError on horizontal initial chord | chord guard | `1` | `1` | `0.00e+00` | **PASS** |
| 29 | Newton reports converged=False on trapped 0 <-> 1 2-cycle | cycle detection | `1` | `1` | `0.00e+00` | **PASS** |
| 30 | Newton solves Kepler's eccentric anomaly E - e sin(E) = M | residual == 0 | `0` | `0` | `0.00e+00` | **PASS** |

## Part II: Small Linear Systems (`30 / 30`)

| # | Check | Reference | Computed | Expected | `|Diff|` | Status |
|---:|---|---|---:|---:|---:|:-:|
| 1 | back_substitution solves 3x3 upper-triangular system exactly | hand [11/6, 7/3, 3] | `0` | `0` | `0.00e+00` | **PASS** |
| 2 | gaussian_elimination 3-tank mass balance matches exact hand fractions | [6.59375, 6.375, 8.6875] | `0` | `0` | `0.00e+00` | **PASS** |
| 3 | gaussian_elimination matches scipy.linalg.solve | SciPy solve | `0` | `0` | `0.00e+00` | **PASS** |
| 4 | 3-tank residual norm max\|A c - b\| is at machine zero | conservation check | `0` | `0` | `0.00e+00` | **PASS** |
| 5 | gaussian_elimination solves 10x10 diagonally dominant system | SciPy solve | `1.38778e-17` | `0` | `1.39e-17` | **PASS** |
| 6 | gaussian_elimination satisfies scale invariance (1e6 * b -> 1e6 * x) | linearity | `0` | `0` | `0.00e+00` | **PASS** |
| 7 | naive gaussian_elimination raises ZeroDivisionError on zero diagonal pivot | zero-pivot guard | `1` | `1` | `0.00e+00` | **PASS** |
| 8 | gaussian_elimination on identity matrix returns b unchanged | I x = b | `0` | `0` | `0.00e+00` | **PASS** |
| 9 | 3-loop Kirchhoff circuit matches [372/137, 108/137, -32/137] | exact rational | `4.44089e-16` | `0` | `4.44e-16` | **PASS** |
| 10 | gaussian_elimination does not mutate caller's input A or b | immutability | `1` | `1` | `0.00e+00` | **PASS** |
| 11 | gaussian_elimination_pivoting solves zero-top-pivot 3x3 system | exact [23/17, 43/17, 50/17] | `0` | `0` | `0.00e+00` | **PASS** |
| 12 | partial pivoting recovers x1 = 1.0 on Forsythe-Moler 1e-18 pivot | Forsythe & Moler 1967 | `1` | `1` | `0.00e+00` | **PASS** |
| 13 | naive elimination without pivoting gives x1 = 0.0 on 1e-18 pivot | known failure mode | `0` | `0` | `0.00e+00` | **PASS** |
| 14 | gaussian_elimination_pivoting matches SciPy on 25x25 random matrix | SciPy solve | `2.84217e-14` | `0` | `2.84e-14` | **PASS** |
| 15 | gaussian_elimination_pivoting raises ValueError on singular matrix | singularity guard | `1` | `1` | `0.00e+00` | **PASS** |
| 16 | condition_number_2(I) == 1.0 | orthogonal minimum | `1` | `1` | `0.00e+00` | **PASS** |
| 17 | 2D rotation matrix has condition_number_2 == 1.0 | isometry | `1` | `1` | `0.00e+00` | **PASS** |
| 18 | condition_number_2 matches numpy.linalg.cond | NumPy SVD | `1.84893` | `1.84893` | `0.00e+00` | **PASS** |
| 19 | condition_number_2 returns inf on singular matrix | rank-deficient | `1` | `1` | `0.00e+00` | **PASS** |
| 20 | rotated system (R A) x = R b gives identical solution x | frame invariance | `2.22045e-16` | `0` | `2.22e-16` | **PASS** |
| 21 | is_strictly_diagonally_dominant True on [5, -1; -1, 5] | row dominance | `1` | `1` | `0.00e+00` | **PASS** |
| 22 | is_strictly_diagonally_dominant False on [1, 3; 4, 1] | non-dominant | `1` | `1` | `0.00e+00` | **PASS** |
| 23 | Jacobi converges on 5-node heated copper bar to SciPy reference | SciPy solve | `3.07665e-11` | `0` | `3.08e-11` | **PASS** |
| 24 | Gauss-Seidel converges on 5-node heated copper bar to SciPy reference | SciPy solve | `2.68585e-11` | `0` | `2.69e-11` | **PASS** |
| 25 | Gauss-Seidel takes fewer than 60% of Jacobi sweeps on 1D bar | rho_GS = rho_J^2 | `1` | `1` | `0.00e+00` | **PASS** |
| 26 | Jacobi Sweep 1 matches hand calculation [1.8, 0.8, 1.2] | by-hand trace | `0` | `0` | `0.00e+00` | **PASS** |
| 27 | Gauss-Seidel Sweep 1 matches hand calculation [1.8, 1.16, 1.432] | by-hand trace | `0` | `0` | `0.00e+00` | **PASS** |
| 28 | Gauss-Seidel converges to same answer from nonzero initial guess x0 | uniqueness | `1.02718e-12` | `0` | `1.03e-12` | **PASS** |
| 29 | non-dominant row ordering diverges (converged == False) | known failure mode | `1` | `1` | `0.00e+00` | **PASS** |
| 30 | Jacobi raises ZeroDivisionError when diagonal entry is zero | zero-diagonal guard | `1` | `1` | `0.00e+00` | **PASS** |

## Part III: Curve Fitting & Interpolation (`30 / 30`)

| # | Check | Reference | Computed | Expected | `|Diff|` | Status |
|---:|---|---|---:|---:|---:|:-:|
| 1 | linear_regression 3-point slope matches hand 0.0405 | by-hand sum | `0.0405` | `0.0405` | `6.94e-18` | **PASS** |
| 2 | linear_regression 3-point intercept matches hand 0.05 | by-hand sum | `0.05` | `0.05` | `1.80e-16` | **PASS** |
| 3 | thermocouple linear slope matches scipy.stats.linregress | SciPy linregress | `0.0412186` | `0.0412186` | `6.94e-18` | **PASS** |
| 4 | thermocouple linear intercept matches scipy.stats.linregress | SciPy linregress | `-0.0404273` | `-0.0404273` | `8.88e-16` | **PASS** |
| 5 | thermocouple R^2 matches linregress.rvalue**2 | SciPy linregress | `0.999863` | `0.999863` | `1.11e-16` | **PASS** |
| 6 | sum of linear least-squares residuals equals zero | normal-equation identity | `-1.283e-14` | `0` | `1.28e-14` | **PASS** |
| 7 | fitted line passes through centroid (x_mean, y_mean) | centroid theorem | `4.08144` | `4.08144` | `0.00e+00` | **PASS** |
| 8 | centered linear_regression preserves exact slope 3.0 on 1e8-shifted x | cancellation immunity | `3` | `3` | `0.00e+00` | **PASS** |
| 9 | polynomial_fit(degree=2) recovers exact quadratic [1.5, -0.8, 2.25] | exact polynomial | `8.88178e-16` | `0` | `8.88e-16` | **PASS** |
| 10 | polynomial_fit R^2 == 1.0 on noise-free quadratic | exact fit | `1` | `1` | `0.00e+00` | **PASS** |
| 11 | polynomial_fit(degree=1) agrees with linear_regression | consistency | `1.54737e-15` | `0` | `1.55e-15` | **PASS** |
| 12 | evaluate_polynomial Horner loop matches numpy.polyval | Horner rule | `4.2406` | `4.2406` | `0.00e+00` | **PASS** |
| 13 | r_squared returns 1.0 when y_pred == y_true | identity | `1` | `1` | `0.00e+00` | **PASS** |
| 14 | linear_regression raises ValueError when all x values are identical | zero-variance guard | `1` | `1` | `0.00e+00` | **PASS** |
| 15 | quadratic thermocouple fit reduces residual SSE below straight-line SSE | nested model SSE | `1` | `1` | `0.00e+00` | **PASS** |
| 16 | piecewise_linear reproduces every table knot exactly | knot interpolation | `0` | `0` | `0.00e+00` | **PASS** |
| 17 | piecewise_linear steam lookup at 152 degC matches hand 2718.86 | by-hand chord | `2718.87` | `2718.86` | `1.00e-02` | **PASS** |
| 18 | piecewise_linear reproduces any global straight line everywhere | linear precision | `15.9` | `15.9` | `0.00e+00` | **PASS** |
| 19 | natural_cubic_spline 3-knot hand check at x = 0.5 equals 11/16 | by-hand M1 = -3 | `0.6875` | `0.6875` | `0.00e+00` | **PASS** |
| 20 | natural_cubic_spline reproduces every steam-table knot | knot interpolation | `0` | `0` | `0.00e+00` | **PASS** |
| 21 | natural_cubic_spline matches scipy.interpolate.CubicSpline(bc_type='natural') | SciPy CubicSpline | `9.09495e-13` | `0` | `9.09e-13` | **PASS** |
| 22 | natural_cubic_spline reproduces any straight line exactly (M_i == 0) | linear precision | `8.6` | `8.6` | `0.00e+00` | **PASS** |
| 23 | natural_cubic_spline with 2 knots falls back cleanly to linear segment | 2-knot edge case | `4` | `4` | `0.00e+00` | **PASS** |
| 24 | piecewise_linear raises ValueError on out-of-domain extrapolation | domain guard | `1` | `1` | `0.00e+00` | **PASS** |
| 25 | natural_cubic_spline raises ValueError when x_knots are not increasing | monotonicity guard | `1` | `1` | `0.00e+00` | **PASS** |
| 26 | cubic spline error on 11-point Runge curve is >20x smaller than degree-10 polynomial | Runge phenomenon | `1` | `1` | `0.00e+00` | **PASS** |
| 27 | piecewise_linear error drops by 4x when panel width halves (O(h^2)) | second-order rate | `3.98709` | `4` | `1.29e-02` | **PASS** |
| 28 | natural_cubic_spline error on sin([0, pi]) drops by 16x per halving (O(h^4)) | fourth-order rate | `16.0956` | `16` | `9.56e-02` | **PASS** |
| 29 | natural_cubic_spline slope is continuous across interior knot T = 130 degC | C^1 continuity | `1.09425` | `1.09425` | `4.55e-08` | **PASS** |
| 30 | natural_cubic_spline scalar query returns a Python float | return type | `1` | `1` | `0.00e+00` | **PASS** |

## Part IV: Numerical Calculus & 1D Optimization (`30 / 30`)

| # | Check | Reference | Computed | Expected | `|Diff|` | Status |
|---:|---|---|---:|---:|---:|:-:|
| 1 | central_diff is exact on any quadratic polynomial | zero f'''(x) | `5.2` | `5.2` | `0.00e+00` | **PASS** |
| 2 | second_diff is exact on any cubic with zero fourth derivative? exact on quadratics & cubics! | zero f^(4)(x) | `10` | `10` | `3.73e-14` | **PASS** |
| 3 | forward_diff error halves when h halves (O(h)) | first-order rate | `2.00669` | `2` | `6.69e-03` | **PASS** |
| 4 | backward_diff error halves when h halves (O(h)) | first-order rate | `1.99336` | `2` | `6.64e-03` | **PASS** |
| 5 | central_diff error drops by 4x when h halves (O(h^2)) | second-order rate | `4.00024` | `4` | `2.40e-04` | **PASS** |
| 6 | second_diff error drops by 4x when h halves (O(h^2)) | second-order rate | `3.99984` | `4` | `1.60e-04` | **PASS** |
| 7 | central_diff at h = 1e-5 reaches < 1e-10 error on exp(1) | sweet-spot accuracy | `2.71828` | `2.71828` | `5.86e-11` | **PASS** |
| 8 | discrete_derivative matches numpy.gradient on uniform grid | NumPy gradient | `5.55112e-16` | `0` | `5.55e-16` | **PASS** |
| 9 | central_diff raises ValueError when h == 0 | zero-step guard | `1` | `1` | `0.00e+00` | **PASS** |
| 10 | discrete_derivative raises ValueError on non-uniform grid | uniformity guard | `1` | `1` | `0.00e+00` | **PASS** |
| 11 | trapezoid_rule is exact on any linear function | degree 1 exactness | `15` | `15` | `0.00e+00` | **PASS** |
| 12 | simpson_rule is exact on any cubic polynomial with just n = 2 panels | degree 3 exactness | `9.33333` | `9.33333` | `1.78e-15` | **PASS** |
| 13 | trapezoid_rule error drops by 4x when panels double (O(h^2)) | second-order rate | `3.9998` | `4` | `1.95e-04` | **PASS** |
| 14 | simpson_rule error drops by 16x when panels double (O(h^4)) | fourth-order rate | `15.9777` | `16` | `2.23e-02` | **PASS** |
| 15 | trapezoid_table on pump_flow_rate.csv matches scipy.integrate.trapezoid | SciPy trapezoid | `878.741` | `878.741` | `0.00e+00` | **PASS** |
| 16 | simpson_table on pump_flow_rate.csv matches scipy.integrate.simpson | SciPy simpson | `881.413` | `881.413` | `0.00e+00` | **PASS** |
| 17 | trapezoid_table handles uneven time stamps exactly on linear data | irregular grid | `6` | `6` | `0.00e+00` | **PASS** |
| 18 | simpson_rule raises ValueError on odd number of panels | even-panel guard | `1` | `1` | `0.00e+00` | **PASS** |
| 19 | reversing integration limits [b, a] negates trapezoid_rule | signed integral | `-0.798544` | `-0.798544` | `2.22e-16` | **PASS** |
| 20 | simpson_rule on sin([0, pi]) with n = 32 reaches < 2e-6 error | exact 2.0 | `2` | `2` | `1.03e-06` | **PASS** |
| 21 | golden_section_min finds parabola vertex x* = 2.35 to sqrt(eps) limit | exact vertex | `2.35` | `2.35` | `1.05e-08` | **PASS** |
| 22 | golden_section_min minimum value f* = 1.5 | exact value | `1.5` | `1.5` | `0.00e+00` | **PASS** |
| 23 | golden_section_min shrinks bracket by exact factor tau = 0.618034 per step | golden ratio | `0.618034` | `0.618034` | `1.11e-16` | **PASS** |
| 24 | steam-pipe optimal insulation thickness matches SciPy minimize_scalar | SciPy bounded | `0.0726638` | `0.0726638` | `1.93e-09` | **PASS** |
| 25 | steam-pipe minimum annual cost matches SciPy minimize_scalar | SciPy bounded | `1163.42` | `1163.42` | `0.00e+00` | **PASS** |
| 26 | golden_section_min accepts reversed interval bounds (a > b) | symmetry | `0.0726638` | `0.0726638` | `0.00e+00` | **PASS** |
| 27 | critical wire insulation radius maximization equals k / h - r1 = 0.010 m | heat-transfer theory | `0.01` | `0.01` | `4.33e-10` | **PASS** |
| 28 | golden_section_min on degenerate zero-width [a, a] returns x_min = a | degenerate bracket | `1.25` | `1.25` | `0.00e+00` | **PASS** |
| 29 | golden_section_min raises ValueError when tol <= 0 | tolerance guard | `1` | `1` | `0.00e+00` | **PASS** |
| 30 | golden_section_min final bracket width <= tol | stopping guarantee | `1` | `1` | `0.00e+00` | **PASS** |

## Part V: Differential Equations (`30 / 30`)

| # | Check | Reference | Computed | Expected | `|Diff|` | Status |
|---:|---|---|---:|---:|---:|:-:|
| 1 | euler_solve Step 1 on cooling vessel matches hand 60.50 degC | by-hand trace | `60.5` | `60.5` | `0.00e+00` | **PASS** |
| 2 | euler_solve Step 2 on cooling vessel matches hand 43.175 degC | by-hand trace | `43.175` | `43.175` | `0.00e+00` | **PASS** |
| 3 | euler_solve global error halves when step count doubles (O(dt)) | first-order rate | `2.00288` | `2` | `2.88e-03` | **PASS** |
| 4 | euler_solve is exact on constant-rate ODE dy/dt = c | degree 1 exactness | `16` | `16` | `0.00e+00` | **PASS** |
| 5 | euler_solve preserves total mass y[0] + y[1] == 1 on coupled system | conservation | `2.22045e-16` | `0` | `2.22e-16` | **PASS** |
| 6 | coffee_cooling.csv matches exact Newton cooling curve | dataset check | `4.94425e-05` | `0` | `4.94e-05` | **PASS** |
| 7 | euler_solve blows up when k*dt = 2.25 > 2 stability threshold | stability barrier | `1` | `1` | `0.00e+00` | **PASS** |
| 8 | euler_solve raises ValueError when n_steps < 1 | step-count guard | `1` | `1` | `0.00e+00` | **PASS** |
| 9 | rk4_solve 1-step hand trace on dy/dt = -0.8 y equals 0.670400 | by-hand stages | `0.6704` | `0.6704` | `0.00e+00` | **PASS** |
| 10 | rk4_solve global error drops by 16x when step count doubles (O(dt^4)) | fourth-order rate | `16.682` | `16` | `6.82e-01` | **PASS** |
| 11 | rk4_solve integrates pure cubic rate dy/dt = 4 t^3 exactly (Simpson equivalence) | degree 3 rate | `16` | `16` | `3.55e-15` | **PASS** |
| 12 | rk4_solve 3-species batch kinetics matches scipy.integrate.solve_ivp | SciPy solve_ivp | `3.74973e-08` | `0` | `3.75e-08` | **PASS** |
| 13 | rk4_solve conserves total moles C_A + C_B + C_C == 1.0 to 1e-14 | mole balance | `5.55112e-16` | `0` | `5.55e-16` | **PASS** |
| 14 | rk4_solve harmonic oscillator returns to [1, 0] after one period 2*pi | exact [1, 0] | `5.09853e-08` | `0` | `5.10e-08` | **PASS** |
| 15 | rk4_solve backward integration from t=1 to t=0 recovers initial state | time reversal | `1` | `1` | `2.01e-10` | **PASS** |
| 16 | rk4_solve at 100 rate calls beats Euler at 100 rate calls by >10^4x | equal-cost efficiency | `1` | `1` | `0.00e+00` | **PASS** |
| 17 | tridiagonal_solve Thomas loop matches scipy.linalg.solve | SciPy solve | `0` | `0` | `0.00e+00` | **PASS** |
| 18 | pin_fin_bvp N = 2 insulated-tip temperature matches hand 305 / 4.7 | by-hand 2x2 | `64.8936` | `64.8936` | `2.84e-14` | **PASS** |
| 19 | pin_fin_bvp N = 2 prescribed-tip midpoint matches hand 65.0 degC | by-hand 1x1 | `65` | `65` | `0.00e+00` | **PASS** |
| 20 | pin_fin_bvp ghost-node error drops by 4x when N doubles (O(dx^2)) | second-order rate | `3.99954` | `4` | `4.62e-04` | **PASS** |
| 21 | pin_fin_bvp N = 64 matches scipy.integrate.solve_bvp within 1e-3 degC | SciPy solve_bvp | `0.000688172` | `0` | `6.88e-04` | **PASS** |
| 22 | pin_fin_bvp with m = 0 (zero convection) gives linear conduction line | Laplace limit | `1.42109e-14` | `0` | `1.42e-14` | **PASS** |
| 23 | pin_fin_bvp with T_base == T_ambient stays identically at T_ambient | thermal equilibrium | `1.3145e-13` | `0` | `1.31e-13` | **PASS** |
| 24 | heat_rod_ftcs 2-step quenched rod matches hand [0, 62.5, 87.5, 62.5, 0] | by-hand stencil | `0` | `0` | `0.00e+00` | **PASS** |
| 25 | heat_rod_ftcs at r = 0.30 matches exact Fourier sine decay within 0.05 degC | exact PDE mode | `0.01947` | `0` | `1.95e-02` | **PASS** |
| 26 | heat_rod_ftcs satisfies discrete maximum principle (0 <= T <= 100) when r <= 0.5 | positivity & max bound | `1` | `1` | `0.00e+00` | **PASS** |
| 27 | heat_rod_ftcs preserves spatial mirror symmetry T(x) == T(L - x) | reflection parity | `7.10543e-15` | `0` | `7.11e-15` | **PASS** |
| 28 | heat_rod_ftcs leaves steady linear profile T(x) = 100 - 80(x/L) invariant | steady-state exact | `0` | `0` | `0.00e+00` | **PASS** |
| 29 | heat_rod_ftcs detects explicit sawtooth blowup when Fourier r = 0.55 > 0.5 | von Neumann limit | `1` | `1` | `0.00e+00` | **PASS** |
| 30 | datasets.atlas() contains all 15 core sophomore methods across Parts I-V | curriculum completeness | `15` | `15` | `0.00e+00` | **PASS** |
