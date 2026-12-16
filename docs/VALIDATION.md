# Stratified Validation Report (`200 / 200` Automated Checks)

Generated deterministically by `python docs/validate.py --strict` (`200 / 200` checks passing).
Every plain-loop implementation in `src/nm101/` is verified against closed-form analytical solutions,
by-hand walkthrough values, asymptotic grid-halving error ratios, invariance laws, edge-case guards, and `scipy` reference routines.

## Summary by Course Part

| Course Part | Lessons Covered | Checks Passed | Representative Verifications |
|---|---|---:|---|
| **Part I: Numbers, Errors & Root-Finding** | Lessons 00–02 | `40 / 40` | IEEE 754 `2^-52` halving loop, Vieta cancellation-safe quadratic, Bisection step bound, Newton & Secant vs. `scipy.optimize` |
| **Part II: Small Linear Systems** | Lessons 03–05 | `40 / 40` | 3-tank & Kirchhoff exact rationals, Forsythe-Moler `1e-18` pivot rescue, $37^\circ$ rotation invariance, Jacobi, Gauss-Seidel & SOR |
| **Part III: Curve Fitting & Interpolation** | Lessons 06–07 | `40 / 40` | Centered regression on `1e8`-shifted data, `linregress` parity, steam-table lookup, `CubicSpline` $C^2$ continuity & $\mathcal{O}(h^4)$ rate |
| **Part IV: Numerical Calculus & 1D Optimization** | Lessons 08–10 | `40 / 40` | $\mathcal{O}(h)$ vs. $\mathcal{O}(h^2)$ differences, `observed_order`, Romberg/Simpson $\mathcal{O}(h^4)$, golden-ratio `0.618` shrinkage |
| **Part V: Differential Equations** | Lessons 11–14 | `40 / 40` | Euler $\mathcal{O}(\Delta t)$, Heun $\mathcal{O}(\Delta t^2)$ & `RK4` $\mathcal{O}(\Delta t^4)$, Thomas pin-fin BVP vs. `solve_bvp`, FTCS $r = 0.5$ & $r = 1/6$ |
| **Total** | **All 15 Lessons (`00`–`14`)** | **`200 / 200`** | **Verified on Linux, Windows, and macOS (Python 3.10–3.13)** |

## Part I: Numbers, Errors & Root-Finding (`40 / 40`)

| # | Check | Reference | Computed | Expected | `|Diff|` | Status |
|---:|---|---|---:|---:|---:|:-:|
| 1 | machine_eps_loop equals 2^-52 (numpy.finfo(float).eps) | IEEE 754 binary64 | `2.22045e-16` | `2.22045e-16` | `0.00e+00` | **PASS** |
| 2 | 1.0 + machine_eps_loop() > 1.0 | definition of eps | `1` | `1` | `0.00e+00` | **PASS** |
| 3 | 1.0 + machine_eps_loop() / 2.0 == 1.0 | round-to-even tie | `1` | `1` | `0.00e+00` | **PASS** |
| 4 | round_sig(3.14159265, 4) == 3.142 | 4 significant figures | `3.142` | `3.142` | `0.00e+00` | **PASS** |
| 5 | round_sig(0.0045678, 3) == 0.00457 | leading zeros ignored | `0.00457` | `0.00457` | `0.00e+00` | **PASS** |
| 6 | round_sig(0.0, 4) == 0.0 and sign symmetry round_sig(-x) == -round_sig(x) | zero and sign parity | `0` | `0` | `0.00e+00` | **PASS** |
| 7 | absolute_error(9.8, 10.0) == 0.2 | exact formula | `0.2` | `0.2` | `7.22e-16` | **PASS** |
| 8 | percent_error(9.8, 10.0) == 2.0% | exact formula | `2` | `2` | `7.33e-15` | **PASS** |
| 9 | relative_error raises ValueError when exact == 0 | zero-divisor guard | `1` | `1` | `0.00e+00` | **PASS** |
| 10 | taylor_exp(0.0, 5) equals exact 1.0 | zero-argument limit | `1` | `1` | `0.00e+00` | **PASS** |
| 11 | taylor_exp(1.5, 25) matches math.exp(1.5) | math.exp | `4.48169` | `4.48169` | `1.78e-15` | **PASS** |
| 12 | reciprocal 1/taylor_exp(12, 55) beats alternating taylor_exp(-12, 55) | cancellation test | `6.14421e-06` | `6.14421e-06` | `2.54e-21` | **PASS** |
| 13 | quadratic_roots_safe Vieta product r1 * r2 == c / a at b = 1e8 | Vieta identity | `1` | `1` | `0.00e+00` | **PASS** |
| 14 | quadratic_roots_safe degenerates cleanly when a = 0 | linear limit -c/b | `2.5` | `2.5` | `0.00e+00` | **PASS** |
| 15 | bisection spherical tank depth matches scipy.optimize.bisect | SciPy bisect | `1.20349` | `1.20349` | `3.41e-12` | **PASS** |
| 16 | bisection iteration count equals ceil(log2((b - a) / tol)) | exact halving count | `39` | `39` | `0.00e+00` | **PASS** |
| 17 | bisection returns exact left endpoint when f(a) == 0 | endpoint root | `2` | `2` | `0.00e+00` | **PASS** |
| 18 | bisection returns exact right endpoint when f(b) == 0 | endpoint root | `5` | `5` | `0.00e+00` | **PASS** |
| 19 | bisection accepts reversed bracket order (a > b) | symmetry | `1.20349` | `1.20349` | `0.00e+00` | **PASS** |
| 20 | bisection solves x^3 - 0.125 = 0 to 0.5 | cubic root | `0.5` | `0.5` | `0.00e+00` | **PASS** |
| 21 | bisection shift invariance on tank_f(h - 10.0) | translation invariance | `1.20349` | `1.20349` | `0.00e+00` | **PASS** |
| 22 | bisection 75%-full R=2 m tank depth equals 4 - h_25% symmetry | sphere cap symmetry | `4` | `4` | `0.00e+00` | **PASS** |
| 23 | bisection raises ValueError when f(a)*f(b) > 0 | bracket guard | `1` | `1` | `0.00e+00` | **PASS** |
| 24 | bisection raises ValueError when tol <= 0 | tolerance guard | `1` | `1` | `0.00e+00` | **PASS** |
| 25 | bisection solves Colebrook turbulent pipe friction | SciPy bisect | `0.0221745` | `0.0221745` | `1.57e-12` | **PASS** |
| 26 | bisection final bracket half-width <= tol | error guarantee | `1` | `1` | `0.00e+00` | **PASS** |
| 27 | bisection converges on steep cubic x^3 - 2x - 5 = 0 | Wallis cubic | `2.09455` | `2.09455` | `2.14e-13` | **PASS** |
| 28 | Newton reaches sqrt(2) to 1e-15 in <= 6 steps | math.sqrt(2) | `1.41421` | `1.41421` | `2.22e-16` | **PASS** |
| 29 | Newton step 1 and 2 on sqrt(2) match Babylonian 17/12 and 577/408 | rational hand trace | `0` | `0` | `0.00e+00` | **PASS** |
| 30 | Newton step count on sqrt(2) from 1.5 is <= 6 | quadratic speed | `1` | `1` | `0.00e+00` | **PASS** |
| 31 | Newton CO2 van der Waals molar volume matches SciPy root_scalar | SciPy newton | `0.000321755` | `0.000321755` | `5.01e-17` | **PASS** |
| 32 | Secant CO2 van der Waals molar volume matches Newton without derivative | Newton parity | `0.000321755` | `0.000321755` | `5.01e-17` | **PASS** |
| 33 | Secant Colebrook friction factor converges in <= 8 steps | superlinear speed | `1` | `1` | `0.00e+00` | **PASS** |
| 34 | Secant Colebrook friction factor matches SciPy brentq | SciPy brentq | `0.0221745` | `0.0221745` | `4.16e-16` | **PASS** |
| 35 | Newton raises ZeroDivisionError when f'(x0) == 0 | zero-slope guard | `1` | `1` | `0.00e+00` | **PASS** |
| 36 | Secant raises ZeroDivisionError on horizontal initial chord | chord guard | `1` | `1` | `0.00e+00` | **PASS** |
| 37 | Secant raises ValueError when initial guesses x0 and x1 are equal | distinct-guess guard | `1` | `1` | `0.00e+00` | **PASS** |
| 38 | Newton reports converged=False on trapped 0 <-> 1 2-cycle | cycle detection | `1` | `1` | `0.00e+00` | **PASS** |
| 39 | Newton solves Kepler's eccentric anomaly E - e sin(E) = M | residual == 0 | `0` | `0` | `0.00e+00` | **PASS** |
| 40 | Newton invariant under nonzero equation rescaling 1e7 * f(x) = 0 | equation scaling | `1.44225` | `1.44225` | `0.00e+00` | **PASS** |

## Part II: Small Linear Systems (`40 / 40`)

| # | Check | Reference | Computed | Expected | `|Diff|` | Status |
|---:|---|---|---:|---:|---:|:-:|
| 1 | back_substitution solves 3x3 upper-triangular system exactly | hand [11/6, 7/3, 3] | `0` | `0` | `0.00e+00` | **PASS** |
| 2 | back_substitution handles 1x1 scalar system [[4.0]] x = [10.0] | 1x1 limit | `2.5` | `2.5` | `0.00e+00` | **PASS** |
| 3 | back_substitution raises ValueError on non-square matrix | shape guard | `1` | `1` | `0.00e+00` | **PASS** |
| 4 | gaussian_elimination 3-tank mass balance matches exact hand fractions | [6.59375, 6.375, 8.6875] | `0` | `0` | `0.00e+00` | **PASS** |
| 5 | gaussian_elimination matches scipy.linalg.solve | SciPy solve | `0` | `0` | `0.00e+00` | **PASS** |
| 6 | 3-tank residual norm max\|A c - b\| is at machine zero | conservation check | `0` | `0` | `0.00e+00` | **PASS** |
| 7 | gaussian_elimination solves 10x10 diagonally dominant system | SciPy solve | `1.38778e-17` | `0` | `1.39e-17` | **PASS** |
| 8 | gaussian_elimination satisfies scale invariance (1e6 * b -> 1e6 * x) | linearity | `0` | `0` | `0.00e+00` | **PASS** |
| 9 | naive gaussian_elimination raises ZeroDivisionError on zero diagonal pivot | zero-pivot guard | `1` | `1` | `0.00e+00` | **PASS** |
| 10 | gaussian_elimination on identity matrix returns b unchanged | I x = b | `0` | `0` | `0.00e+00` | **PASS** |
| 11 | 3-loop Kirchhoff circuit matches [372/137, 108/137, -32/137] | exact rational | `4.44089e-16` | `0` | `4.44e-16` | **PASS** |
| 12 | gaussian_elimination does not mutate caller's input A or b | immutability | `1` | `1` | `0.00e+00` | **PASS** |
| 13 | gaussian_elimination_pivoting solves zero-top-pivot 3x3 system | exact [23/17, 43/17, 50/17] | `0` | `0` | `0.00e+00` | **PASS** |
| 14 | gaussian_elimination_pivoting invariant under row permutations of (A, b) | row-order invariance | `0` | `0` | `0.00e+00` | **PASS** |
| 15 | partial pivoting recovers x1 = 1.0 on Forsythe-Moler 1e-18 pivot | Forsythe & Moler 1967 | `1` | `1` | `0.00e+00` | **PASS** |
| 16 | naive elimination without pivoting gives x1 = 0.0 on 1e-18 pivot | known failure mode | `0` | `0` | `0.00e+00` | **PASS** |
| 17 | gaussian_elimination_pivoting matches SciPy on 25x25 random matrix | SciPy solve | `2.84217e-14` | `0` | `2.84e-14` | **PASS** |
| 18 | gaussian_elimination_pivoting raises ValueError on singular matrix | singularity guard | `1` | `1` | `0.00e+00` | **PASS** |
| 19 | condition_number_2(I) == 1.0 | orthogonal minimum | `1` | `1` | `0.00e+00` | **PASS** |
| 20 | 2D rotation matrix has condition_number_2 == 1.0 | isometry | `1` | `1` | `0.00e+00` | **PASS** |
| 21 | condition_number_2 invariant under nonzero scalar multiplication c * A | homogeneity | `1.84893` | `1.84893` | `1.11e-15` | **PASS** |
| 22 | condition_number_2 matches numpy.linalg.cond | NumPy SVD | `1.84893` | `1.84893` | `0.00e+00` | **PASS** |
| 23 | condition_number_2 returns inf on singular matrix | rank-deficient | `1` | `1` | `0.00e+00` | **PASS** |
| 24 | rotated system (R A) x = R b gives identical solution x | frame invariance | `2.22045e-16` | `0` | `2.22e-16` | **PASS** |
| 25 | is_strictly_diagonally_dominant True on [5, -1; -1, 5] | row dominance | `1` | `1` | `0.00e+00` | **PASS** |
| 26 | is_strictly_diagonally_dominant False on [1, 3; 4, 1] | non-dominant | `1` | `1` | `0.00e+00` | **PASS** |
| 27 | Jacobi converges on 5-node heated copper bar to SciPy reference | SciPy solve | `3.07665e-11` | `0` | `3.08e-11` | **PASS** |
| 28 | Gauss-Seidel converges on 5-node heated copper bar to SciPy reference | SciPy solve | `2.68585e-11` | `0` | `2.69e-11` | **PASS** |
| 29 | Gauss-Seidel takes fewer than 60% of Jacobi sweeps on 1D bar | rho_GS = rho_J^2 | `1` | `1` | `0.00e+00` | **PASS** |
| 30 | SOR at optimal omega = 4/3 converges on 5-node copper bar to SciPy reference | Young 1954 SOR | `2.04636e-12` | `0` | `2.05e-12` | **PASS** |
| 31 | SOR(omega = 1.0) reproduces Gauss-Seidel iterates and sweep count identically | omega=1 limit | `0` | `0` | `0.00e+00` | **PASS** |
| 32 | SOR(omega = 4/3) cuts 5-node copper bar sweeps by >2x below Gauss-Seidel | SOR acceleration | `1` | `1` | `0.00e+00` | **PASS** |
| 33 | SOR raises ValueError when omega >= 2 or omega <= 0 | Kahan omega bound | `1` | `1` | `0.00e+00` | **PASS** |
| 34 | Jacobi Sweep 1 matches hand calculation [1.8, 0.8, 1.2] | by-hand trace | `0` | `0` | `0.00e+00` | **PASS** |
| 35 | Gauss-Seidel Sweep 1 matches hand calculation [1.8, 1.16, 1.432] | by-hand trace | `0` | `0` | `0.00e+00` | **PASS** |
| 36 | Gauss-Seidel converges to same answer from nonzero initial guess x0 | uniqueness | `1.02718e-12` | `0` | `1.03e-12` | **PASS** |
| 37 | Jacobi converges in 1 sweep on purely diagonal system | diagonal limit | `1` | `1` | `0.00e+00` | **PASS** |
| 38 | non-dominant row ordering diverges (converged == False) | known failure mode | `1` | `1` | `0.00e+00` | **PASS** |
| 39 | Jacobi raises ZeroDivisionError when diagonal entry is zero | zero-diagonal guard | `1` | `1` | `0.00e+00` | **PASS** |
| 40 | Gauss-Seidel raises ValueError when initial guess x0 has wrong length | x0 shape guard | `1` | `1` | `0.00e+00` | **PASS** |

## Part III: Curve Fitting & Interpolation (`40 / 40`)

| # | Check | Reference | Computed | Expected | `|Diff|` | Status |
|---:|---|---|---:|---:|---:|:-:|
| 1 | linear_regression 3-point slope matches hand 0.0405 | by-hand sum | `0.0405` | `0.0405` | `6.94e-18` | **PASS** |
| 2 | linear_regression 3-point intercept matches hand 0.05 | by-hand sum | `0.05` | `0.05` | `1.80e-16` | **PASS** |
| 3 | thermocouple linear slope matches scipy.stats.linregress | SciPy linregress | `0.0412186` | `0.0412186` | `6.94e-18` | **PASS** |
| 4 | thermocouple linear intercept matches scipy.stats.linregress | SciPy linregress | `-0.0404273` | `-0.0404273` | `8.88e-16` | **PASS** |
| 5 | thermocouple R^2 matches linregress.rvalue**2 | SciPy linregress | `0.999863` | `0.999863` | `1.11e-16` | **PASS** |
| 6 | sum of linear least-squares residuals equals zero | normal-equation identity | `-1.283e-14` | `0` | `1.28e-14` | **PASS** |
| 7 | linear least-squares residuals are orthogonal to regressor x | orthogonality x . r == 0 | `-1.0747e-12` | `0` | `1.07e-12` | **PASS** |
| 8 | fitted line passes through centroid (x_mean, y_mean) | centroid theorem | `4.08144` | `4.08144` | `0.00e+00` | **PASS** |
| 9 | centered linear_regression preserves exact slope 3.0 on 1e8-shifted x | cancellation immunity | `3` | `3` | `0.00e+00` | **PASS** |
| 10 | linear_regression on horizontal constant data y == 5 gives slope 0 and R^2 == 1 | constant-y limit | `0` | `0` | `0.00e+00` | **PASS** |
| 11 | polynomial_fit(degree=2) recovers exact quadratic [1.5, -0.8, 2.25] | exact polynomial | `8.88178e-16` | `0` | `8.88e-16` | **PASS** |
| 12 | polynomial_fit R^2 == 1.0 on noise-free quadratic | exact fit | `1` | `1` | `0.00e+00` | **PASS** |
| 13 | polynomial_fit(degree=0) equals sample mean of y | degree-0 mean | `6` | `6` | `0.00e+00` | **PASS** |
| 14 | polynomial_fit(degree=1) agrees with linear_regression | consistency | `1.54737e-15` | `0` | `1.55e-15` | **PASS** |
| 15 | polynomial_fit residuals sum to zero whenever degree >= 0 | intercept orthogonality | `-1.95052e-14` | `0` | `1.95e-14` | **PASS** |
| 16 | evaluate_polynomial Horner loop matches numpy.polyval on scalar and vector | Horner rule | `4.2406` | `4.2406` | `0.00e+00` | **PASS** |
| 17 | r_squared returns 1.0 when y_pred == y_true | identity | `1` | `1` | `0.00e+00` | **PASS** |
| 18 | linear_regression raises ValueError when all x values are identical | zero-variance guard | `1` | `1` | `0.00e+00` | **PASS** |
| 19 | linear_regression rejects NaN / Inf inputs cleanly | finite-data guard | `1` | `1` | `0.00e+00` | **PASS** |
| 20 | quadratic thermocouple fit reduces residual SSE below straight-line SSE | nested model SSE | `1` | `1` | `0.00e+00` | **PASS** |
| 21 | piecewise_linear reproduces every table knot exactly | knot interpolation | `0` | `0` | `0.00e+00` | **PASS** |
| 22 | piecewise_linear steam lookup at 152 degC matches hand 2718.869 | by-hand chord | `2718.87` | `2718.87` | `1.00e-03` | **PASS** |
| 23 | piecewise_linear reproduces any global straight line everywhere | linear precision | `15.9` | `15.9` | `0.00e+00` | **PASS** |
| 24 | piecewise_linear never overshoots monotone step data [0, 0, 1, 1] | monotonicity | `1` | `1` | `0.00e+00` | **PASS** |
| 25 | natural_cubic_spline 3-knot hand check at x = 0.5 equals 11/16 | by-hand M1 = -3 | `0.6875` | `0.6875` | `0.00e+00` | **PASS** |
| 26 | natural_cubic_spline preserves mirror symmetry on symmetric data | even symmetry | `0.503562` | `0.503563` | `2.22e-16` | **PASS** |
| 27 | natural_cubic_spline reproduces every steam-table knot | knot interpolation | `0` | `0` | `0.00e+00` | **PASS** |
| 28 | natural_cubic_spline matches scipy.interpolate.CubicSpline(bc_type='natural') | SciPy CubicSpline | `9.09495e-13` | `0` | `9.09e-13` | **PASS** |
| 29 | natural_cubic_spline matches SciPy CubicSpline on non-uniform knot spacing | non-uniform knots | `3.33067e-16` | `0` | `3.33e-16` | **PASS** |
| 30 | natural_cubic_spline reproduces any straight line exactly (M_i == 0) | linear precision | `8.6` | `8.6` | `0.00e+00` | **PASS** |
| 31 | natural_cubic_spline with 2 knots falls back cleanly to linear segment | 2-knot edge case | `4` | `4` | `0.00e+00` | **PASS** |
| 32 | piecewise_linear raises ValueError on out-of-domain extrapolation | domain guard | `1` | `1` | `0.00e+00` | **PASS** |
| 33 | natural_cubic_spline raises ValueError when x_knots are not increasing | monotonicity guard | `1` | `1` | `0.00e+00` | **PASS** |
| 34 | cubic spline error on 11-point Runge curve is >20x smaller than degree-10 polynomial | Runge phenomenon | `1` | `1` | `0.00e+00` | **PASS** |
| 35 | piecewise_linear error drops by 4x when panel width halves (O(h^2)) | second-order rate | `3.98709` | `4` | `1.29e-02` | **PASS** |
| 36 | natural_cubic_spline error on sin([0, pi]) drops by 16x per halving (O(h^4)) | fourth-order rate | `16.0956` | `16` | `9.56e-02` | **PASS** |
| 37 | natural_cubic_spline slope is continuous across interior knot T = 130 degC | C^1 continuity | `1.09425` | `1.09425` | `4.55e-08` | **PASS** |
| 38 | natural_cubic_spline second derivative is continuous across T = 130 degC | C^2 continuity | `-0.00725959` | `-0.00725959` | `0.00e+00` | **PASS** |
| 39 | natural_cubic_spline has zero curvature S''(x_0) -> 0 at natural endpoint | natural BC | `-0.00032` | `0` | `3.20e-04` | **PASS** |
| 40 | natural_cubic_spline scalar query returns a Python float | return type | `1` | `1` | `0.00e+00` | **PASS** |

## Part IV: Numerical Calculus & 1D Optimization (`40 / 40`)

| # | Check | Reference | Computed | Expected | `|Diff|` | Status |
|---:|---|---|---:|---:|---:|:-:|
| 1 | central_diff is exact on any quadratic polynomial | zero f'''(x) | `5.2` | `5.2` | `0.00e+00` | **PASS** |
| 2 | second_diff is exact on any cubic polynomial (zero fourth derivative) | zero f^(4)(x) | `10` | `10` | `3.73e-14` | **PASS** |
| 3 | average of forward_diff and backward_diff equals central_diff | algebraic identity | `0.696416` | `0.696416` | `0.00e+00` | **PASS** |
| 4 | forward_diff error halves when h halves (O(h)) | first-order rate | `2.00669` | `2` | `6.69e-03` | **PASS** |
| 5 | backward_diff error halves when h halves (O(h)) | first-order rate | `1.99336` | `2` | `6.64e-03` | **PASS** |
| 6 | central_diff error drops by 4x when h halves (O(h^2)) | second-order rate | `4.00024` | `4` | `2.40e-04` | **PASS** |
| 7 | second_diff error drops by 4x when h halves (O(h^2)) | second-order rate | `3.99984` | `4` | `1.60e-04` | **PASS** |
| 8 | observed_order recovers p = 2.0 from central_diff halving errors | log2(e1/e2) | `2.00009` | `2` | `8.66e-05` | **PASS** |
| 9 | observed_order recovers p = 4.0 on decade refinement ratio 10 | log10(1e4) | `4` | `4` | `0.00e+00` | **PASS** |
| 10 | observed_order raises ValueError when either error is zero | zero-error guard | `1` | `1` | `0.00e+00` | **PASS** |
| 11 | central_diff at h = 1e-5 reaches < 1e-10 error on exp(1) | sweet-spot accuracy | `2.71828` | `2.71828` | `5.86e-11` | **PASS** |
| 12 | discrete_derivative matches numpy.gradient on uniform grid | NumPy gradient | `5.55112e-16` | `0` | `5.55e-16` | **PASS** |
| 13 | central_diff raises ValueError when h == 0 | zero-step guard | `1` | `1` | `0.00e+00` | **PASS** |
| 14 | discrete_derivative raises ValueError on non-uniform grid | uniformity guard | `1` | `1` | `0.00e+00` | **PASS** |
| 15 | trapezoid_rule is exact on any linear function | degree 1 exactness | `15` | `15` | `0.00e+00` | **PASS** |
| 16 | simpson_rule is exact on any cubic polynomial with just n = 2 panels | degree 3 exactness | `9.33333` | `9.33333` | `1.78e-15` | **PASS** |
| 17 | Richardson combination (4 T_{2n} - T_n)/3 equals Simpson S_{2n} identically | Romberg identity | `3.48169` | `3.48169` | `0.00e+00` | **PASS** |
| 18 | interval additivity: int_0^1 + int_1^3 equals int_0^3 for Simpson | additivity | `0.14112` | `0.14112` | `1.11e-16` | **PASS** |
| 19 | trapezoid_rule error drops by 4x when panels double (O(h^2)) | second-order rate | `3.9998` | `4` | `1.95e-04` | **PASS** |
| 20 | simpson_rule error drops by 16x when panels double (O(h^4)) | fourth-order rate | `15.9777` | `16` | `2.23e-02` | **PASS** |
| 21 | trapezoid_table on pump_flow_rate.csv matches scipy.integrate.trapezoid | SciPy trapezoid | `878.741` | `878.741` | `0.00e+00` | **PASS** |
| 22 | simpson_table on pump_flow_rate.csv matches scipy.integrate.simpson | SciPy simpson | `881.413` | `881.413` | `0.00e+00` | **PASS** |
| 23 | trapezoid_table handles uneven time stamps exactly on linear data | irregular grid | `6` | `6` | `0.00e+00` | **PASS** |
| 24 | simpson_rule raises ValueError on odd number of panels | even-panel guard | `1` | `1` | `0.00e+00` | **PASS** |
| 25 | simpson_table raises ValueError on even number of points (odd panels) | even-panel guard | `1` | `1` | `0.00e+00` | **PASS** |
| 26 | reversing integration limits [b, a] negates trapezoid_rule | signed integral | `-0.798544` | `-0.798544` | `2.22e-16` | **PASS** |
| 27 | simpson_rule on sin([0, pi]) with n = 32 reaches < 2e-6 error | exact 2.0 | `2` | `2` | `1.03e-06` | **PASS** |
| 28 | golden_section_min finds parabola vertex x* = 2.35 to sqrt(eps) limit | exact vertex | `2.35` | `2.35` | `1.05e-08` | **PASS** |
| 29 | golden_section_min minimum value f* = 1.5 | exact value | `1.5` | `1.5` | `0.00e+00` | **PASS** |
| 30 | golden_section_min shrinks bracket by exact factor tau = 0.618034 per step | golden ratio | `0.618034` | `0.618034` | `1.11e-16` | **PASS** |
| 31 | steam-pipe optimal insulation thickness matches SciPy minimize_scalar | SciPy bounded | `0.0726638` | `0.0726638` | `1.93e-09` | **PASS** |
| 32 | steam-pipe minimum annual cost matches SciPy minimize_scalar | SciPy bounded | `1163.42` | `1163.42` | `0.00e+00` | **PASS** |
| 33 | golden_section_min accepts reversed interval bounds (a > b) | symmetry | `0.0726638` | `0.0726638` | `0.00e+00` | **PASS** |
| 34 | golden_section_min minimizer invariant under positive affine scaling 5*f(x) + 100 | affine invariance | `0.0726638` | `0.0726638` | `0.00e+00` | **PASS** |
| 35 | golden_section_min finds nonsmooth V-shaped minimum \|x - 1.7\| without derivatives | nonsmooth unimodal | `1.7` | `1.7` | `1.29e-11` | **PASS** |
| 36 | golden_section_min converges to boundary minimum on monotone increasing function | boundary minimum | `2` | `2` | `3.29e-11` | **PASS** |
| 37 | critical wire insulation radius maximization equals k / h - r1 = 0.010 m | heat-transfer theory | `0.01` | `0.01` | `4.33e-10` | **PASS** |
| 38 | golden_section_min on degenerate zero-width [a, a] returns x_min = a | degenerate bracket | `1.25` | `1.25` | `0.00e+00` | **PASS** |
| 39 | golden_section_min raises ValueError when tol <= 0 | tolerance guard | `1` | `1` | `0.00e+00` | **PASS** |
| 40 | golden_section_min final bracket width <= tol | stopping guarantee | `1` | `1` | `0.00e+00` | **PASS** |

## Part V: Differential Equations (`40 / 40`)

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
| 9 | heun_solve 1-step predictor-corrector on dy/dt = -y equals 1 - h + h^2/2 = 0.82 | by-hand RK2 | `0.82` | `0.82` | `0.00e+00` | **PASS** |
| 10 | heun_solve global error drops by 4x when step count doubles (O(dt^2)) | second-order rate | `4.08731` | `4` | `8.73e-02` | **PASS** |
| 11 | heun_solve integrates linear rate dy/dt = 2 t + 1 exactly (trapezoid equivalence) | degree 2 exactness | `12` | `12` | `1.78e-15` | **PASS** |
| 12 | heun_solve preserves total mass on coupled vector ODE system | vector RK2 conservation | `4.44089e-16` | `0` | `4.44e-16` | **PASS** |
| 13 | rk4_solve 1-step hand trace on dy/dt = -0.8 y equals 0.670400 | by-hand stages | `0.6704` | `0.6704` | `0.00e+00` | **PASS** |
| 14 | rk4_solve global error drops by 16x when step count doubles (O(dt^4)) | fourth-order rate | `16.682` | `16` | `6.82e-01` | **PASS** |
| 15 | rk4_solve integrates pure cubic rate dy/dt = 4 t^3 exactly (Simpson equivalence) | degree 3 rate | `16` | `16` | `3.55e-15` | **PASS** |
| 16 | rk4_solve 3-species batch kinetics matches scipy.integrate.solve_ivp | SciPy solve_ivp | `3.74973e-08` | `0` | `3.75e-08` | **PASS** |
| 17 | rk4_solve conserves total moles C_A + C_B + C_C == 1.0 to 1e-14 | mole balance | `5.55112e-16` | `0` | `5.55e-16` | **PASS** |
| 18 | rk4_solve harmonic oscillator returns to [1, 0] after one period 2*pi | exact [1, 0] | `5.09853e-08` | `0` | `5.10e-08` | **PASS** |
| 19 | rk4_solve conserves mechanical energy x^2 + v^2 == 1 to 1e-9 over 2*pi | energy invariant | `2.6702e-09` | `0` | `2.67e-09` | **PASS** |
| 20 | rk4_solve backward integration from t=1 to t=0 recovers initial state | time reversal | `1` | `1` | `2.01e-10` | **PASS** |
| 21 | rk4_solve at 100 rate calls beats Euler at 100 rate calls by >10^4x | equal-cost efficiency | `1` | `1` | `0.00e+00` | **PASS** |
| 22 | tridiagonal_solve Thomas loop matches scipy.linalg.solve | SciPy solve | `0` | `0` | `0.00e+00` | **PASS** |
| 23 | tridiagonal_solve handles n = 1 scalar system cleanly | n=1 edge case | `3` | `3` | `0.00e+00` | **PASS** |
| 24 | pin_fin_bvp N = 2 insulated-tip temperature matches hand 305 / 4.7 | by-hand 2x2 | `64.8936` | `64.8936` | `2.84e-14` | **PASS** |
| 25 | pin_fin_bvp N = 2 prescribed-tip midpoint matches hand 65.0 degC | by-hand 1x1 | `65` | `65` | `0.00e+00` | **PASS** |
| 26 | pin_fin_bvp ghost-node error drops by 4x when N doubles (O(dx^2)) | second-order rate | `3.99954` | `4` | `4.62e-04` | **PASS** |
| 27 | pin_fin_bvp N = 64 matches scipy.integrate.solve_bvp within 1e-3 degC | SciPy solve_bvp | `0.000688172` | `0` | `6.88e-04` | **PASS** |
| 28 | pin_fin_bvp with m = 0 (zero convection) gives linear conduction line | Laplace limit | `1.42109e-14` | `0` | `1.42e-14` | **PASS** |
| 29 | pin_fin_bvp with m = 0 and insulated tip stays uniformly at T_base | adiabatic bar limit | `7.10543e-14` | `0` | `7.11e-14` | **PASS** |
| 30 | pin_fin_bvp with T_base == T_ambient stays identically at T_ambient | thermal equilibrium | `1.3145e-13` | `0` | `1.31e-13` | **PASS** |
| 31 | pin_fin_bvp raises ValueError when fin parameter m_param < 0 | parameter guard | `1` | `1` | `0.00e+00` | **PASS** |
| 32 | heat_rod_ftcs 2-step quenched rod matches hand [0, 62.5, 87.5, 62.5, 0] | by-hand stencil | `0` | `0` | `0.00e+00` | **PASS** |
| 33 | heat_rod_ftcs at r = 0.30 matches exact Fourier sine decay within 0.05 degC | exact PDE mode | `0.01947` | `0` | `1.95e-02` | **PASS** |
| 34 | heat_rod_ftcs at Crandall magic ratio r = 1/6 reaches < 2e-4 degC error on N_x=20 | O(dt^2 + dx^4) cancellation | `3.40406e-05` | `0` | `3.40e-05` | **PASS** |
| 35 | heat_rod_ftcs satisfies discrete maximum principle (0 <= T <= 100) when r <= 0.5 | positivity & max bound | `1` | `1` | `0.00e+00` | **PASS** |
| 36 | heat_rod_ftcs preserves spatial mirror symmetry T(x) == T(L - x) | reflection parity | `7.10543e-15` | `0` | `7.11e-15` | **PASS** |
| 37 | heat_rod_ftcs leaves steady linear profile T(x) = 100 - 80(x/L) invariant | steady-state exact | `0` | `0` | `0.00e+00` | **PASS** |
| 38 | heat_rod_ftcs detects explicit sawtooth blowup when Fourier r = 0.55 > 0.5 | von Neumann limit | `1` | `1` | `0.00e+00` | **PASS** |
| 39 | datasets.atlas() contains all 15 core sophomore methods across Parts I-V | curriculum completeness | `15` | `15` | `0.00e+00` | **PASS** |
| 40 | all 4 bundled teaching CSV datasets carry [SYNTHETIC TEACHING DATASET] provenance | data provenance | `1` | `1` | `0.00e+00` | **PASS** |
