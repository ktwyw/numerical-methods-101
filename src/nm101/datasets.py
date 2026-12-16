"""Synthetic teaching datasets and the 15-method sophomore curriculum atlas for `numerical-methods-101`."""

from __future__ import annotations

from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"

INFO: dict[str, str] = {
    "thermocouple_calibration.csv": (
        "[SYNTHETIC TEACHING DATASET] Type-K thermocouple calibration voltages (mV) vs. bath temperature (degC) "
        "from 0 to 200 degC with realistic microvolt scatter (Lesson 06)."
    ),
    "steam_saturation_table.csv": (
        "[SYNTHETIC TEACHING DATASET] Coarse saturated-steam enthalpy table (temperature in degC, enthalpy h_g in kJ/kg) "
        "for table-lookup interpolation (Lesson 07)."
    ),
    "pump_flow_rate.csv": (
        "[SYNTHETIC TEACHING DATASET] Centrifugal pump startup volumetric flow rate (L/s) logged every 5 s over 60 s "
        "for discrete trapezoid and Simpson volume integration (Lesson 09)."
    ),
    "coffee_cooling.csv": (
        "[SYNTHETIC TEACHING DATASET] Stirred hot-water vessel cooling log (time in min, temperature in degC) "
        "for Newton's law of cooling verification (Lesson 11)."
    ),
}

METHODS_ATLAS: tuple[dict[str, object], ...] = (
    {
        "number": 1,
        "part": "I",
        "lesson": "00",
        "name": "Floating-Point Rounding & Safe Quadratic Formula",
        "idea": "Halve eps in a while loop until 1 + eps/2 == 1; rewrite -b + sqrt(b^2 - 4ac) using c / q to stop cancellation.",
        "nm101_fn": "errors.machine_eps_loop, errors.quadratic_roots_safe",
        "scipy_fn": "numpy.finfo(float).eps",
    },
    {
        "number": 2,
        "part": "I",
        "lesson": "01",
        "name": "Bisection Bracket Halving",
        "idea": "Check f(a)*f(b) < 0 and keep the half-interval where the sign still changes; error halves every step.",
        "nm101_fn": "roots.bisection",
        "scipy_fn": "scipy.optimize.bisect",
    },
    {
        "number": 3,
        "part": "I",
        "lesson": "02",
        "name": "Newton-Raphson & Secant Tangent Lines",
        "idea": "Follow the local tangent (or two-point chord) down to the x-axis; accurate digits roughly double per step.",
        "nm101_fn": "roots.newton, roots.secant",
        "scipy_fn": "scipy.optimize.root_scalar",
    },
    {
        "number": 4,
        "part": "II",
        "lesson": "03",
        "name": "Naive Gaussian Elimination & Back-Substitution",
        "idea": "Subtract multiples of row k to zero column entries below the diagonal, then solve upward from row n-1.",
        "nm101_fn": "linear.gaussian_elimination, linear.back_substitution",
        "scipy_fn": "scipy.linalg.solve",
    },
    {
        "number": 5,
        "part": "II",
        "lesson": "04",
        "name": "Partial Pivoting & Condition Number",
        "idea": "Swap the largest column entry onto the pivot before dividing, and check cond(A) to spot nearly parallel equations.",
        "nm101_fn": "linear.gaussian_elimination_pivoting, linear.condition_number_2",
        "scipy_fn": "scipy.linalg.solve, numpy.linalg.cond",
    },
    {
        "number": 6,
        "part": "II",
        "lesson": "05",
        "name": "Jacobi & Gauss-Seidel Relaxation",
        "idea": "Repeatedly update each unknown from its neighbors; Gauss-Seidel uses fresh values immediately and converges ~2x faster.",
        "nm101_fn": "linear.jacobi, linear.gauss_seidel, linear.sor",
        "scipy_fn": "scipy.sparse.linalg.spsolve / cg",
    },
    {
        "number": 7,
        "part": "III",
        "lesson": "06",
        "name": "Straight-Line & Quadratic Least Squares",
        "idea": "Minimize the sum of squared vertical residuals instead of forcing a wiggly curve through noisy measurements.",
        "nm101_fn": "fitting.linear_regression, fitting.polynomial_fit",
        "scipy_fn": "scipy.stats.linregress, scipy.optimize.curve_fit",
    },
    {
        "number": 8,
        "part": "III",
        "lesson": "07",
        "name": "Piecewise Linear & Natural Cubic Splines",
        "idea": "Join table entries with local linear segments or smooth C^2 cubics rather than one oscillating high-degree polynomial.",
        "nm101_fn": "fitting.piecewise_linear, fitting.natural_cubic_spline",
        "scipy_fn": "scipy.interpolate.CubicSpline",
    },
    {
        "number": 9,
        "part": "IV",
        "lesson": "08",
        "name": "Forward, Backward & Central Finite Differences",
        "idea": "Centering (f(x+h) - f(x-h))/(2h) cancels first-order Taylor error to O(h^2), until tiny h amplifies rounding noise.",
        "nm101_fn": "calculus.forward_diff, calculus.central_diff, calculus.second_diff",
        "scipy_fn": "numpy.gradient",
    },
    {
        "number": 10,
        "part": "IV",
        "lesson": "09",
        "name": "Composite Trapezoidal & Simpson's 1/3 Integration",
        "idea": "Approximate area under a curve with straight-top trapezoids O(h^2) or three-point parabolas O(h^4).",
        "nm101_fn": "calculus.trapezoid_rule, calculus.simpson_rule",
        "scipy_fn": "scipy.integrate.trapezoid, simpson, quad",
    },
    {
        "number": 11,
        "part": "IV",
        "lesson": "10",
        "name": "Golden-Section 1D Minimization",
        "idea": "Place interior probes at the golden ratio 0.618 so every step shrinks the bracket by 38.2% with just one new evaluation.",
        "nm101_fn": "calculus.golden_section_min",
        "scipy_fn": "scipy.optimize.minimize_scalar",
    },
    {
        "number": 12,
        "part": "V",
        "lesson": "11",
        "name": "Forward Euler Time-Stepping",
        "idea": "Step along the current slope y_{k+1} = y_k + dt * f(t_k, y_k); global error shrinks linearly as O(dt).",
        "nm101_fn": "odes.euler_solve, odes.heun_solve",
        "scipy_fn": "scipy.integrate.solve_ivp",
    },
    {
        "number": 13,
        "part": "V",
        "lesson": "12",
        "name": "Classical Fourth-Order Runge-Kutta (RK4)",
        "idea": "Sample start, two midpoint, and end slopes with weights (1, 2, 2, 1)/6 so global error drops by 16x whenever dt halves.",
        "nm101_fn": "odes.rk4_solve",
        "scipy_fn": "scipy.integrate.solve_ivp(..., method='RK45')",
    },
    {
        "number": 14,
        "part": "V",
        "lesson": "13",
        "name": "1D Finite-Difference Boundary-Value Solver",
        "idea": "Replace d^2 T / dx^2 at interior grid nodes with central differences to get a fast O(n) tridiagonal linear system.",
        "nm101_fn": "odes.pin_fin_bvp, odes.tridiagonal_solve",
        "scipy_fn": "scipy.integrate.solve_bvp",
    },
    {
        "number": 15,
        "part": "V",
        "lesson": "14",
        "name": "Explicit 1D Heat Conduction (FTCS) & Stability Limit",
        "idea": "March rod temperatures explicitly in time; smooth when Fourier number r = alpha*dt/dx^2 <= 0.5, unstable sawtooth above 0.5.",
        "nm101_fn": "odes.heat_rod_ftcs",
        "scipy_fn": "engnumeric.pde.heat_1d (Crank-Nicolson)",
    },
)


def atlas() -> tuple[dict[str, object], ...]:
    """Return the 15-entry tuple of core sophomore methods taught across Lessons 00-14.

    Examples
    --------
    >>> len(atlas()), atlas()[0]["lesson"], atlas()[-1]["lesson"]
    (15, '00', '14')
    """
    return METHODS_ATLAS


def available() -> list[str]:
    """List bundled synthetic teaching CSV filenames.

    Examples
    --------
    >>> len(available()), "coffee_cooling.csv" in available()
    (4, True)
    """
    return sorted(INFO.keys())


def describe() -> dict[str, str]:
    """Return `{filename: description}` for all bundled synthetic teaching datasets.

    Examples
    --------
    >>> all("[SYNTHETIC TEACHING DATASET]" in v for v in describe().values())
    True
    """
    return dict(INFO)


def path(name: str) -> Path:
    """Return the filesystem path of a bundled teaching CSV file.

    Examples
    --------
    >>> path("pump_flow_rate.csv").is_file()
    True
    """
    p = DATA_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"Unknown dataset {name!r}; available: {available()}")
    return p


def load(name: str) -> dict[str, object]:
    """Load a bundled CSV dataset using pure Python/NumPy without requiring pandas.

    Examples
    --------
    >>> d = load("coffee_cooling.csv")
    >>> d["columns"], d["data"].shape
    (('time_min', 'temp_C'), (11, 2))
    """
    csv_path = path(name)
    header_comments: list[str] = []
    columns: list[str] = []
    rows: list[list[float]] = []
    for raw in csv_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            header_comments.append(line.lstrip("# ").strip())
            continue
        if not columns:
            columns = [c.strip() for c in line.split(",")]
        else:
            rows.append([float(v.strip()) for v in line.split(",")])
    data = np.asarray(rows, dtype=float)
    out: dict[str, object] = {
        "name": name,
        "header": " ".join(header_comments),
        "columns": tuple(columns),
        "data": data,
    }
    for j, col in enumerate(columns):
        out[col] = data[:, j]
    return out
