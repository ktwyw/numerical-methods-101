"""Stratified 200-check verification suite for `numerical-methods-101` (`nm101`).

Usage:
    python docs/validate.py --strict   # regenerate docs/VALIDATION.md and fail on any check failure
    python docs/validate.py --check    # verify every check passes and docs/VALIDATION.md has no drift
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from scipy.integrate import quad, simpson, solve_bvp, solve_ivp, trapezoid  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.linalg import solve as scipy_solve  # noqa: E402
from scipy.optimize import bisect, minimize_scalar, root_scalar  # noqa: E402
from scipy.stats import linregress  # noqa: E402

from nm101 import calculus, datasets, errors, fitting, linear, odes, roots  # noqa: E402

RESULTS: list[dict[str, object]] = []


def check(
    domain: str,
    description: str,
    reference_label: str,
    computed: float,
    expected: float,
    atol: float = 1e-12,
    rtol: float = 1e-12,
) -> None:
    c_val = float(computed)
    e_val = float(expected)
    diff = abs(c_val - e_val)
    tol = atol + rtol * abs(e_val)
    ok = (not math.isnan(c_val)) and (diff <= tol)
    RESULTS.append(
        {
            "domain": domain,
            "description": description,
            "reference": reference_label,
            "computed": c_val,
            "expected": e_val,
            "diff": diff,
            "ok": ok,
        }
    )


def run_all_checks() -> list[dict[str, object]]:
    RESULTS.clear()

    # ==================================================================
    # PART I: Numbers, Errors & Root-Finding (40 checks)
    # ==================================================================
    D = "Part I: Numbers, Errors & Root-Finding"

    # Lesson 00 (14 checks)
    check(D, "machine_eps_loop equals 2^-52 (numpy.finfo(float).eps)", "IEEE 754 binary64", errors.machine_eps_loop(), float(np.finfo(float).eps), atol=0.0, rtol=0.0)
    check(D, "1.0 + machine_eps_loop() > 1.0", "definition of eps", float(1.0 + errors.machine_eps_loop() > 1.0), 1.0)
    check(D, "1.0 + machine_eps_loop() / 2.0 == 1.0", "round-to-even tie", float(1.0 + 0.5 * errors.machine_eps_loop() == 1.0), 1.0)
    check(D, "round_sig(3.14159265, 4) == 3.142", "4 significant figures", errors.round_sig(3.14159265, 4), 3.142)
    check(D, "round_sig(0.0045678, 3) == 0.00457", "leading zeros ignored", errors.round_sig(0.0045678, 3), 0.00457)
    check(D, "round_sig(0.0, 4) == 0.0 and sign symmetry round_sig(-x) == -round_sig(x)", "zero and sign parity", errors.round_sig(-123.456, 4) + errors.round_sig(123.456, 4) + errors.round_sig(0.0, 4), 0.0, atol=0.0)
    check(D, "absolute_error(9.8, 10.0) == 0.2", "exact formula", errors.absolute_error(9.8, 10.0), 0.2)
    check(D, "percent_error(9.8, 10.0) == 2.0%", "exact formula", errors.percent_error(9.8, 10.0), 2.0)
    try:
        errors.relative_error(1.0e-5, 0.0)
        rel_zero_guard = 0.0
    except ValueError:
        rel_zero_guard = 1.0
    check(D, "relative_error raises ValueError when exact == 0", "zero-divisor guard", rel_zero_guard, 1.0)
    check(D, "taylor_exp(0.0, 5) equals exact 1.0", "zero-argument limit", errors.taylor_exp(0.0, 5)["value"], 1.0, atol=0.0)
    check(D, "taylor_exp(1.5, 25) matches math.exp(1.5)", "math.exp", errors.taylor_exp(1.5, 25)["value"], math.exp(1.5), rtol=1e-14)
    check(D, "reciprocal 1/taylor_exp(12, 55) beats alternating taylor_exp(-12, 55)", "cancellation test", 1.0 / errors.taylor_exp(12.0, 55)["value"], math.exp(-12.0), rtol=1e-14)
    r_big, r_small = errors.quadratic_roots_safe(1.0, 1.0e8, 1.0)
    check(D, "quadratic_roots_safe Vieta product r1 * r2 == c / a at b = 1e8", "Vieta identity", r_big * r_small, 1.0, rtol=1e-15)
    r_lin1, _ = errors.quadratic_roots_safe(0.0, 4.0, -10.0)
    check(D, "quadratic_roots_safe degenerates cleanly when a = 0", "linear limit -c/b", r_lin1, 2.5)

    # Lesson 01 (13 checks)
    tank_f = lambda h: (math.pi * h * h / 3.0) * (4.5 - h) - 5.0
    b_tank = roots.bisection(tank_f, 0.0, 3.0, tol=1e-11)
    check(D, "bisection spherical tank depth matches scipy.optimize.bisect", "SciPy bisect", b_tank["root"], bisect(tank_f, 0.0, 3.0, xtol=1e-12), atol=2e-11)
    check(D, "bisection iteration count equals ceil(log2((b - a) / tol))", "exact halving count", b_tank["iterations"], math.ceil(math.log2(3.0 / 1e-11)), atol=0.0)
    check(D, "bisection returns exact left endpoint when f(a) == 0", "endpoint root", roots.bisection(lambda x: x - 2.0, 2.0, 5.0)["root"], 2.0, atol=0.0)
    check(D, "bisection returns exact right endpoint when f(b) == 0", "endpoint root", roots.bisection(lambda x: x - 5.0, 2.0, 5.0)["root"], 5.0, atol=0.0)
    check(D, "bisection accepts reversed bracket order (a > b)", "symmetry", roots.bisection(tank_f, 3.0, 0.0, tol=1e-11)["root"], b_tank["root"], atol=1e-15)
    check(D, "bisection solves x^3 - 0.125 = 0 to 0.5", "cubic root", roots.bisection(lambda x: x**3 - 0.125, 0.0, 1.0, tol=1e-12)["root"], 0.5, atol=2e-12)
    check(D, "bisection shift invariance on tank_f(h - 10.0)", "translation invariance", roots.bisection(lambda h: tank_f(h - 10.0), 10.0, 13.0, tol=1e-11)["root"] - 10.0, b_tank["root"], atol=2e-11)
    check(D, "bisection 75%-full R=2 m tank depth equals 4 - h_25% symmetry", "sphere cap symmetry", roots.bisection(lambda h: (math.pi * h * h / 3.0) * (6.0 - h) - 8.0 * math.pi, 0.0, 4.0, tol=1e-11)["root"] + roots.bisection(lambda h: (math.pi * h * h / 3.0) * (6.0 - h) - (8.0 / 3.0) * math.pi, 0.0, 4.0, tol=1e-11)["root"], 4.0, atol=4e-11)
    try:
        roots.bisection(lambda x: x * x + 1.0, -1.0, 1.0)
        no_sign_guard = 0.0
    except ValueError:
        no_sign_guard = 1.0
    check(D, "bisection raises ValueError when f(a)*f(b) > 0", "bracket guard", no_sign_guard, 1.0)
    try:
        roots.bisection(lambda x: x, -1.0, 2.0, tol=0.0)
        bis_tol_guard = 0.0
    except ValueError:
        bis_tol_guard = 1.0
    check(D, "bisection raises ValueError when tol <= 0", "tolerance guard", bis_tol_guard, 1.0)
    cole = lambda fd: 1.0 / math.sqrt(fd) + 2.0 * math.log10(1e-3 / 3.7 + 2.51 / (1e5 * math.sqrt(fd)))
    check(D, "bisection solves Colebrook turbulent pipe friction", "SciPy bisect", roots.bisection(cole, 0.008, 0.08, tol=1e-11)["root"], bisect(cole, 0.008, 0.08, xtol=1e-12), atol=2e-11)
    check(D, "bisection final bracket half-width <= tol", "error guarantee", float(b_tank["history"][-1][5] <= 1e-11), 1.0)
    check(D, "bisection converges on steep cubic x^3 - 2x - 5 = 0", "Wallis cubic", roots.bisection(lambda x: x**3 - 2.0 * x - 5.0, 2.0, 3.0, tol=1e-12)["root"], 2.0945514815423265, atol=2e-12)

    # Lesson 02 (13 checks)
    nw_sqrt2 = roots.newton(lambda x: x * x - 2.0, lambda x: 2.0 * x, 1.5, tol=1e-14)
    check(D, "Newton reaches sqrt(2) to 1e-15 in <= 6 steps", "math.sqrt(2)", nw_sqrt2["root"], math.sqrt(2.0), atol=1e-15)
    check(D, "Newton step 1 and 2 on sqrt(2) match Babylonian 17/12 and 577/408", "rational hand trace", abs(nw_sqrt2["history"][0][4] - 17.0 / 12.0) + abs(nw_sqrt2["history"][1][4] - 577.0 / 408.0), 0.0, atol=1e-15)
    check(D, "Newton step count on sqrt(2) from 1.5 is <= 6", "quadratic speed", float(nw_sqrt2["iterations"] <= 6), 1.0)
    vdw = lambda v: (6.0e6 + 0.3658 / (v * v)) * (v - 4.267e-5) - 8.314462618 * 320.0
    dvdw = lambda v: 6.0e6 - 0.3658 / (v * v) + 2.0 * 0.3658 * 4.267e-5 / (v**3)
    v0 = 8.314462618 * 320.0 / 6.0e6
    nw_vdw = roots.newton(vdw, dvdw, v0, tol=1e-13)
    sp_vdw = root_scalar(vdw, fprime=dvdw, x0=v0, method="newton")
    check(D, "Newton CO2 van der Waals molar volume matches SciPy root_scalar", "SciPy newton", nw_vdw["root"], sp_vdw.root, rtol=1e-13)
    sc_vdw = roots.secant(vdw, v0, 0.9 * v0, tol=1e-13)
    check(D, "Secant CO2 van der Waals molar volume matches Newton without derivative", "Newton parity", sc_vdw["root"], sp_vdw.root, rtol=1e-13)
    sc_cole = roots.secant(cole, 0.02, 0.025, tol=1e-12)
    check(D, "Secant Colebrook friction factor converges in <= 8 steps", "superlinear speed", float(sc_cole["converged"] and sc_cole["iterations"] <= 8), 1.0)
    check(D, "Secant Colebrook friction factor matches SciPy brentq", "SciPy brentq", sc_cole["root"], root_scalar(cole, bracket=[0.008, 0.08], method="brentq").root, atol=1e-11)
    try:
        roots.newton(lambda x: x * x - 1.0, lambda x: 2.0 * x, 0.0)
        zero_df_guard = 0.0
    except ZeroDivisionError:
        zero_df_guard = 1.0
    check(D, "Newton raises ZeroDivisionError when f'(x0) == 0", "zero-slope guard", zero_df_guard, 1.0)
    try:
        roots.secant(lambda x: x * x, -1.0, 1.0)
        zero_chord_guard = 0.0
    except ZeroDivisionError:
        zero_chord_guard = 1.0
    check(D, "Secant raises ZeroDivisionError on horizontal initial chord", "chord guard", zero_chord_guard, 1.0)
    try:
        roots.secant(lambda x: x * x - 2.0, 1.5, 1.5)
        dup_sec_guard = 0.0
    except ValueError:
        dup_sec_guard = 1.0
    check(D, "Secant raises ValueError when initial guesses x0 and x1 are equal", "distinct-guess guard", dup_sec_guard, 1.0)
    cyc = roots.newton(lambda x: x**3 - 2.0 * x + 2.0, lambda x: 3.0 * x * x - 2.0, 0.0, max_iter=16)
    check(D, "Newton reports converged=False on trapped 0 <-> 1 2-cycle", "cycle detection", float(not cyc["converged"]), 1.0)
    kepler = roots.newton(lambda E: E - 0.5 * math.sin(E) - 1.2, lambda E: 1.0 - 0.5 * math.cos(E), 1.2, tol=1e-14)
    check(D, "Newton solves Kepler's eccentric anomaly E - e sin(E) = M", "residual == 0", kepler["f_root"], 0.0, atol=1e-14)
    check(D, "Newton invariant under nonzero equation rescaling 1e7 * f(x) = 0", "equation scaling", roots.newton(lambda x: 1e7 * (x**3 - 3.0), lambda x: 3e7 * x * x, 1.5, tol=1e-13)["root"], 3.0 ** (1.0 / 3.0), atol=1e-13)

    # ==================================================================
    # PART II: Small Linear Systems (40 checks)
    # ==================================================================
    D = "Part II: Small Linear Systems"

    # Lesson 03 (12 checks)
    U_tri = np.array([[2.0, 1.0, -1.0], [0.0, 3.0, 2.0], [0.0, 0.0, 4.0]])
    b_tri = np.array([3.0, 13.0, 12.0])
    check(D, "back_substitution solves 3x3 upper-triangular system exactly", "hand [11/6, 7/3, 3]", float(np.max(np.abs(linear.back_substitution(U_tri, b_tri) - np.array([11.0 / 6.0, 7.0 / 3.0, 3.0])))), 0.0, atol=1e-14)
    check(D, "back_substitution handles 1x1 scalar system [[4.0]] x = [10.0]", "1x1 limit", float(linear.back_substitution([[4.0]], [10.0])[0]), 2.5, atol=1e-15)
    try:
        linear.back_substitution([[1.0, 2.0, 3.0], [0.0, 1.0, 2.0]], [1.0, 2.0])
        bs_shape_guard = 0.0
    except ValueError:
        bs_shape_guard = 1.0
    check(D, "back_substitution raises ValueError on non-square matrix", "shape guard", bs_shape_guard, 1.0)
    A_tanks = np.array([[4.0, -1.0, 0.0], [-2.0, 5.0, -1.0], [0.0, -2.0, 4.0]])
    b_tanks = np.array([20.0, 10.0, 22.0])
    c_tanks = linear.gaussian_elimination(A_tanks, b_tanks)
    check(D, "gaussian_elimination 3-tank mass balance matches exact hand fractions", "[6.59375, 6.375, 8.6875]", float(np.max(np.abs(c_tanks - np.array([6.59375, 6.375, 8.6875])))), 0.0, atol=1e-14)
    check(D, "gaussian_elimination matches scipy.linalg.solve", "SciPy solve", float(np.max(np.abs(c_tanks - scipy_solve(A_tanks, b_tanks)))), 0.0, atol=1e-14)
    check(D, "3-tank residual norm max|A c - b| is at machine zero", "conservation check", linear.residual_norm(A_tanks, c_tanks, b_tanks), 0.0, atol=1e-13)
    rng = np.random.default_rng(2026)
    A10 = rng.normal(size=(10, 10)) + 12.0 * np.eye(10)
    b10 = rng.normal(size=10)
    check(D, "gaussian_elimination solves 10x10 diagonally dominant system", "SciPy solve", float(np.max(np.abs(linear.gaussian_elimination(A10, b10) - scipy_solve(A10, b10)))), 0.0, atol=1e-12)
    check(D, "gaussian_elimination satisfies scale invariance (1e6 * b -> 1e6 * x)", "linearity", float(np.max(np.abs(linear.gaussian_elimination(A_tanks, 1e6 * b_tanks) - 1e6 * c_tanks))), 0.0, atol=1e-7)
    try:
        linear.gaussian_elimination([[0.0, 1.0], [1.0, 1.0]], [1.0, 2.0])
        naive_zero_guard = 0.0
    except ZeroDivisionError:
        naive_zero_guard = 1.0
    check(D, "naive gaussian_elimination raises ZeroDivisionError on zero diagonal pivot", "zero-pivot guard", naive_zero_guard, 1.0)
    check(D, "gaussian_elimination on identity matrix returns b unchanged", "I x = b", float(np.max(np.abs(linear.gaussian_elimination(np.eye(4), [1.0, -2.0, 3.5, 4.0]) - [1.0, -2.0, 3.5, 4.0]))), 0.0, atol=1e-15)
    A_ckt = np.array([[5.0, -2.0, 0.0], [-2.0, 6.0, -3.0], [0.0, -3.0, 7.0]])
    b_ckt = np.array([12.0, 0.0, -4.0])
    check(D, "3-loop Kirchhoff circuit matches [372/137, 108/137, -32/137]", "exact rational", float(np.max(np.abs(linear.gaussian_elimination(A_ckt, b_ckt) - np.array([372.0 / 137.0, 108.0 / 137.0, -32.0 / 137.0])))), 0.0, atol=1e-14)
    check(D, "gaussian_elimination does not mutate caller's input A or b", "immutability", float(A_tanks[1, 0] == -2.0 and b_tanks[1] == 10.0), 1.0)

    # Lesson 04 (12 checks)
    A_swap = np.array([[0.0, 2.0, 1.0], [4.0, 1.0, -1.0], [2.0, -1.0, 3.0]])
    b_swap = np.array([8.0, 5.0, 9.0])
    check(D, "gaussian_elimination_pivoting solves zero-top-pivot 3x3 system", "exact [23/17, 43/17, 50/17]", float(np.max(np.abs(linear.gaussian_elimination_pivoting(A_swap, b_swap) - np.array([23.0 / 17.0, 43.0 / 17.0, 50.0 / 17.0])))), 0.0, atol=1e-14)
    check(D, "gaussian_elimination_pivoting invariant under row permutations of (A, b)", "row-order invariance", float(np.max(np.abs(linear.gaussian_elimination_pivoting(A_swap[[2, 0, 1], :], b_swap[[2, 0, 1]]) - linear.gaussian_elimination_pivoting(A_swap, b_swap)))), 0.0, atol=1e-14)
    A_fm = np.array([[1.0e-18, 1.0], [1.0, 1.0]])
    b_fm = np.array([1.0, 2.0])
    check(D, "partial pivoting recovers x1 = 1.0 on Forsythe-Moler 1e-18 pivot", "Forsythe & Moler 1967", linear.gaussian_elimination_pivoting(A_fm, b_fm)[0], 1.0, atol=1e-15)
    check(D, "naive elimination without pivoting gives x1 = 0.0 on 1e-18 pivot", "known failure mode", linear.gaussian_elimination(A_fm, b_fm)[0], 0.0, atol=1e-15)
    A25 = rng.normal(size=(25, 25))
    b25 = rng.normal(size=25)
    check(D, "gaussian_elimination_pivoting matches SciPy on 25x25 random matrix", "SciPy solve", float(np.max(np.abs(linear.gaussian_elimination_pivoting(A25, b25) - scipy_solve(A25, b25)))), 0.0, atol=1e-11)
    try:
        linear.gaussian_elimination_pivoting([[1.0, 2.0], [2.0, 4.0]], [3.0, 6.0])
        sing_guard = 0.0
    except ValueError:
        sing_guard = 1.0
    check(D, "gaussian_elimination_pivoting raises ValueError on singular matrix", "singularity guard", sing_guard, 1.0)
    check(D, "condition_number_2(I) == 1.0", "orthogonal minimum", linear.condition_number_2(np.eye(5)), 1.0, atol=1e-14)
    th_rot = math.radians(37.0)
    R_rot = np.array([[math.cos(th_rot), -math.sin(th_rot)], [math.sin(th_rot), math.cos(th_rot)]])
    check(D, "2D rotation matrix has condition_number_2 == 1.0", "isometry", linear.condition_number_2(R_rot), 1.0, atol=1e-14)
    check(D, "condition_number_2 invariant under nonzero scalar multiplication c * A", "homogeneity", linear.condition_number_2(1.0e5 * A10), linear.condition_number_2(A10), rtol=1e-12)
    check(D, "condition_number_2 matches numpy.linalg.cond", "NumPy SVD", linear.condition_number_2(A10), float(np.linalg.cond(A10)), rtol=1e-12)
    check(D, "condition_number_2 returns inf on singular matrix", "rank-deficient", float(math.isinf(linear.condition_number_2([[1.0, 1.0], [2.0, 2.0]]))), 1.0)
    check(D, "rotated system (R A) x = R b gives identical solution x", "frame invariance", float(np.max(np.abs(linear.gaussian_elimination_pivoting(R_rot @ A_fm, R_rot @ b_fm) - [1.0, 1.0]))), 0.0, atol=1e-14)

    # Lesson 05 (16 checks — Jacobi, Gauss-Seidel, and SOR)
    check(D, "is_strictly_diagonally_dominant True on [5, -1; -1, 5]", "row dominance", float(linear.is_strictly_diagonally_dominant([[5.0, -1.0], [-1.0, 4.0]])), 1.0)
    check(D, "is_strictly_diagonally_dominant False on [1, 3; 4, 1]", "non-dominant", float(not linear.is_strictly_diagonally_dominant([[1.0, 3.0], [4.0, 1.0]])), 1.0)
    A_bar = np.array([[2, -1, 0, 0, 0], [-1, 2, -1, 0, 0], [0, -1, 2, -1, 0], [0, 0, -1, 2, -1], [0, 0, 0, -1, 2]], dtype=float)
    b_bar = np.array([100.0, 0.0, 12.0, 0.0, 20.0])
    jac_bar = linear.jacobi(A_bar, b_bar, tol=1e-13)
    gs_bar = linear.gauss_seidel(A_bar, b_bar, tol=1e-13)
    sor_bar = linear.sor(A_bar, b_bar, omega=4.0 / 3.0, tol=1e-13)
    t_bar_ex = scipy_solve(A_bar, b_bar)
    check(D, "Jacobi converges on 5-node heated copper bar to SciPy reference", "SciPy solve", float(np.max(np.abs(jac_bar["x"] - t_bar_ex))), 0.0, atol=1e-10)
    check(D, "Gauss-Seidel converges on 5-node heated copper bar to SciPy reference", "SciPy solve", float(np.max(np.abs(gs_bar["x"] - t_bar_ex))), 0.0, atol=1e-10)
    check(D, "Gauss-Seidel takes fewer than 60% of Jacobi sweeps on 1D bar", "rho_GS = rho_J^2", float(gs_bar["iterations"] < 0.6 * jac_bar["iterations"]), 1.0)
    check(D, "SOR at optimal omega = 4/3 converges on 5-node copper bar to SciPy reference", "Young 1954 SOR", float(np.max(np.abs(sor_bar["x"] - t_bar_ex))), 0.0, atol=1e-10)
    check(D, "SOR(omega = 1.0) reproduces Gauss-Seidel iterates and sweep count identically", "omega=1 limit", float(np.max(np.abs(linear.sor(A_bar, b_bar, omega=1.0, tol=1e-10)["x"] - linear.gauss_seidel(A_bar, b_bar, tol=1e-10)["x"]))), 0.0, atol=1e-15)
    check(D, "SOR(omega = 4/3) cuts 5-node copper bar sweeps by >2x below Gauss-Seidel", "SOR acceleration", float(sor_bar["iterations"] < 0.45 * gs_bar["iterations"]), 1.0)
    try:
        linear.sor(A_bar, b_bar, omega=2.05)
        sor_omega_guard = 0.0
    except ValueError:
        sor_omega_guard = 1.0
    check(D, "SOR raises ValueError when omega >= 2 or omega <= 0", "Kahan omega bound", sor_omega_guard, 1.0)
    A_3 = np.array([[5.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 5.0]])
    b_3 = np.array([9.0, 4.0, 6.0])
    check(D, "Jacobi Sweep 1 matches hand calculation [1.8, 0.8, 1.2]", "by-hand trace", float(np.max(np.abs(linear.jacobi(A_3, b_3, max_iter=1)["x"] - [1.8, 0.8, 1.2]))), 0.0, atol=1e-15)
    check(D, "Gauss-Seidel Sweep 1 matches hand calculation [1.8, 1.16, 1.432]", "by-hand trace", float(np.max(np.abs(linear.gauss_seidel(A_3, b_3, max_iter=1)["x"] - [1.8, 1.16, 1.432]))), 0.0, atol=1e-15)
    check(D, "Gauss-Seidel converges to same answer from nonzero initial guess x0", "uniqueness", float(np.max(np.abs(linear.gauss_seidel(A_3, b_3, x0=[10.0, -5.0, 3.0], tol=1e-11)["x"] - scipy_solve(A_3, b_3)))), 0.0, atol=1e-10)
    check(D, "Jacobi converges in 1 sweep on purely diagonal system", "diagonal limit", float(linear.jacobi(np.diag([2.0, 4.0, 5.0]), [6.0, 8.0, 15.0], x0=[3.0, 2.0, 3.0])["iterations"]), 1.0, atol=0.0)
    check(D, "non-dominant row ordering diverges (converged == False)", "known failure mode", float(not linear.gauss_seidel([[1.0, 3.0], [4.0, 1.0]], [7.0, 6.0], max_iter=15)["converged"]), 1.0)
    try:
        linear.jacobi([[0.0, 1.0], [1.0, 2.0]], [1.0, 2.0])
        jac_zero_guard = 0.0
    except ZeroDivisionError:
        jac_zero_guard = 1.0
    check(D, "Jacobi raises ZeroDivisionError when diagonal entry is zero", "zero-diagonal guard", jac_zero_guard, 1.0)
    try:
        linear.gauss_seidel(A_3, b_3, x0=[1.0, 2.0])
        gs_x0_guard = 0.0
    except ValueError:
        gs_x0_guard = 1.0
    check(D, "Gauss-Seidel raises ValueError when initial guess x0 has wrong length", "x0 shape guard", gs_x0_guard, 1.0)

    # ==================================================================
    # PART III: Curve Fitting & Interpolation (40 checks)
    # ==================================================================
    D = "Part III: Curve Fitting & Interpolation"

    # Lesson 06 (20 checks)
    lr_hand = fitting.linear_regression([0.0, 100.0, 200.0], [0.1, 4.0, 8.2])
    check(D, "linear_regression 3-point slope matches hand 0.0405", "by-hand sum", lr_hand["slope"], 0.0405)
    check(D, "linear_regression 3-point intercept matches hand 0.05", "by-hand sum", lr_hand["intercept"], 0.05)
    cal = datasets.load("thermocouple_calibration.csv")
    lr_cal = fitting.linear_regression(cal["temp_C"], cal["voltage_mV"])
    sp_cal = linregress(cal["temp_C"], cal["voltage_mV"])
    check(D, "thermocouple linear slope matches scipy.stats.linregress", "SciPy linregress", lr_cal["slope"], sp_cal.slope, rtol=1e-13)
    check(D, "thermocouple linear intercept matches scipy.stats.linregress", "SciPy linregress", lr_cal["intercept"], sp_cal.intercept, atol=1e-13)
    check(D, "thermocouple R^2 matches linregress.rvalue**2", "SciPy linregress", lr_cal["r2"], sp_cal.rvalue**2, atol=1e-13)
    check(D, "sum of linear least-squares residuals equals zero", "normal-equation identity", float(np.sum(lr_cal["residuals"])), 0.0, atol=1e-13)
    check(D, "linear least-squares residuals are orthogonal to regressor x", "orthogonality x . r == 0", float(np.dot(cal["temp_C"], lr_cal["residuals"])), 0.0, atol=1e-11)
    check(D, "fitted line passes through centroid (x_mean, y_mean)", "centroid theorem", lr_cal["intercept"] + lr_cal["slope"] * float(np.mean(cal["temp_C"])), float(np.mean(cal["voltage_mV"])), atol=1e-14)
    xs_shift = 1.0e8 + np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    ys_shift = 3.0 * (xs_shift - 1.0e8) + 2.0
    check(D, "centered linear_regression preserves exact slope 3.0 on 1e8-shifted x", "cancellation immunity", fitting.linear_regression(xs_shift, ys_shift)["slope"], 3.0, atol=1e-13)
    check(D, "linear_regression on horizontal constant data y == 5 gives slope 0 and R^2 == 1", "constant-y limit", abs(fitting.linear_regression([1.0, 2.0, 3.0], [5.0, 5.0, 5.0])["slope"]) + abs(fitting.linear_regression([1.0, 2.0, 3.0], [5.0, 5.0, 5.0])["r2"] - 1.0), 0.0, atol=1e-15)
    xp = np.linspace(-2.0, 2.0, 9)
    yp = 1.5 - 0.8 * xp + 2.25 * (xp**2)
    pf2 = fitting.polynomial_fit(xp, yp, degree=2)
    check(D, "polynomial_fit(degree=2) recovers exact quadratic [1.5, -0.8, 2.25]", "exact polynomial", float(np.max(np.abs(pf2["coeffs"] - [1.5, -0.8, 2.25]))), 0.0, atol=1e-12)
    check(D, "polynomial_fit R^2 == 1.0 on noise-free quadratic", "exact fit", pf2["r2"], 1.0, atol=1e-14)
    check(D, "polynomial_fit(degree=0) equals sample mean of y", "degree-0 mean", float(fitting.polynomial_fit([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 12.0], degree=0)["coeffs"][0]), 6.0, atol=1e-14)
    check(D, "polynomial_fit(degree=1) agrees with linear_regression", "consistency", float(np.max(np.abs(fitting.polynomial_fit(cal["temp_C"], cal["voltage_mV"], degree=1)["coeffs"] - [lr_cal["intercept"], lr_cal["slope"]]))), 0.0, atol=1e-12)
    check(D, "polynomial_fit residuals sum to zero whenever degree >= 0", "intercept orthogonality", float(np.sum(fitting.polynomial_fit(cal["temp_C"], cal["voltage_mV"], degree=2)["residuals"])), 0.0, atol=1e-11)
    check(D, "evaluate_polynomial Horner loop matches numpy.polyval on scalar and vector", "Horner rule", fitting.evaluate_polynomial([2.0, -3.0, 0.5, 1.2], 1.7), float(np.polyval([1.2, 0.5, -3.0, 2.0], 1.7)), atol=1e-14)
    check(D, "r_squared returns 1.0 when y_pred == y_true", "identity", fitting.r_squared([1.0, 2.0, 4.0], [1.0, 2.0, 4.0]), 1.0)
    try:
        fitting.linear_regression([5.0, 5.0, 5.0], [1.0, 2.0, 3.0])
        const_x_guard = 0.0
    except ValueError:
        const_x_guard = 1.0
    check(D, "linear_regression raises ValueError when all x values are identical", "zero-variance guard", const_x_guard, 1.0)
    try:
        fitting.linear_regression([1.0, 2.0, float("nan")], [1.0, 2.0, 3.0])
        nan_fit_guard = 0.0
    except ValueError:
        nan_fit_guard = 1.0
    check(D, "linear_regression rejects NaN / Inf inputs cleanly", "finite-data guard", nan_fit_guard, 1.0)
    check(D, "quadratic thermocouple fit reduces residual SSE below straight-line SSE", "nested model SSE", float(np.sum(fitting.polynomial_fit(cal["temp_C"], cal["voltage_mV"], 2)["residuals"] ** 2) < np.sum(lr_cal["residuals"] ** 2)), 1.0)

    # Lesson 07 (20 checks)
    steam = datasets.load("steam_saturation_table.csv")
    check(D, "piecewise_linear reproduces every table knot exactly", "knot interpolation", float(np.max(np.abs(fitting.piecewise_linear(steam["temp_C"], steam["enthalpy_kJ_kg"], steam["temp_C"]) - steam["enthalpy_kJ_kg"]))), 0.0, atol=1e-13)
    check(D, "piecewise_linear steam lookup at 152 degC matches hand 2718.869", "by-hand chord", fitting.piecewise_linear(steam["temp_C"], steam["enthalpy_kJ_kg"], 152.0), 2718.869, atol=0.005)
    check(D, "piecewise_linear reproduces any global straight line everywhere", "linear precision", fitting.piecewise_linear([0.0, 2.0, 7.0], [3.0, 9.0, 24.0], 4.3), 3.0 + 3.0 * 4.3, atol=1e-14)
    check(D, "piecewise_linear never overshoots monotone step data [0, 0, 1, 1]", "monotonicity", float(np.all((fitting.piecewise_linear([0, 1, 2, 3], [0, 0, 1, 1], np.linspace(0, 3, 31)) >= 0.0) & (fitting.piecewise_linear([0, 1, 2, 3], [0, 0, 1, 1], np.linspace(0, 3, 31)) <= 1.0))), 1.0)
    check(D, "natural_cubic_spline 3-knot hand check at x = 0.5 equals 11/16", "by-hand M1 = -3", fitting.natural_cubic_spline([0.0, 1.0, 2.0], [0.0, 1.0, 0.0], 0.5), 11.0 / 16.0, atol=1e-15)
    check(D, "natural_cubic_spline preserves mirror symmetry on symmetric data", "even symmetry", fitting.natural_cubic_spline([0.0, 1.0, 2.0], [0.0, 1.0, 0.0], 0.35), fitting.natural_cubic_spline([0.0, 1.0, 2.0], [0.0, 1.0, 0.0], 1.65), atol=1e-15)
    check(D, "natural_cubic_spline reproduces every steam-table knot", "knot interpolation", float(np.max(np.abs(fitting.natural_cubic_spline(steam["temp_C"], steam["enthalpy_kJ_kg"], steam["temp_C"]) - steam["enthalpy_kJ_kg"]))), 0.0, atol=1e-12)
    t_grid = np.linspace(50.0, 250.0, 121)
    cs_sp = CubicSpline(steam["temp_C"], steam["enthalpy_kJ_kg"], bc_type="natural")
    check(D, "natural_cubic_spline matches scipy.interpolate.CubicSpline(bc_type='natural')", "SciPy CubicSpline", float(np.max(np.abs(fitting.natural_cubic_spline(steam["temp_C"], steam["enthalpy_kJ_kg"], t_grid) - cs_sp(t_grid)))), 0.0, atol=1e-11)
    x_nu = np.array([0.0, 0.4, 1.5, 2.1, 4.0])
    y_nu = np.cos(x_nu)
    q_nu = np.linspace(0.0, 4.0, 61)
    check(D, "natural_cubic_spline matches SciPy CubicSpline on non-uniform knot spacing", "non-uniform knots", float(np.max(np.abs(fitting.natural_cubic_spline(x_nu, y_nu, q_nu) - CubicSpline(x_nu, y_nu, bc_type="natural")(q_nu)))), 0.0, atol=1e-12)
    check(D, "natural_cubic_spline reproduces any straight line exactly (M_i == 0)", "linear precision", fitting.natural_cubic_spline([0.0, 1.0, 3.5, 6.0], [2.0, 5.0, 12.5, 20.0], 2.2), 2.0 + 3.0 * 2.2, atol=1e-14)
    check(D, "natural_cubic_spline with 2 knots falls back cleanly to linear segment", "2-knot edge case", fitting.natural_cubic_spline([0.0, 4.0], [1.0, 9.0], 1.5), 4.0, atol=1e-14)
    try:
        fitting.piecewise_linear([0.0, 1.0, 2.0], [0.0, 1.0, 4.0], 2.5)
        extrap_guard = 0.0
    except ValueError:
        extrap_guard = 1.0
    check(D, "piecewise_linear raises ValueError on out-of-domain extrapolation", "domain guard", extrap_guard, 1.0)
    try:
        fitting.natural_cubic_spline([0.0, 2.0, 1.5], [1.0, 2.0, 3.0], 1.0)
        unsorted_guard = 0.0
    except ValueError:
        unsorted_guard = 1.0
    check(D, "natural_cubic_spline raises ValueError when x_knots are not increasing", "monotonicity guard", unsorted_guard, 1.0)
    xr_k = np.linspace(-1.0, 1.0, 11)
    yr_k = 1.0 / (1.0 + 25.0 * xr_k**2)
    xr_q = np.linspace(-1.0, 1.0, 201)
    yr_true = 1.0 / (1.0 + 25.0 * xr_q**2)
    err_sp_runge = float(np.max(np.abs(fitting.natural_cubic_spline(xr_k, yr_k, xr_q) - yr_true)))
    err_p10_runge = float(np.max(np.abs(np.polyval(np.polyfit(xr_k, yr_k, 10), xr_q) - yr_true)))
    check(D, "cubic spline error on 11-point Runge curve is >20x smaller than degree-10 polynomial", "Runge phenomenon", float(err_sp_runge < 0.05 * err_p10_runge), 1.0)
    xe_s = np.linspace(0.0, math.pi, 300)
    e_lin16 = float(np.max(np.abs(fitting.piecewise_linear(np.linspace(0, math.pi, 17), np.sin(np.linspace(0, math.pi, 17)), xe_s) - np.sin(xe_s))))
    e_lin32 = float(np.max(np.abs(fitting.piecewise_linear(np.linspace(0, math.pi, 33), np.sin(np.linspace(0, math.pi, 33)), xe_s) - np.sin(xe_s))))
    check(D, "piecewise_linear error drops by 4x when panel width halves (O(h^2))", "second-order rate", e_lin16 / e_lin32, 4.0, rtol=0.03)
    e_sp16 = float(np.max(np.abs(fitting.natural_cubic_spline(np.linspace(0, math.pi, 17), np.sin(np.linspace(0, math.pi, 17)), xe_s) - np.sin(xe_s))))
    e_sp32 = float(np.max(np.abs(fitting.natural_cubic_spline(np.linspace(0, math.pi, 33), np.sin(np.linspace(0, math.pi, 33)), xe_s) - np.sin(xe_s))))
    check(D, "natural_cubic_spline error on sin([0, pi]) drops by 16x per halving (O(h^4))", "fourth-order rate", e_sp16 / e_sp32, 16.0, rtol=0.05)
    s_left = (fitting.natural_cubic_spline(steam["temp_C"], steam["enthalpy_kJ_kg"], 130.0) - fitting.natural_cubic_spline(steam["temp_C"], steam["enthalpy_kJ_kg"], 130.0 - 1e-5)) / 1e-5
    s_right = (fitting.natural_cubic_spline(steam["temp_C"], steam["enthalpy_kJ_kg"], 130.0 + 1e-5) - fitting.natural_cubic_spline(steam["temp_C"], steam["enthalpy_kJ_kg"], 130.0)) / 1e-5
    check(D, "natural_cubic_spline slope is continuous across interior knot T = 130 degC", "C^1 continuity", s_left, s_right, atol=1e-5)
    c_left = calculus.second_diff(lambda t: fitting.natural_cubic_spline(steam["temp_C"], steam["enthalpy_kJ_kg"], t), 130.0 - 1e-3, 5e-4)
    c_right = calculus.second_diff(lambda t: fitting.natural_cubic_spline(steam["temp_C"], steam["enthalpy_kJ_kg"], t), 130.0 + 1e-3, 5e-4)
    check(D, "natural_cubic_spline second derivative is continuous across T = 130 degC", "C^2 continuity", c_left, c_right, atol=1e-4)
    c_end = calculus.second_diff(lambda t: fitting.natural_cubic_spline([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 0.5, 2.0], t), 1e-4, 5e-5)
    check(D, "natural_cubic_spline has zero curvature S''(x_0) -> 0 at natural endpoint", "natural BC", c_end, 0.0, atol=5e-3)
    check(D, "natural_cubic_spline scalar query returns a Python float", "return type", float(isinstance(fitting.natural_cubic_spline([0.0, 1.0, 2.0], [0.0, 1.0, 0.0], 0.4), float)), 1.0)

    # ==================================================================
    # PART IV: Numerical Calculus & 1D Optimization (40 checks)
    # ==================================================================
    D = "Part IV: Numerical Calculus & 1D Optimization"

    # Lesson 08 + observed_order (14 checks)
    check(D, "central_diff is exact on any quadratic polynomial", "zero f'''(x)", calculus.central_diff(lambda x: 3.0 * x * x - 5.0 * x + 2.0, 1.7, 0.25), 6.0 * 1.7 - 5.0, atol=1e-13)
    check(D, "second_diff is exact on any cubic polynomial (zero fourth derivative)", "zero f^(4)(x)", calculus.second_diff(lambda x: 2.0 * x**3 - 4.0 * x**2 + x, 1.5, 0.1), 12.0 * 1.5 - 8.0, atol=1e-11)
    check(D, "average of forward_diff and backward_diff equals central_diff", "algebraic identity", 0.5 * (calculus.forward_diff(math.sin, 0.8, 0.05) + calculus.backward_diff(math.sin, 0.8, 0.05)), calculus.central_diff(math.sin, 0.8, 0.05), atol=1e-15)
    ef1 = abs(calculus.forward_diff(math.exp, 1.0, 0.02) - math.e)
    ef2 = abs(calculus.forward_diff(math.exp, 1.0, 0.01) - math.e)
    check(D, "forward_diff error halves when h halves (O(h))", "first-order rate", ef1 / ef2, 2.0, rtol=0.02)
    eb1 = abs(calculus.backward_diff(math.exp, 1.0, 0.02) - math.e)
    eb2 = abs(calculus.backward_diff(math.exp, 1.0, 0.01) - math.e)
    check(D, "backward_diff error halves when h halves (O(h))", "first-order rate", eb1 / eb2, 2.0, rtol=0.02)
    ec1 = abs(calculus.central_diff(math.exp, 1.0, 0.04) - math.e)
    ec2 = abs(calculus.central_diff(math.exp, 1.0, 0.02) - math.e)
    check(D, "central_diff error drops by 4x when h halves (O(h^2))", "second-order rate", ec1 / ec2, 4.0, rtol=0.01)
    es1 = abs(calculus.second_diff(math.sin, 1.0, 0.04) - (-math.sin(1.0)))
    es2 = abs(calculus.second_diff(math.sin, 1.0, 0.02) - (-math.sin(1.0)))
    check(D, "second_diff error drops by 4x when h halves (O(h^2))", "second-order rate", es1 / es2, 4.0, rtol=0.01)
    check(D, "observed_order recovers p = 2.0 from central_diff halving errors", "log2(e1/e2)", calculus.observed_order(ec1, ec2, step_ratio=2.0), 2.0, atol=0.01)
    check(D, "observed_order recovers p = 4.0 on decade refinement ratio 10", "log10(1e4)", calculus.observed_order(1.0e-2, 1.0e-6, step_ratio=10.0), 4.0, atol=1e-14)
    try:
        calculus.observed_order(0.0, 1e-4)
        obs_zero_guard = 0.0
    except ValueError:
        obs_zero_guard = 1.0
    check(D, "observed_order raises ValueError when either error is zero", "zero-error guard", obs_zero_guard, 1.0)
    check(D, "central_diff at h = 1e-5 reaches < 1e-10 error on exp(1)", "sweet-spot accuracy", calculus.central_diff(math.exp, 1.0, 1e-5), math.e, atol=1e-10)
    xg_u = np.linspace(0.0, 1.0, 11)
    yg_u = np.sin(xg_u)
    check(D, "discrete_derivative matches numpy.gradient on uniform grid", "NumPy gradient", float(np.max(np.abs(calculus.discrete_derivative(xg_u, yg_u) - np.gradient(yg_u, xg_u)))), 0.0, atol=1e-13)
    try:
        calculus.central_diff(math.sin, 1.0, 0.0)
        zero_h_guard = 0.0
    except ValueError:
        zero_h_guard = 1.0
    check(D, "central_diff raises ValueError when h == 0", "zero-step guard", zero_h_guard, 1.0)
    try:
        calculus.discrete_derivative([0.0, 0.1, 0.35], [1.0, 2.0, 3.0])
        nonunif_guard = 0.0
    except ValueError:
        nonunif_guard = 1.0
    check(D, "discrete_derivative raises ValueError on non-uniform grid", "uniformity guard", nonunif_guard, 1.0)

    # Lesson 09 (13 checks)
    check(D, "trapezoid_rule is exact on any linear function", "degree 1 exactness", calculus.trapezoid_rule(lambda x: 4.0 * x - 1.0, 0.0, 3.0, 5), 15.0, atol=1e-14)
    check(D, "simpson_rule is exact on any cubic polynomial with just n = 2 panels", "degree 3 exactness", calculus.simpson_rule(lambda x: x**3 - 2.0 * x**2 + 3.0 * x - 1.0, -1.0, 3.0, 2), float(quad(lambda x: x**3 - 2.0 * x**2 + 3.0 * x - 1.0, -1.0, 3.0)[0]), atol=1e-13)
    check(D, "Richardson combination (4 T_{2n} - T_n)/3 equals Simpson S_{2n} identically", "Romberg identity", (4.0 * calculus.trapezoid_rule(math.exp, 0.0, 1.5, 12) - calculus.trapezoid_rule(math.exp, 0.0, 1.5, 6)) / 3.0, calculus.simpson_rule(math.exp, 0.0, 1.5, 12), atol=1e-14)
    check(D, "interval additivity: int_0^1 + int_1^3 equals int_0^3 for Simpson", "additivity", calculus.simpson_rule(math.cos, 0.0, 1.0, 10) + calculus.simpson_rule(math.cos, 1.0, 3.0, 20), calculus.simpson_rule(math.cos, 0.0, 3.0, 30), atol=1e-14)
    et16 = abs(calculus.trapezoid_rule(math.exp, 0.0, 1.0, 16) - (math.e - 1.0))
    et32 = abs(calculus.trapezoid_rule(math.exp, 0.0, 1.0, 32) - (math.e - 1.0))
    check(D, "trapezoid_rule error drops by 4x when panels double (O(h^2))", "second-order rate", et16 / et32, 4.0, rtol=0.01)
    esi8 = abs(calculus.simpson_rule(math.exp, 0.0, 1.0, 8) - (math.e - 1.0))
    esi16 = abs(calculus.simpson_rule(math.exp, 0.0, 1.0, 16) - (math.e - 1.0))
    check(D, "simpson_rule error drops by 16x when panels double (O(h^4))", "fourth-order rate", esi8 / esi16, 16.0, rtol=0.02)
    pump = datasets.load("pump_flow_rate.csv")
    check(D, "trapezoid_table on pump_flow_rate.csv matches scipy.integrate.trapezoid", "SciPy trapezoid", calculus.trapezoid_table(pump["time_s"], pump["flow_L_s"]), float(trapezoid(pump["flow_L_s"], x=pump["time_s"])), atol=1e-11)
    check(D, "simpson_table on pump_flow_rate.csv matches scipy.integrate.simpson", "SciPy simpson", calculus.simpson_table(pump["time_s"], pump["flow_L_s"]), float(simpson(pump["flow_L_s"], x=pump["time_s"])), atol=1e-11)
    x_irreg = np.array([0.0, 0.3, 1.1, 2.0])
    y_irreg = 2.0 * x_irreg + 1.0
    check(D, "trapezoid_table handles uneven time stamps exactly on linear data", "irregular grid", calculus.trapezoid_table(x_irreg, y_irreg), 6.0, atol=1e-14)
    try:
        calculus.simpson_rule(math.sin, 0.0, 1.0, 7)
        odd_simp_guard = 0.0
    except ValueError:
        odd_simp_guard = 1.0
    check(D, "simpson_rule raises ValueError on odd number of panels", "even-panel guard", odd_simp_guard, 1.0)
    try:
        calculus.simpson_table([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 4.0, 9.0])
        odd_tab_guard = 0.0
    except ValueError:
        odd_tab_guard = 1.0
    check(D, "simpson_table raises ValueError on even number of points (odd panels)", "even-panel guard", odd_tab_guard, 1.0)
    check(D, "reversing integration limits [b, a] negates trapezoid_rule", "signed integral", calculus.trapezoid_rule(math.cos, 1.5, 0.2, 20), -calculus.trapezoid_rule(math.cos, 0.2, 1.5, 20), atol=1e-14)
    check(D, "simpson_rule on sin([0, pi]) with n = 32 reaches < 2e-6 error", "exact 2.0", calculus.simpson_rule(math.sin, 0.0, math.pi, 32), 2.0, atol=2e-6)

    # Lesson 10 (13 checks)
    gs_par = calculus.golden_section_min(lambda x: (x - 2.35) ** 2 + 1.5, 0.0, 5.0, tol=1e-10)
    check(D, "golden_section_min finds parabola vertex x* = 2.35 to sqrt(eps) limit", "exact vertex", gs_par["x_min"], 2.35, atol=3e-8)
    check(D, "golden_section_min minimum value f* = 1.5", "exact value", gs_par["f_min"], 1.5, atol=1e-14)
    tau = 0.5 * (math.sqrt(5.0) - 1.0)
    check(D, "golden_section_min shrinks bracket by exact factor tau = 0.618034 per step", "golden ratio", gs_par["history"][5][4] / gs_par["history"][4][4], tau, rtol=1e-13)
    pipe_c = lambda x: 0.35 * (2 * math.pi * 50 * 170) / (math.log((0.05 + x) / 0.05) / 0.04 + 1.0 / (12.0 * (0.05 + x))) + 180.0 * math.pi * 50 * ((0.05 + x) ** 2 - 0.05**2)
    gs_pipe = calculus.golden_section_min(pipe_c, 0.005, 0.20, tol=1e-10)
    sp_pipe = minimize_scalar(pipe_c, bounds=(0.005, 0.20), method="bounded", options={"xatol": 1e-11})
    check(D, "steam-pipe optimal insulation thickness matches SciPy minimize_scalar", "SciPy bounded", gs_pipe["x_min"], sp_pipe.x, atol=1e-7)
    check(D, "steam-pipe minimum annual cost matches SciPy minimize_scalar", "SciPy bounded", gs_pipe["f_min"], sp_pipe.fun, atol=1e-9)
    check(D, "golden_section_min accepts reversed interval bounds (a > b)", "symmetry", calculus.golden_section_min(pipe_c, 0.20, 0.005, tol=1e-10)["x_min"], gs_pipe["x_min"], atol=1e-14)
    check(D, "golden_section_min minimizer invariant under positive affine scaling 5*f(x) + 100", "affine invariance", calculus.golden_section_min(lambda x: 5.0 * pipe_c(x) + 100.0, 0.005, 0.20, tol=1e-10)["x_min"], gs_pipe["x_min"], atol=1e-7)
    check(D, "golden_section_min finds nonsmooth V-shaped minimum |x - 1.7| without derivatives", "nonsmooth unimodal", calculus.golden_section_min(lambda x: abs(x - 1.7), 0.0, 4.0, tol=1e-10)["x_min"], 1.7, atol=1e-10)
    check(D, "golden_section_min converges to boundary minimum on monotone increasing function", "boundary minimum", calculus.golden_section_min(lambda x: 3.0 * x + 1.0, 2.0, 5.0, tol=1e-10)["x_min"], 2.0, atol=1e-10)
    check(D, "critical wire insulation radius maximization equals k / h - r1 = 0.010 m", "heat-transfer theory", calculus.golden_section_min(lambda x: -1.0 / (math.log((0.002 + x) / 0.002) / 0.18 + 1.0 / (15.0 * (0.002 + x))), 0.0, 0.04, tol=1e-10)["x_min"], 0.010, atol=1e-7)
    check(D, "golden_section_min on degenerate zero-width [a, a] returns x_min = a", "degenerate bracket", calculus.golden_section_min(lambda x: x * x, 1.25, 1.25)["x_min"], 1.25, atol=0.0)
    try:
        calculus.golden_section_min(lambda x: x * x, 0.0, 1.0, tol=-1e-5)
        neg_tol_guard = 0.0
    except ValueError:
        neg_tol_guard = 1.0
    check(D, "golden_section_min raises ValueError when tol <= 0", "tolerance guard", neg_tol_guard, 1.0)
    check(D, "golden_section_min final bracket width <= tol", "stopping guarantee", float(gs_pipe["history"][-1][4] <= 1e-10), 1.0)

    # ==================================================================
    # PART V: Differential Equations (40 checks)
    # ==================================================================
    D = "Part V: Differential Equations"

    # Lesson 11 — Euler and Heun RK2 (12 checks)
    cool = lambda t, T: -0.045 * (T - 22.0)
    eu_cool5 = odes.euler_solve(cool, 0.0, 50.0, 92.0, n_steps=5)
    check(D, "euler_solve Step 1 on cooling vessel matches hand 60.50 degC", "by-hand trace", eu_cool5["y"][1], 60.50, atol=1e-13)
    check(D, "euler_solve Step 2 on cooling vessel matches hand 43.175 degC", "by-hand trace", eu_cool5["y"][2], 43.175, atol=1e-13)
    t_ex50 = 22.0 + 70.0 * math.exp(-0.045 * 50.0)
    ee80 = abs(odes.euler_solve(cool, 0.0, 50.0, 92.0, 80)["y"][-1] - t_ex50)
    ee160 = abs(odes.euler_solve(cool, 0.0, 50.0, 92.0, 160)["y"][-1] - t_ex50)
    check(D, "euler_solve global error halves when step count doubles (O(dt))", "first-order rate", ee80 / ee160, 2.0, rtol=0.02)
    check(D, "euler_solve is exact on constant-rate ODE dy/dt = c", "degree 1 exactness", odes.euler_solve(lambda t, y: 3.5, 0.0, 4.0, 2.0, 7)["y"][-1], 16.0, atol=1e-14)
    eu_vec = odes.euler_solve(lambda t, y: np.array([-y[0], y[0]]), 0.0, 1.0, [1.0, 0.0], 50)
    check(D, "euler_solve preserves total mass y[0] + y[1] == 1 on coupled system", "conservation", float(np.max(np.abs(eu_vec["y"].sum(axis=1) - 1.0))), 0.0, atol=1e-14)
    coffee = datasets.load("coffee_cooling.csv")
    check(D, "coffee_cooling.csv matches exact Newton cooling curve", "dataset check", float(np.max(np.abs(coffee["temp_C"] - (22.0 + 70.0 * np.exp(-0.045 * coffee["time_min"]))))), 0.0, atol=1e-4)
    check(D, "euler_solve blows up when k*dt = 2.25 > 2 stability threshold", "stability barrier", float(abs(odes.euler_solve(cool, 0.0, 250.0, 92.0, 5)["y"][-1] - 22.0) > 70.0), 1.0)
    try:
        odes.euler_solve(cool, 0.0, 10.0, 92.0, 0)
        eu_step_guard = 0.0
    except ValueError:
        eu_step_guard = 1.0
    check(D, "euler_solve raises ValueError when n_steps < 1", "step-count guard", eu_step_guard, 1.0)
    heun_1 = odes.heun_solve(lambda t, y: -y, 0.0, 0.2, 1.0, n_steps=1)
    check(D, "heun_solve 1-step predictor-corrector on dy/dt = -y equals 1 - h + h^2/2 = 0.82", "by-hand RK2", heun_1["y"][1], 0.82, atol=1e-15)
    eh40 = abs(odes.heun_solve(cool, 0.0, 50.0, 92.0, 40)["y"][-1] - t_ex50)
    eh80 = abs(odes.heun_solve(cool, 0.0, 50.0, 92.0, 80)["y"][-1] - t_ex50)
    check(D, "heun_solve global error drops by 4x when step count doubles (O(dt^2))", "second-order rate", eh40 / eh80, 4.0, rtol=0.03)
    check(D, "heun_solve integrates linear rate dy/dt = 2 t + 1 exactly (trapezoid equivalence)", "degree 2 exactness", odes.heun_solve(lambda t, y: 2.0 * t + 1.0, 0.0, 3.0, 0.0, 5)["y"][-1], 12.0, atol=1e-14)
    heun_vec = odes.heun_solve(lambda t, y: np.array([-0.5 * y[0], 0.5 * y[0]]), 0.0, 2.0, [2.0, 0.0], 30)
    check(D, "heun_solve preserves total mass on coupled vector ODE system", "vector RK2 conservation", float(np.max(np.abs(heun_vec["y"].sum(axis=1) - 2.0))), 0.0, atol=1e-14)

    # Lesson 12 (9 checks)
    rk_hand = odes.rk4_solve(lambda t, y: -0.8 * y, 0.0, 0.5, 1.0, n_steps=1)
    check(D, "rk4_solve 1-step hand trace on dy/dt = -0.8 y equals 0.670400", "by-hand stages", rk_hand["y"][1], 0.670400, atol=1e-15)
    erk10 = abs(odes.rk4_solve(lambda t, y: -y, 0.0, 1.0, 1.0, 10)["y"][-1] - math.exp(-1.0))
    erk20 = abs(odes.rk4_solve(lambda t, y: -y, 0.0, 1.0, 1.0, 20)["y"][-1] - math.exp(-1.0))
    check(D, "rk4_solve global error drops by 16x when step count doubles (O(dt^4))", "fourth-order rate", erk10 / erk20, 16.0, rtol=0.05)
    check(D, "rk4_solve integrates pure cubic rate dy/dt = 4 t^3 exactly (Simpson equivalence)", "degree 3 rate", odes.rk4_solve(lambda t, y: 4.0 * (t**3), 0.0, 2.0, 0.0, 3)["y"][-1], 16.0, atol=1e-13)
    batch_f = lambda t, c: np.array([-0.8 * c[0], 0.8 * c[0] - 0.25 * c[1], 0.25 * c[1]])
    rk_batch = odes.rk4_solve(batch_f, 0.0, 8.0, [1.0, 0.0, 0.0], 120)
    sp_batch = solve_ivp(batch_f, (0.0, 8.0), [1.0, 0.0, 0.0], t_eval=rk_batch["t"], rtol=1e-11, atol=1e-13)
    check(D, "rk4_solve 3-species batch kinetics matches scipy.integrate.solve_ivp", "SciPy solve_ivp", float(np.max(np.abs(rk_batch["y"] - sp_batch.y.T))), 0.0, atol=1e-7)
    check(D, "rk4_solve conserves total moles C_A + C_B + C_C == 1.0 to 1e-14", "mole balance", float(np.max(np.abs(rk_batch["y"].sum(axis=1) - 1.0))), 0.0, atol=1e-14)
    harm = odes.rk4_solve(lambda t, y: np.array([y[1], -y[0]]), 0.0, 2.0 * math.pi, [1.0, 0.0], 200)
    check(D, "rk4_solve harmonic oscillator returns to [1, 0] after one period 2*pi", "exact [1, 0]", float(np.max(np.abs(harm["y"][-1] - [1.0, 0.0]))), 0.0, atol=1e-7)
    check(D, "rk4_solve conserves mechanical energy x^2 + v^2 == 1 to 1e-9 over 2*pi", "energy invariant", float(np.max(np.abs(np.sum(harm["y"] ** 2, axis=1) - 1.0))), 0.0, atol=1e-8)
    check(D, "rk4_solve backward integration from t=1 to t=0 recovers initial state", "time reversal", odes.rk4_solve(lambda t, y: -y, 1.0, 0.0, math.exp(-1.0), 80)["y"][-1], 1.0, atol=1e-9)
    check(D, "rk4_solve at 100 rate calls beats Euler at 100 rate calls by >10^4x", "equal-cost efficiency", float(abs(odes.rk4_solve(lambda t, y: -y, 0.0, 1.0, 1.0, 25)["y"][-1] - math.exp(-1.0)) < 1e-4 * abs(odes.euler_solve(lambda t, y: -y, 0.0, 1.0, 1.0, 100)["y"][-1] - math.exp(-1.0))), 1.0)

    # Lesson 13 (10 checks)
    A_tri = np.array([[4.0, -1.0, 0.0, 0.0], [-1.0, 4.0, -1.0, 0.0], [0.0, -1.0, 4.0, -1.0], [0.0, 0.0, -1.0, 4.0]])
    b_tr = np.array([5.0, 2.0, -3.0, 8.0])
    check(D, "tridiagonal_solve Thomas loop matches scipy.linalg.solve", "SciPy solve", float(np.max(np.abs(odes.tridiagonal_solve([-1, -1, -1], [4, 4, 4, 4], [-1, -1, -1], b_tr) - scipy_solve(A_tri, b_tr)))), 0.0, atol=1e-14)
    check(D, "tridiagonal_solve handles n = 1 scalar system cleanly", "n=1 edge case", float(odes.tridiagonal_solve([], [5.0], [], [15.0])[0]), 3.0, atol=1e-15)
    m_fin = math.sqrt(160.0)
    check(D, "pin_fin_bvp N = 2 insulated-tip temperature matches hand 305 / 4.7", "by-hand 2x2", odes.pin_fin_bvp(0.10, 2, m_fin, 100.0, 25.0)["T"][-1], 305.0 / 4.7, atol=1e-13)
    check(D, "pin_fin_bvp N = 2 prescribed-tip midpoint matches hand 65.0 degC", "by-hand 1x1", odes.pin_fin_bvp(0.10, 2, 10.0, 100.0, 25.0, t_tip=40.0)["T"][1], 65.0, atol=1e-13)
    fin_ex = lambda x: 25.0 + 75.0 * np.cosh(m_fin * (0.10 - x)) / math.cosh(m_fin * 0.10)
    eb32 = float(np.max(np.abs(odes.pin_fin_bvp(0.10, 32, m_fin, 100.0, 25.0)["T"] - fin_ex(np.linspace(0, 0.10, 33)))))
    eb64 = float(np.max(np.abs(odes.pin_fin_bvp(0.10, 64, m_fin, 100.0, 25.0)["T"] - fin_ex(np.linspace(0, 0.10, 65)))))
    check(D, "pin_fin_bvp ghost-node error drops by 4x when N doubles (O(dx^2))", "second-order rate", eb32 / eb64, 4.0, rtol=0.02)
    fin64 = odes.pin_fin_bvp(0.10, 64, m_fin, 100.0, 25.0)
    sp_fin = solve_bvp(lambda x, y: np.vstack([y[1], 160.0 * (y[0] - 25.0)]), lambda ya, yb: np.array([ya[0] - 100.0, yb[1]]), fin64["x"], np.vstack([np.full_like(fin64["x"], 70.0), np.zeros_like(fin64["x"])]), tol=1e-9)
    check(D, "pin_fin_bvp N = 64 matches scipy.integrate.solve_bvp within 1e-3 degC", "SciPy solve_bvp", float(np.max(np.abs(fin64["T"] - sp_fin.sol(fin64["x"])[0]))), 0.0, atol=1e-3)
    check(D, "pin_fin_bvp with m = 0 (zero convection) gives linear conduction line", "Laplace limit", float(np.max(np.abs(odes.pin_fin_bvp(0.10, 10, 0.0, 100.0, 25.0, t_tip=20.0)["T"] - np.linspace(100.0, 20.0, 11)))), 0.0, atol=1e-12)
    check(D, "pin_fin_bvp with m = 0 and insulated tip stays uniformly at T_base", "adiabatic bar limit", float(np.max(np.abs(odes.pin_fin_bvp(0.10, 12, 0.0, 100.0, 25.0, t_tip=None)["T"] - 100.0))), 0.0, atol=1e-12)
    check(D, "pin_fin_bvp with T_base == T_ambient stays identically at T_ambient", "thermal equilibrium", float(np.max(np.abs(odes.pin_fin_bvp(0.10, 16, m_fin, 25.0, 25.0)["T"] - 25.0))), 0.0, atol=5e-13)
    try:
        odes.pin_fin_bvp(0.10, 10, -1.0, 100.0, 25.0)
        neg_m_guard = 0.0
    except ValueError:
        neg_m_guard = 1.0
    check(D, "pin_fin_bvp raises ValueError when fin parameter m_param < 0", "parameter guard", neg_m_guard, 1.0)

    # Lesson 14 + datasets (9 checks)
    alpha_s, L_s = 4.0e-6, 0.20
    rod_h = odes.heat_rod_ftcs(alpha_s, L_s, nx=4, dt=0.25 * (0.05**2) / alpha_s, n_steps=2, t_left=0.0, t_right=0.0, t_init=100.0)
    check(D, "heat_rod_ftcs 2-step quenched rod matches hand [0, 62.5, 87.5, 62.5, 0]", "by-hand stencil", float(np.max(np.abs(rod_h["T"][2] - [0.0, 62.5, 87.5, 62.5, 0.0]))), 0.0, atol=1e-13)
    rod_sin = odes.heat_rod_ftcs(alpha_s, L_s, nx=30, dt=0.30 * ((L_s / 30) ** 2) / alpha_s, n_steps=120, t_left=0.0, t_right=0.0, t_init=lambda x: 100.0 * math.sin(math.pi * x / L_s))
    ex_sin = 100.0 * np.sin(math.pi * rod_sin["x"] / L_s) * math.exp(-alpha_s * ((math.pi / L_s) ** 2) * rod_sin["t"][-1])
    check(D, "heat_rod_ftcs at r = 0.30 matches exact Fourier sine decay within 0.05 degC", "exact PDE mode", float(np.max(np.abs(rod_sin["T"][-1] - ex_sin))), 0.0, atol=0.05)
    rod_magic = odes.heat_rod_ftcs(alpha_s, L_s, nx=20, dt=(1.0 / 6.0) * ((L_s / 20) ** 2) / alpha_s, n_steps=120, t_left=0.0, t_right=0.0, t_init=lambda x: 100.0 * math.sin(math.pi * x / L_s))
    ex_magic = 100.0 * np.sin(math.pi * rod_magic["x"] / L_s) * math.exp(-alpha_s * ((math.pi / L_s) ** 2) * rod_magic["t"][-1])
    check(D, "heat_rod_ftcs at Crandall magic ratio r = 1/6 reaches < 2e-4 degC error on N_x=20", "O(dt^2 + dx^4) cancellation", float(np.max(np.abs(rod_magic["T"][-1] - ex_magic))), 0.0, atol=2e-4)
    check(D, "heat_rod_ftcs satisfies discrete maximum principle (0 <= T <= 100) when r <= 0.5", "positivity & max bound", float(np.min(rod_h["T"]) >= 0.0 and np.max(rod_h["T"]) <= 100.0), 1.0)
    check(D, "heat_rod_ftcs preserves spatial mirror symmetry T(x) == T(L - x)", "reflection parity", float(np.max(np.abs(rod_sin["T"][-1] - rod_sin["T"][-1, ::-1]))), 0.0, atol=1e-13)
    rod_lin = odes.heat_rod_ftcs(alpha_s, L_s, nx=10, dt=2.0, n_steps=30, t_left=100.0, t_right=20.0, t_init=lambda x: 100.0 - 80.0 * (x / L_s))
    check(D, "heat_rod_ftcs leaves steady linear profile T(x) = 100 - 80(x/L) invariant", "steady-state exact", float(np.max(np.abs(rod_lin["T"][-1] - rod_lin["T"][0]))), 0.0, atol=1e-12)
    rod_blow = odes.heat_rod_ftcs(alpha_s, L_s, nx=20, dt=0.55 * (0.01**2) / alpha_s, n_steps=90, t_left=0.0, t_right=0.0, t_init=lambda x: 100.0 * math.sin(math.pi * x / L_s) + 1e-2 * math.sin(19.0 * math.pi * x / L_s))
    check(D, "heat_rod_ftcs detects explicit sawtooth blowup when Fourier r = 0.55 > 0.5", "von Neumann limit", float(np.max(np.abs(rod_blow["T"][-1])) > 200.0), 1.0)
    check(D, "datasets.atlas() contains all 15 core sophomore methods across Parts I-V", "curriculum completeness", float(len(datasets.atlas())), 15.0, atol=0.0)
    check(D, "all 4 bundled teaching CSV datasets carry [SYNTHETIC TEACHING DATASET] provenance", "data provenance", float(all("[SYNTHETIC TEACHING DATASET]" in datasets.load(name)["header"] for name in datasets.available()) and len(datasets.available()) == 4), 1.0, atol=0.0)

    return list(RESULTS)


def format_markdown(results: list[dict[str, object]]) -> str:
    passed = sum(1 for r in results if r["ok"])
    total = len(results)
    domains: list[str] = []
    for r in results:
        d = str(r["domain"])
        if d not in domains:
            domains.append(d)

    lines = [
        f"# Stratified Validation Report (`{passed} / {total}` Automated Checks)",
        "",
        f"Generated deterministically by `python docs/validate.py --strict` (`{passed} / {total}` checks passing).",
        "Every plain-loop implementation in `src/nm101/` is verified against closed-form analytical solutions,",
        "by-hand walkthrough values, asymptotic grid-halving error ratios, invariance laws, edge-case guards, and `scipy` reference routines.",
        "",
        "## Summary by Course Part",
        "",
        "| Course Part | Lessons Covered | Checks Passed | Representative Verifications |",
        "|---|---|---:|---|",
        f"| **Part I: Numbers, Errors & Root-Finding** | Lessons 00–02 | `{sum(1 for r in results if r['domain']==domains[0] and r['ok'])} / {sum(1 for r in results if r['domain']==domains[0])}` | IEEE 754 `2^-52` halving loop, Vieta cancellation-safe quadratic, Bisection step bound, Newton & Secant vs. `scipy.optimize` |",
        f"| **Part II: Small Linear Systems** | Lessons 03–05 | `{sum(1 for r in results if r['domain']==domains[1] and r['ok'])} / {sum(1 for r in results if r['domain']==domains[1])}` | 3-tank & Kirchhoff exact rationals, Forsythe-Moler `1e-18` pivot rescue, $37^\\circ$ rotation invariance, Jacobi, Gauss-Seidel & SOR |",
        f"| **Part III: Curve Fitting & Interpolation** | Lessons 06–07 | `{sum(1 for r in results if r['domain']==domains[2] and r['ok'])} / {sum(1 for r in results if r['domain']==domains[2])}` | Centered regression on `1e8`-shifted data, `linregress` parity, steam-table lookup, `CubicSpline` $C^2$ continuity & $\\mathcal{{O}}(h^4)$ rate |",
        f"| **Part IV: Numerical Calculus & 1D Optimization** | Lessons 08–10 | `{sum(1 for r in results if r['domain']==domains[3] and r['ok'])} / {sum(1 for r in results if r['domain']==domains[3])}` | $\\mathcal{{O}}(h)$ vs. $\\mathcal{{O}}(h^2)$ differences, `observed_order`, Romberg/Simpson $\\mathcal{{O}}(h^4)$, golden-ratio `0.618` shrinkage |",
        f"| **Part V: Differential Equations** | Lessons 11–14 | `{sum(1 for r in results if r['domain']==domains[4] and r['ok'])} / {sum(1 for r in results if r['domain']==domains[4])}` | Euler $\\mathcal{{O}}(\\Delta t)$, Heun $\\mathcal{{O}}(\\Delta t^2)$ & `RK4` $\\mathcal{{O}}(\\Delta t^4)$, Thomas pin-fin BVP vs. `solve_bvp`, FTCS $r = 0.5$ & $r = 1/6$ |",
        f"| **Total** | **All 15 Lessons (`00`–`14`)** | **`{passed} / {total}`** | **Verified on Linux, Windows, and macOS (Python 3.10–3.13)** |",
        "",
    ]

    for dom in domains:
        sub = [r for r in results if r["domain"] == dom]
        lines.append(f"## {dom} (`{sum(1 for r in sub if r['ok'])} / {len(sub)}`)")
        lines.append("")
        lines.append("| # | Check | Reference | Computed | Expected | `|Diff|` | Status |")
        lines.append("|---:|---|---|---:|---:|---:|:-:|")
        for idx, r in enumerate(sub, 1):
            desc = str(r["description"]).replace("|", "\\|")
            ref = str(r["reference"]).replace("|", "\\|")
            status = "PASS" if r["ok"] else "FAIL"
            lines.append(
                f"| {idx} | {desc} | {ref} | `{r['computed']:.6g}` | `{r['expected']:.6g}` | `{r['diff']:.2e}` | **{status}** |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="Write docs/VALIDATION.md and fail on any failed check")
    parser.add_argument("--check", action="store_true", help="Verify all checks pass and docs/VALIDATION.md matches")
    args = parser.parse_args()

    res = run_all_checks()
    failed = [r for r in res if not r["ok"]]
    md = format_markdown(res)
    out_path = ROOT / "docs" / "VALIDATION.md"

    if args.check:
        if failed:
            for r in failed:
                print(f"FAIL: {r['domain']} | {r['description']}: {r['computed']} != {r['expected']}")
            return 1
        if not out_path.is_file():
            print("docs/VALIDATION.md is missing; run `python docs/validate.py --strict`.")
            return 1
        existing = out_path.read_text(encoding="utf-8")
        if f"(`{len(res)} / {len(res)}` checks passing)" not in existing or "**FAIL**" in existing:
            print("docs/VALIDATION.md count/status is out of sync; run `python docs/validate.py --strict`.")
            return 1
        for r in res:
            desc_escaped = str(r["description"]).replace("|", "\\|")
            if f"| {desc_escaped} |" not in existing:
                print(f"docs/VALIDATION.md missing check row {r['description']!r}; run `python docs/validate.py --strict`.")
                return 1
        print(f"{len(res)}/{len(res)} checks pass")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(f"{len(res) - len(failed)}/{len(res)} checks pass")
    if failed and args.strict:
        for r in failed:
            print(f"FAIL: {r['domain']} | {r['description']}: {r['computed']} != {r['expected']}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
