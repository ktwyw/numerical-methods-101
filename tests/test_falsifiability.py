"""Falsifiability, physical invariance, symmetry, conservation, and 3-level convergence-order tests for `nm101`."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nm101 import calculus, errors, fitting, linear, odes, roots

ROOT = Path(__file__).resolve().parents[1]


def test_pure_numpy_import_isolation_in_fresh_interpreter():
    """Importing `nm101` and its 7 numerical submodules must never load `matplotlib` or `scipy`."""
    code = (
        "import sys; import nm101; "
        "from nm101 import calculus, datasets, errors, fitting, linear, odes, roots; "
        "assert 'matplotlib' not in sys.modules, 'matplotlib eagerly imported'; "
        "assert 'scipy' not in sys.modules, 'scipy eagerly imported'"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_unit_scale_invariance_across_solvers(scale: float):
    """Changing physical units by 10^{+-6} (mm <-> km, Pa <-> TPa) must scale outputs covariantly."""
    # 1. Quadratic roots under domain scaling x -> scale * x: a (x/s)^2 + b (x/s) + c = 0 => a x^2 + (b s) x + (c s^2) = 0
    r1_base, r2_base = errors.quadratic_roots_safe(1.0, 1.0e5, -2.0)
    r1_sc, r2_sc = errors.quadratic_roots_safe(1.0, 1.0e5 * scale, -2.0 * (scale**2))
    assert math.isclose(r1_sc, r1_base * scale, rel_tol=1e-13)
    assert math.isclose(r2_sc, r2_base * scale, rel_tol=1e-13)

    # 2. Bisection, Newton, Secant under root scaling
    target = 1.7320508075688772 * scale
    rb = roots.bisection(lambda x: x * x - 3.0 * (scale**2), 1.0 * scale, 2.5 * scale, tol=1e-12 * scale)
    rn = roots.newton(lambda x: x * x - 3.0 * (scale**2), lambda x: 2.0 * x, 2.0 * scale, tol=1e-12)
    rs = roots.secant(lambda x: x * x - 3.0 * (scale**2), 1.2 * scale, 2.2 * scale, tol=1e-12)
    assert abs(rb["root"] - target) <= 2e-12 * scale
    assert abs(rn["root"] - target) <= 1e-12 * scale
    assert abs(rs["root"] - target) <= 1e-12 * scale

    # 3. Linear systems (Pivoting, Jacobi, Gauss-Seidel, SOR): A (scale * x) = scale * b
    A = np.array([[5.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 5.0]])
    b = np.array([9.0, 4.0, 6.0])
    x_ref = linear.gaussian_elimination_pivoting(A, b) * scale
    assert np.allclose(linear.gaussian_elimination_pivoting(A, b * scale), x_ref, rtol=1e-13)
    assert np.allclose(linear.jacobi(A, b * scale, tol=1e-11)["x"], x_ref, rtol=1e-9)
    assert np.allclose(linear.gauss_seidel(A, b * scale, tol=1e-11)["x"], x_ref, rtol=1e-9)
    assert np.allclose(linear.sor(A, b * scale, omega=1.15, tol=1e-11)["x"], x_ref, rtol=1e-9)

    # 4. Linear regression under x -> scale * x, y -> (1/scale) * y: slope scales by 1 / scale^2
    xs = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    ys = 2.5 + 1.75 * xs
    fit_sc = fitting.linear_regression(xs * scale, ys / scale)
    assert math.isclose(fit_sc["slope"], 1.75 / (scale**2), rel_tol=1e-13)
    assert math.isclose(fit_sc["intercept"], 2.5 / scale, rel_tol=1e-13)
    assert math.isclose(fit_sc["r2"], 1.0, rel_tol=1e-14)

    # 5. Golden-section minimization under dimensionless coordinate rescaling x -> scale * x: f(x / scale)
    gm = calculus.golden_section_min(lambda x: ((x / scale) - 2.2) ** 2 + 5.0, 0.0, 4.0 * scale, tol=1e-10 * scale)
    assert abs(gm["x_min"] - 2.2 * scale) <= 1e-7 * scale


@pytest.mark.parametrize("angle_deg", [37.0, 45.0, 128.0])
def test_2d_frame_rotation_invariance_of_linear_algebra(angle_deg: float):
    """Rotating a 2D force balance by an arbitrary angle preserves both cond_2(A) and the solution vector."""
    th = math.radians(angle_deg)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    A = np.array([[3.2, -1.1], [0.7, 2.4]])
    b = np.array([5.5, -1.8])

    x_orig = linear.gaussian_elimination_pivoting(A, b)
    x_left_rot = linear.gaussian_elimination_pivoting(R @ A, R @ b)
    assert np.allclose(x_left_rot, x_orig, atol=1e-14)

    # Full tensor transformation (R A R^T)(R x) = R b
    x_frame_rot = linear.gaussian_elimination_pivoting(R @ A @ R.T, R @ b)
    assert np.allclose(x_frame_rot, R @ x_orig, atol=1e-14)
    assert math.isclose(linear.condition_number_2(R @ A @ R.T), linear.condition_number_2(A), rel_tol=1e-13)


def test_odd_even_parity_and_translation_symmetries():
    """Verify exact odd/even sign parity and coordinate-shift invariance across root, spline, calculus, and ODE solvers."""
    # Odd root symmetry: root of f(-x) on [-b, -a] is -root of f(x) on [a, b]
    f_odd = lambda x: x**3 + 0.5 * x - 1.2
    r_pos = roots.bisection(lambda x: f_odd(x), 0.0, 2.0, tol=1e-12)["root"]
    r_neg = roots.bisection(lambda x: -f_odd(-x), -2.0, 0.0, tol=1e-12)["root"]
    assert math.isclose(r_neg, -r_pos, abs_tol=2e-12)

    # Central difference of an even function at x = 0 is identically 0; second_diff of an odd function at x = 0 is 0
    assert abs(calculus.central_diff(math.cos, 0.0, 1e-3)) == 0.0
    assert abs(calculus.second_diff(math.sin, 0.0, 1e-3)) == 0.0
    # Forward vs backward mirror symmetry on even function f(-x) == f(x): D_fwd(x0) == -D_bwd(-x0)
    assert math.isclose(
        calculus.forward_diff(math.cos, 0.7, 1e-3),
        -calculus.backward_diff(math.cos, -0.7, 1e-3),
        rel_tol=1e-13,
    )

    # Odd function integral over symmetric [-L, +L] vanishes identically for both Trapezoid and Simpson
    assert abs(calculus.trapezoid_rule(lambda x: x**3 + math.sin(x), -1.5, 1.5, 12)) < 1e-14
    assert abs(calculus.simpson_rule(lambda x: x**5 + math.sin(2.0 * x), -1.5, 1.5, 12)) < 1e-14

    # Natural cubic spline shift invariance: shifting x_knots and x_query by +10^5 leaves S(x) unchanged
    xk = np.array([0.0, 1.0, 2.5, 4.0, 6.0])
    yk = np.sin(xk)
    xq = np.linspace(0.0, 6.0, 31)
    assert np.allclose(
        fitting.natural_cubic_spline(xk + 1e5, yk, xq + 1e5),
        fitting.natural_cubic_spline(xk, yk, xq),
        atol=1e-11,
    )

    # Autonomous ODE time-translation invariance: integrating [t0, t0 + T] equals integrating [0, T]
    ode_fn = lambda t, y: -0.6 * y + 0.2
    sol_0 = odes.rk4_solve(ode_fn, 0.0, 3.0, 2.5, 60)["y"]
    sol_shift = odes.rk4_solve(ode_fn, 100.0, 103.0, 2.5, 60)["y"]
    assert np.allclose(sol_0, sol_shift, atol=1e-14)


def test_three_level_grid_convergence_orders():
    """Verify empirical convergence orders p across 3 nested grid levels (N, 2N, 4N) for every discretized solver."""
    # 1. Forward difference O(h) vs central difference O(h^2) vs second difference O(h^2)
    ef = [abs(calculus.forward_diff(math.exp, 1.2, h) - math.exp(1.2)) for h in (0.04, 0.02, 0.01)]
    ec = [abs(calculus.central_diff(math.exp, 1.2, h) - math.exp(1.2)) for h in (0.08, 0.04, 0.02)]
    es = [abs(calculus.second_diff(math.exp, 1.2, h) - math.exp(1.2)) for h in (0.08, 0.04, 0.02)]
    assert 0.98 < calculus.observed_order(ef[1], ef[2]) < 1.02
    assert 1.99 < calculus.observed_order(ec[1], ec[2]) < 2.01
    assert 1.99 < calculus.observed_order(es[1], es[2]) < 2.01

    # 2. Trapezoid O(h^2) vs Simpson O(h^4)
    et = [abs(calculus.trapezoid_rule(math.exp, 0.0, 1.0, n) - (math.e - 1.0)) for n in (16, 32, 64)]
    esi = [abs(calculus.simpson_rule(math.exp, 0.0, 1.0, n) - (math.e - 1.0)) for n in (8, 16, 32)]
    assert 1.99 < calculus.observed_order(et[1], et[2]) < 2.01
    assert 3.98 < calculus.observed_order(esi[1], esi[2]) < 4.02

    # 3. Piecewise linear O(h^2) vs natural cubic spline O(h^4) on sin([0, pi])
    xq = np.linspace(0.0, math.pi, 401)
    yq = np.sin(xq)
    elin = [float(np.max(np.abs(fitting.piecewise_linear(np.linspace(0, math.pi, n + 1), np.sin(np.linspace(0, math.pi, n + 1)), xq) - yq))) for n in (16, 32, 64)]
    espl = [float(np.max(np.abs(fitting.natural_cubic_spline(np.linspace(0, math.pi, n + 1), np.sin(np.linspace(0, math.pi, n + 1)), xq) - yq))) for n in (16, 32, 64)]
    assert 1.95 < calculus.observed_order(elin[1], elin[2]) < 2.05
    assert 3.95 < calculus.observed_order(espl[1], espl[2]) < 4.05

    # 4. ODE hierarchy: Euler O(dt) vs Heun RK2 O(dt^2) vs Classical RK4 O(dt^4)
    rhs = lambda t, y: -0.7 * y
    y_ex = math.exp(-0.7 * 2.0)
    eeu = [abs(odes.euler_solve(rhs, 0.0, 2.0, 1.0, n)["y"][-1] - y_ex) for n in (40, 80, 160)]
    erk2 = [abs(odes.heun_solve(rhs, 0.0, 2.0, 1.0, n)["y"][-1] - y_ex) for n in (20, 40, 80)]
    erk4 = [abs(odes.rk4_solve(rhs, 0.0, 2.0, 1.0, n)["y"][-1] - y_ex) for n in (20, 40, 80)]
    assert 0.98 < calculus.observed_order(eeu[1], eeu[2]) < 1.02
    assert 1.98 < calculus.observed_order(erk2[1], erk2[2]) < 2.03
    assert 3.98 < calculus.observed_order(erk4[1], erk4[2]) < 4.04

    # 5. Pin-fin BVP O(dx^2) on both full-domain and interior nodes
    m_val = 10.0
    fin_true = lambda x: 25.0 + 75.0 * np.cosh(m_val * (0.10 - x)) / math.cosh(m_val * 0.10)
    eb_full, eb_int = [], []
    for n in (16, 32, 64):
        sol = odes.pin_fin_bvp(0.10, n, m_val, 100.0, 25.0)
        err_vec = np.abs(sol["T"] - fin_true(sol["x"]))
        eb_full.append(float(np.max(err_vec)))
        eb_int.append(float(np.max(err_vec[1:-1])))
    assert 1.98 < calculus.observed_order(eb_full[1], eb_full[2]) < 2.02
    assert 1.98 < calculus.observed_order(eb_int[1], eb_int[2]) < 2.02

    # 6. 1D Heat PDE FTCS at fixed Fourier r = 0.25 (dt proportional to dx^2 -> O(dx^2))
    alpha, L = 4.0e-6, 0.20
    t_end = 100.0
    epde = []
    for nx in (10, 20, 40):
        dx = L / nx
        dt = 0.25 * dx * dx / alpha
        n_steps = round(t_end / dt)
        sim = odes.heat_rod_ftcs(alpha, L, nx=nx, dt=dt, n_steps=n_steps, t_left=0.0, t_right=0.0, t_init=lambda x: 100.0 * math.sin(math.pi * x / L))
        exact = 100.0 * np.sin(math.pi * sim["x"] / L) * math.exp(-alpha * (math.pi / L) ** 2 * sim["t"][-1])
        epde.append(float(np.max(np.abs(sim["T"][-1] - exact))))
    assert 1.95 < calculus.observed_order(epde[1], epde[2]) < 2.05


def test_conservation_laws_and_discrete_maximum_principles():
    """Verify linear conservation in Euler/Heun/RK4 and discrete maximum/monotonicity bounds in BVP and FTCS PDE."""
    # Closed 3-compartment chemical system preserves C_A + C_B + C_C = const across Euler, Heun, and RK4
    rates = lambda t, c: np.array([-0.9 * c[0] + 0.1 * c[1], 0.9 * c[0] - 0.4 * c[1], 0.3 * c[1]])
    c0 = np.array([1.2, 0.3, 0.5])
    for solver in (odes.euler_solve, odes.heun_solve, odes.rk4_solve):
        out = solver(rates, 0.0, 5.0, c0, n_steps=50)["y"]
        assert np.allclose(out.sum(axis=1), 2.0, atol=1e-13)

    # Pin-fin BVP satisfies T_ambient <= T(x) <= T_base and monotone decrease from base to insulated tip
    fin = odes.pin_fin_bvp(0.15, 30, 12.0, t_base=120.0, t_ambient=20.0, t_tip=None)
    assert np.all((fin["T"] >= 20.0) & (fin["T"] <= 120.0))
    assert np.all(np.diff(fin["T"]) <= 1e-12)

    # Explicit FTCS heat rod with r <= 0.5 never creates new extrema outside initial/boundary range [T_min, T_max]
    rod = odes.heat_rod_ftcs(
        alpha=1.0e-5,
        length=0.5,
        nx=25,
        dt=0.45 * ((0.5 / 25) ** 2) / 1.0e-5,
        n_steps=80,
        t_left=20.0,
        t_right=60.0,
        t_init=lambda x: 20.0 + 70.0 * math.sin(math.pi * x / 0.5),
    )
    assert float(np.min(rod["T"])) >= 20.0 - 1e-12
    assert float(np.max(rod["T"])) <= 90.0 + 1e-12
