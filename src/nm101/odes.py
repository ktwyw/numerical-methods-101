"""Lessons 11-14: Euler, Heun (RK2), classical RK4, 1D pin-fin BVP, and 1D explicit FTCS heat conduction."""

from __future__ import annotations

import numpy as np


def euler_solve(f, t0: float, t_end: float, y0, n_steps: int) -> dict:
    """Forward Euler method `y_{k+1} = y_k + dt * f(t_k, y_k)` for scalar or vector ODEs.

    Examples
    --------
    >>> sol = euler_solve(lambda t, y: -y, 0.0, 1.0, 1.0, n_steps=1000)
    >>> round(float(sol["y"][-1]), 3)
    0.368
    """
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1.")
    dt = (float(t_end) - float(t0)) / n_steps
    y_init = np.asarray(y0, dtype=float)
    scalar = y_init.ndim == 0

    t_vals = np.zeros(n_steps + 1, dtype=float)
    t_vals[0] = float(t0)
    if scalar:
        y_vals = np.zeros(n_steps + 1, dtype=float)
        y_vals[0] = float(y_init)
        for k in range(n_steps):
            tk = t_vals[k]
            slope = float(f(tk, y_vals[k]))
            y_vals[k + 1] = y_vals[k] + dt * slope
            t_vals[k + 1] = float(t0) + (k + 1) * dt
    else:
        m = len(y_init)
        y_vals = np.zeros((n_steps + 1, m), dtype=float)
        y_vals[0, :] = y_init
        for k in range(n_steps):
            tk = t_vals[k]
            slope = np.asarray(f(tk, y_vals[k, :]), dtype=float)
            y_vals[k + 1, :] = y_vals[k, :] + dt * slope
            t_vals[k + 1] = float(t0) + (k + 1) * dt
    return {"t": t_vals, "y": y_vals, "dt": dt}


def heun_solve(f, t0: float, t_end: float, y0, n_steps: int) -> dict:
    """Heun's second-order predictor-corrector (RK2) averaging start and predicted end slopes.

    Bridges first-order `euler_solve` (`O(dt)`) and fourth-order `rk4_solve` (`O(dt^4)`).

    Examples
    --------
    >>> sol = heun_solve(lambda t, y: -y, 0.0, 1.0, 1.0, n_steps=100)
    >>> abs(float(sol["y"][-1]) - float(np.exp(-1.0))) < 1e-4
    True
    """
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1.")
    dt = (float(t_end) - float(t0)) / n_steps
    y_init = np.asarray(y0, dtype=float)
    scalar = y_init.ndim == 0

    t_vals = np.zeros(n_steps + 1, dtype=float)
    t_vals[0] = float(t0)
    if scalar:
        y_vals = np.zeros(n_steps + 1, dtype=float)
        y_vals[0] = float(y_init)
        for k in range(n_steps):
            tk = t_vals[k]
            yk = y_vals[k]
            t_next = float(t0) + (k + 1) * dt
            k1 = float(f(tk, yk))
            k2 = float(f(t_next, yk + dt * k1))
            y_vals[k + 1] = yk + 0.5 * dt * (k1 + k2)
            t_vals[k + 1] = t_next
    else:
        m = len(y_init)
        y_vals = np.zeros((n_steps + 1, m), dtype=float)
        y_vals[0, :] = y_init
        for k in range(n_steps):
            tk = t_vals[k]
            yk = y_vals[k, :]
            t_next = float(t0) + (k + 1) * dt
            k1 = np.asarray(f(tk, yk), dtype=float)
            k2 = np.asarray(f(t_next, yk + dt * k1), dtype=float)
            y_vals[k + 1, :] = yk + 0.5 * dt * (k1 + k2)
            t_vals[k + 1] = t_next
    return {"t": t_vals, "y": y_vals, "dt": dt}


def rk4_solve(f, t0: float, t_end: float, y0, n_steps: int) -> dict:
    """Classical fourth-order Runge-Kutta (RK4) integrator using four weighted slope evaluations per step.

    Examples
    --------
    >>> sol = rk4_solve(lambda t, y: -y, 0.0, 1.0, 1.0, n_steps=20)
    >>> abs(float(sol["y"][-1]) - float(np.exp(-1.0))) < 1e-7
    True
    """
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1.")
    dt = (float(t_end) - float(t0)) / n_steps
    y_init = np.asarray(y0, dtype=float)
    scalar = y_init.ndim == 0

    t_vals = np.zeros(n_steps + 1, dtype=float)
    t_vals[0] = float(t0)
    if scalar:
        y_vals = np.zeros(n_steps + 1, dtype=float)
        y_vals[0] = float(y_init)
        for k in range(n_steps):
            tk = t_vals[k]
            yk = y_vals[k]
            k1 = float(f(tk, yk))
            k2 = float(f(tk + 0.5 * dt, yk + 0.5 * dt * k1))
            k3 = float(f(tk + 0.5 * dt, yk + 0.5 * dt * k2))
            k4 = float(f(tk + dt, yk + dt * k3))
            y_vals[k + 1] = yk + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            t_vals[k + 1] = float(t0) + (k + 1) * dt
    else:
        m = len(y_init)
        y_vals = np.zeros((n_steps + 1, m), dtype=float)
        y_vals[0, :] = y_init
        for k in range(n_steps):
            tk = t_vals[k]
            yk = y_vals[k, :]
            k1 = np.asarray(f(tk, yk), dtype=float)
            k2 = np.asarray(f(tk + 0.5 * dt, yk + 0.5 * dt * k1), dtype=float)
            k3 = np.asarray(f(tk + 0.5 * dt, yk + 0.5 * dt * k2), dtype=float)
            k4 = np.asarray(f(tk + dt, yk + dt * k3), dtype=float)
            y_vals[k + 1, :] = yk + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            t_vals[k + 1] = float(t0) + (k + 1) * dt
    return {"t": t_vals, "y": y_vals, "dt": dt}


def tridiagonal_solve(lower, diag, upper, rhs) -> np.ndarray:
    """Thomas algorithm for a tridiagonal system in `O(n)` plain loops (no zero entries stored).

    Examples
    --------
    >>> tridiagonal_solve([-1.0, -1.0], [2.0, 2.0, 2.0], [-1.0, -1.0], [1.0, 0.0, 1.0]).round(12).tolist()
    [1.0, 1.0, 1.0]
    """
    a = np.array(lower, dtype=float, copy=True)  # length n - 1
    d = np.array(diag, dtype=float, copy=True)   # length n
    c = np.array(upper, dtype=float, copy=True)  # length n - 1
    b = np.array(rhs, dtype=float, copy=True)    # length n
    if d.ndim != 1 or len(d) < 1:
        raise ValueError("diag must be a non-empty 1D array.")
    n = len(d)
    if b.shape != (n,) or a.shape != (n - 1,) or c.shape != (n - 1,):
        raise ValueError("Incompatible tridiagonal vector lengths.")
    # Forward sweep eliminating sub-diagonal `a`
    for i in range(1, n):
        if d[i - 1] == 0.0:
            raise ZeroDivisionError(f"Zero tridiagonal pivot at row {i - 1}.")
        factor = a[i - 1] / d[i - 1]
        d[i] = d[i] - factor * c[i - 1]
        b[i] = b[i] - factor * b[i - 1]
    if d[n - 1] == 0.0:
        raise ZeroDivisionError("Zero tridiagonal pivot at final row.")
    # Back-substitution
    x = np.zeros(n, dtype=float)
    x[n - 1] = b[n - 1] / d[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = (b[i] - c[i] * x[i + 1]) / d[i]
    return x


def pin_fin_bvp(
    length: float,
    n_intervals: int,
    m_param: float,
    t_base: float,
    t_ambient: float,
    t_tip: float | None = None,
) -> dict:
    """Solve `d^2 T / dx^2 - m^2 (T - T_ambient) = 0` on `[0, L]` by second-order central finite differences.

    If `t_tip` is `None`, an insulated tip `dT/dx(L) = 0` is enforced via the ghost-node symmetry `T_{N+1} = T_{N-1}`.
    Otherwise a prescribed tip temperature `T(L) = t_tip` is enforced.

    Examples
    --------
    >>> fin = pin_fin_bvp(length=1.0, n_intervals=4, m_param=0.0, t_base=100.0, t_ambient=20.0, t_tip=20.0)
    >>> fin["T"].round(6).tolist()
    [100.0, 80.0, 60.0, 40.0, 20.0]
    """
    if length <= 0.0 or n_intervals < 2:
        raise ValueError("length must be positive and n_intervals must be at least 2.")
    if m_param < 0.0:
        raise ValueError("Fin parameter m_param must be non-negative.")
    dx = float(length) / n_intervals
    x = np.linspace(0.0, float(length), n_intervals + 1)
    diag_coeff = 2.0 + (float(m_param) * dx) ** 2
    rhs_const = ((float(m_param) * dx) ** 2) * float(t_ambient)

    if t_tip is not None:
        # Unknowns are interior nodes i = 1 .. N - 1
        m_int = n_intervals - 1
        lower = -np.ones(m_int - 1, dtype=float)
        diag = np.full(m_int, diag_coeff, dtype=float)
        upper = -np.ones(m_int - 1, dtype=float)
        rhs = np.full(m_int, rhs_const, dtype=float)
        rhs[0] += float(t_base)
        rhs[-1] += float(t_tip)
        t_interior = tridiagonal_solve(lower, diag, upper, rhs)
        t_all = np.zeros(n_intervals + 1, dtype=float)
        t_all[0] = float(t_base)
        t_all[1:-1] = t_interior
        t_all[-1] = float(t_tip)
    else:
        # Unknowns are nodes i = 1 .. N (insulated tip uses ghost node T_{N+1} = T_{N-1} -> -2 T_{N-1} + diag_coeff T_N)
        m_unk = n_intervals
        lower = -np.ones(m_unk - 1, dtype=float)
        lower[-1] = -2.0
        diag = np.full(m_unk, diag_coeff, dtype=float)
        upper = -np.ones(m_unk - 1, dtype=float)
        rhs = np.full(m_unk, rhs_const, dtype=float)
        rhs[0] += float(t_base)
        t_unk = tridiagonal_solve(lower, diag, upper, rhs)
        t_all = np.zeros(n_intervals + 1, dtype=float)
        t_all[0] = float(t_base)
        t_all[1:] = t_unk
    return {"x": x, "T": t_all, "dx": dx}


def heat_rod_ftcs(
    alpha: float,
    length: float,
    nx: int,
    dt: float,
    n_steps: int,
    t_left: float,
    t_right: float,
    t_init,
) -> dict:
    """Explicit Forward-Time Central-Space (FTCS) 1D transient heat conduction `dT/dt = alpha d^2 T / dx^2`.

    Stable when the dimensionless Fourier mesh number `r = alpha * dt / dx^2 <= 0.5`.

    Examples
    --------
    >>> rod = heat_rod_ftcs(alpha=1.0, length=1.0, nx=4, dt=0.02, n_steps=5, t_left=100.0, t_right=0.0, t_init=0.0)
    >>> round(rod["fourier_r"], 4), bool(np.all((rod["T"] >= 0.0) & (rod["T"] <= 100.0)))
    (0.32, True)
    """
    if alpha <= 0.0 or length <= 0.0 or dt <= 0.0:
        raise ValueError("alpha, length, and dt must be positive.")
    if nx < 2 or n_steps < 1:
        raise ValueError("nx must be >= 2 and n_steps must be >= 1.")
    dx = float(length) / nx
    r = float(alpha) * float(dt) / (dx * dx)
    x = np.linspace(0.0, float(length), nx + 1)
    t_vals = np.linspace(0.0, n_steps * float(dt), n_steps + 1)

    history = np.zeros((n_steps + 1, nx + 1), dtype=float)
    if callable(t_init):
        for i in range(nx + 1):
            history[0, i] = float(t_init(x[i]))
    else:
        arr = np.asarray(t_init, dtype=float)
        if arr.ndim == 0:
            history[0, :] = float(arr)
        else:
            if len(arr) != nx + 1:
                raise ValueError("Array t_init must have length nx + 1.")
            history[0, :] = arr
    history[0, 0] = float(t_left)
    history[0, nx] = float(t_right)

    for step in range(n_steps):
        t_old = history[step, :]
        t_new = history[step + 1, :]
        t_new[0] = float(t_left)
        t_new[nx] = float(t_right)
        for i in range(1, nx):
            t_new[i] = t_old[i] + r * (t_old[i - 1] - 2.0 * t_old[i] + t_old[i + 1])
    return {"x": x, "t": t_vals, "T": history, "dx": dx, "dt": float(dt), "fourier_r": r}
