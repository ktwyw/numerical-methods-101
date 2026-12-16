"""Lessons 06-07: Straight-line and polynomial least-squares fitting, piecewise linear, and natural cubic splines."""

from __future__ import annotations

import numpy as np

from .linear import gaussian_elimination_pivoting


def r_squared(y_true, y_pred) -> float:
    """Coefficient of determination R^2 = 1 - SS_res / SS_tot computed by a plain loop."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    n = len(yt)
    if n < 2 or len(yp) != n:
        raise ValueError("y_true and y_pred must have equal length >= 2.")
    y_mean = float(np.sum(yt) / n)
    ss_res = 0.0
    ss_tot = 0.0
    for i in range(n):
        ss_res += (yt[i] - yp[i]) ** 2
        ss_tot += (yt[i] - y_mean) ** 2
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return float(1.0 - ss_res / ss_tot)


def linear_regression(x, y) -> dict:
    """Fit y_hat = intercept + slope * x using explicit summation loops (centered around x_mean, y_mean)."""
    xs = np.asarray(x, dtype=float)
    ys = np.asarray(y, dtype=float)
    n = len(xs)
    if n < 2 or len(ys) != n:
        raise ValueError("x and y must have equal length >= 2.")
    sum_x = 0.0
    sum_y = 0.0
    for i in range(n):
        sum_x += xs[i]
        sum_y += ys[i]
    x_mean = sum_x / n
    y_mean = sum_y / n

    s_xx = 0.0
    s_xy = 0.0
    for i in range(n):
        dx = xs[i] - x_mean
        dy = ys[i] - y_mean
        s_xx += dx * dx
        s_xy += dx * dy
    if s_xx == 0.0:
        raise ValueError("All x values are identical; straight-line slope is undefined.")
    slope = s_xy / s_xx
    intercept = y_mean - slope * x_mean
    y_hat = intercept + slope * xs
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": r_squared(ys, y_hat),
        "y_fit": y_hat,
    }


def polynomial_fit(x, y, degree: int = 2) -> dict:
    """Low-degree polynomial least squares y_hat = c_0 + c_1 x + ... + c_m x^m via normal equations (degree <= 4)."""
    xs = np.asarray(x, dtype=float)
    ys = np.asarray(y, dtype=float)
    n = len(xs)
    if degree < 0:
        raise ValueError("degree must be non-negative.")
    if n <= degree:
        raise ValueError("Number of data points must exceed polynomial degree.")
    m = degree + 1
    G = np.zeros((m, m), dtype=float)
    rhs = np.zeros(m, dtype=float)
    for row in range(m):
        for col in range(m):
            s = 0.0
            power = row + col
            for i in range(n):
                s += xs[i] ** power
            G[row, col] = s
        b_val = 0.0
        for i in range(n):
            b_val += ys[i] * (xs[i] ** row)
        rhs[row] = b_val
    coeffs = gaussian_elimination_pivoting(G, rhs)  # ascending powers [c_0, c_1, ..., c_m]
    y_hat = evaluate_polynomial(coeffs, xs)
    return {"coeffs": coeffs, "r2": r_squared(ys, y_hat), "y_fit": y_hat}


def evaluate_polynomial(coeffs, x_eval) -> np.ndarray:
    """Evaluate c_0 + c_1 x + ... + c_m x^m using Horner's nested loop."""
    cs = np.asarray(coeffs, dtype=float)
    xe = np.asarray(x_eval, dtype=float)
    scalar = xe.ndim == 0
    pts = np.atleast_1d(xe)
    out = np.zeros_like(pts, dtype=float)
    for idx in range(len(pts)):
        val = 0.0
        for k in range(len(cs) - 1, -1, -1):
            val = val * pts[idx] + cs[k]
        out[idx] = val
    return float(out[0]) if scalar else out


def _validate_knots(x_knots, y_knots) -> tuple[np.ndarray, np.ndarray]:
    xk = np.asarray(x_knots, dtype=float)
    yk = np.asarray(y_knots, dtype=float)
    if xk.ndim != 1 or yk.ndim != 1 or len(xk) != len(yk) or len(xk) < 2:
        raise ValueError("x_knots and y_knots must be 1D arrays of equal length >= 2.")
    for i in range(len(xk) - 1):
        if xk[i + 1] <= xk[i]:
            raise ValueError("x_knots must be strictly increasing.")
    return xk, yk


def _find_panel(xk: np.ndarray, xq: float) -> int:
    """Find panel index i in 0..n-2 containing xq (clamped to end panels only at exact endpoints)."""
    if xq < xk[0] or xq > xk[-1]:
        raise ValueError(f"Query point {xq} lies outside interpolation domain [{xk[0]}, {xk[-1]}].")
    n = len(xk)
    for i in range(n - 1):
        if xk[i] <= xq <= xk[i + 1]:
            return i
    return n - 2


def piecewise_linear(x_knots, y_knots, x_query):
    """Connect adjacent data points with straight-line segments (table lookup without overshoot)."""
    xk, yk = _validate_knots(x_knots, y_knots)
    xq_arr = np.asarray(x_query, dtype=float)
    scalar = xq_arr.ndim == 0
    pts = np.atleast_1d(xq_arr)
    out = np.zeros_like(pts, dtype=float)
    for idx in range(len(pts)):
        i = _find_panel(xk, float(pts[idx]))
        slope = (yk[i + 1] - yk[i]) / (xk[i + 1] - xk[i])
        out[idx] = yk[i] + slope * (pts[idx] - xk[i])
    return float(out[0]) if scalar else out


def natural_cubic_spline(x_knots, y_knots, x_query):
    """Evaluate a C^2 natural cubic spline (zero curvature S''(x_0) = S''(x_{n-1}) = 0 at the endpoints)."""
    xk, yk = _validate_knots(x_knots, y_knots)
    n = len(xk)
    if n == 2:
        return piecewise_linear(xk, yk, x_query)
    h = np.zeros(n - 1, dtype=float)
    for i in range(n - 1):
        h[i] = xk[i + 1] - xk[i]

    # Assemble linear system for second derivatives M_0, M_1, ..., M_{n-1}
    A = np.zeros((n, n), dtype=float)
    rhs = np.zeros(n, dtype=float)
    A[0, 0] = 1.0
    A[n - 1, n - 1] = 1.0
    for i in range(1, n - 1):
        A[i, i - 1] = h[i - 1]
        A[i, i] = 2.0 * (h[i - 1] + h[i])
        A[i, i + 1] = h[i]
        slope_right = (yk[i + 1] - yk[i]) / h[i]
        slope_left = (yk[i] - yk[i - 1]) / h[i - 1]
        rhs[i] = 6.0 * (slope_right - slope_left)
    M = gaussian_elimination_pivoting(A, rhs)

    xq_arr = np.asarray(x_query, dtype=float)
    scalar = xq_arr.ndim == 0
    pts = np.atleast_1d(xq_arr)
    out = np.zeros_like(pts, dtype=float)
    for idx in range(len(pts)):
        xq = float(pts[idx])
        i = _find_panel(xk, xq)
        dx_r = xk[i + 1] - xq
        dx_l = xq - xk[i]
        hi = h[i]
        term1 = M[i] * (dx_r**3) / (6.0 * hi)
        term2 = M[i + 1] * (dx_l**3) / (6.0 * hi)
        term3 = (yk[i] - M[i] * hi * hi / 6.0) * (dx_r / hi)
        term4 = (yk[i + 1] - M[i + 1] * hi * hi / 6.0) * (dx_l / hi)
        out[idx] = term1 + term2 + term3 + term4
    return float(out[0]) if scalar else out
