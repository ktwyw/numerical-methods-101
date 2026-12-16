"""Lessons 08-10: Finite-difference derivatives, trapezoid & Simpson integration, and golden-section 1D optimization."""

from __future__ import annotations

import math

import numpy as np


def forward_diff(f, x: float, h: float) -> float:
    """First-order forward difference (f(x + h) - f(x)) / h."""
    if h == 0.0:
        raise ValueError("Step size h must be nonzero.")
    return float((f(x + h) - f(x)) / h)


def backward_diff(f, x: float, h: float) -> float:
    """First-order backward difference (f(x) - f(x - h)) / h."""
    if h == 0.0:
        raise ValueError("Step size h must be nonzero.")
    return float((f(x) - f(x - h)) / h)


def central_diff(f, x: float, h: float) -> float:
    """Second-order central difference (f(x + h) - f(x - h)) / (2 h)."""
    if h == 0.0:
        raise ValueError("Step size h must be nonzero.")
    return float((f(x + h) - f(x - h)) / (2.0 * h))


def second_diff(f, x: float, h: float) -> float:
    """Second-order central second derivative (f(x + h) - 2 f(x) + f(x - h)) / h^2."""
    if h == 0.0:
        raise ValueError("Step size h must be nonzero.")
    return float((f(x + h) - 2.0 * f(x) + f(x - h)) / (h * h))


def discrete_derivative(x_nodes, y_nodes) -> np.ndarray:
    """Estimate dy/dx at uniformly spaced sensor locations using one-sided ends and central interiors."""
    xs = np.asarray(x_nodes, dtype=float)
    ys = np.asarray(y_nodes, dtype=float)
    n = len(xs)
    if n < 2 or len(ys) != n:
        raise ValueError("x_nodes and y_nodes must have equal length >= 2.")
    h = xs[1] - xs[0]
    if h == 0.0:
        raise ValueError("Grid spacing must be nonzero.")
    for i in range(n - 1):
        if abs((xs[i + 1] - xs[i]) - h) > 1e-10 * abs(h):
            raise ValueError("discrete_derivative requires uniformly spaced x_nodes.")
    dydx = np.zeros(n, dtype=float)
    dydx[0] = (ys[1] - ys[0]) / h
    for i in range(1, n - 1):
        dydx[i] = (ys[i + 1] - ys[i - 1]) / (2.0 * h)
    dydx[n - 1] = (ys[n - 1] - ys[n - 2]) / h
    return dydx


def trapezoid_rule(f, a: float, b: float, n: int) -> float:
    """Composite trapezoidal rule over [a, b] divided into `n` equal panels using a plain `for` loop."""
    if n < 1:
        raise ValueError("Number of panels n must be at least 1.")
    h = (b - a) / n
    total = 0.5 * (float(f(a)) + float(f(b)))
    for i in range(1, n):
        xi = a + i * h
        total += float(f(xi))
    return float(h * total)


def trapezoid_table(x_nodes, y_nodes) -> float:
    """Sum trapezoid areas 0.5 * (y[i] + y[i+1]) * (x[i+1] - x[i]) over tabulated measurements."""
    xs = np.asarray(x_nodes, dtype=float)
    ys = np.asarray(y_nodes, dtype=float)
    n = len(xs)
    if n < 2 or len(ys) != n:
        raise ValueError("x_nodes and y_nodes must have equal length >= 2.")
    area = 0.0
    for i in range(n - 1):
        dx = xs[i + 1] - xs[i]
        area += 0.5 * (ys[i] + ys[i + 1]) * dx
    return float(area)


def simpson_rule(f, a: float, b: float, n: int) -> float:
    """Composite Simpson's 1/3 rule over `n` equal panels (`n` must be an even positive integer)."""
    if n < 2 or n % 2 != 0:
        raise ValueError("Simpson's 1/3 rule requires an even number of panels n >= 2.")
    h = (b - a) / n
    total = float(f(a)) + float(f(b))
    for i in range(1, n):
        xi = a + i * h
        weight = 4.0 if (i % 2 == 1) else 2.0
        total += weight * float(f(xi))
    return float((h / 3.0) * total)


def simpson_table(x_nodes, y_nodes) -> float:
    """Composite Simpson's 1/3 rule on uniformly spaced tabulated data with an odd number of points (even panels)."""
    xs = np.asarray(x_nodes, dtype=float)
    ys = np.asarray(y_nodes, dtype=float)
    n_pts = len(xs)
    n_panels = n_pts - 1
    if n_pts < 3 or len(ys) != n_pts or n_panels % 2 != 0:
        raise ValueError("simpson_table requires an odd number of points >= 3 (even number of panels).")
    h = xs[1] - xs[0]
    for i in range(n_panels):
        if abs((xs[i + 1] - xs[i]) - h) > 1e-10 * abs(h):
            raise ValueError("simpson_table requires uniformly spaced x_nodes.")
    total = ys[0] + ys[-1]
    for i in range(1, n_panels):
        weight = 4.0 if (i % 2 == 1) else 2.0
        total += weight * ys[i]
    return float((h / 3.0) * total)


def golden_section_min(f, a: float, b: float, tol: float = 1e-8, max_iter: int = 100) -> dict:
    """Minimize a unimodal 1D function f(x) on [a, b] without derivatives by golden-ratio bracket shrinkage."""
    if tol <= 0.0:
        raise ValueError("tol must be positive.")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")
    low = float(min(a, b))
    high = float(max(a, b))
    if low == high:
        return {"x_min": low, "f_min": float(f(low)), "iterations": 0, "converged": True, "history": []}

    phi_ratio = 0.5 * (math.sqrt(5.0) - 1.0)  # ~0.6180339887
    x1 = high - phi_ratio * (high - low)
    x2 = low + phi_ratio * (high - low)
    f1 = float(f(x1))
    f2 = float(f(x2))

    history = []
    converged = False
    for step in range(1, max_iter + 1):
        width = high - low
        history.append((step, low, high, 0.5 * (low + high), width))
        if width <= tol:
            converged = True
            break
        if f1 < f2:
            high = x2
            x2, f2 = x1, f1
            x1 = high - phi_ratio * (high - low)
            f1 = float(f(x1))
        else:
            low = x1
            x1, f1 = x2, f2
            x2 = low + phi_ratio * (high - low)
            f2 = float(f(x2))
    x_min = 0.5 * (low + high)
    return {
        "x_min": x_min,
        "f_min": float(f(x_min)),
        "iterations": len(history),
        "converged": converged,
        "history": history,
    }
