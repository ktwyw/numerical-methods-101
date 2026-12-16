"""Lessons 01-02: Scalar root-finding by bisection, Newton-Raphson, and the secant method."""

from __future__ import annotations

import math


def bisection(f, a: float, b: float, tol: float = 1e-8, max_iter: int = 100) -> dict:
    """Find a root of `f(x) = 0` in `[a, b]` by repeatedly halving the sign-change bracket.

    Examples
    --------
    >>> out = bisection(lambda x: x**2 - 2.0, 1.0, 2.0, tol=1e-10)
    >>> round(out["root"], 9), out["converged"]
    (1.414213562, True)
    """
    if tol <= 0.0:
        raise ValueError("tol must be positive.")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")
    low = float(min(a, b))
    high = float(max(a, b))
    f_low = float(f(low))
    f_high = float(f(high))
    if f_low == 0.0:
        return {"root": low, "f_root": 0.0, "iterations": 0, "converged": True, "history": []}
    if f_high == 0.0:
        return {"root": high, "f_root": 0.0, "iterations": 0, "converged": True, "history": []}
    if f_low * f_high > 0.0:
        raise ValueError(f"Bracket [{low}, {high}] has no sign change: f(a)={f_low:.4g}, f(b)={f_high:.4g}.")

    history = []
    mid = 0.5 * (low + high)
    f_mid = float(f(mid))
    converged = False
    for step in range(1, max_iter + 1):
        mid = 0.5 * (low + high)
        f_mid = float(f(mid))
        half_width = 0.5 * (high - low)
        history.append((step, low, high, mid, f_mid, half_width))
        if f_mid == 0.0 or half_width <= tol:
            converged = True
            break
        if f_low * f_mid < 0.0:
            high = mid
            f_high = f_mid
        else:
            low = mid
            f_low = f_mid
    return {
        "root": mid,
        "f_root": f_mid,
        "iterations": len(history),
        "converged": converged,
        "history": history,
    }


def newton(f, df, x0: float, tol: float = 1e-10, max_iter: int = 50) -> dict:
    """Newton-Raphson root-finder `x_{k+1} = x_k - f(x_k) / f'(x_k)` with zero-slope protection.

    Examples
    --------
    >>> out = newton(lambda x: x**2 - 2.0, lambda x: 2.0 * x, x0=1.5, tol=1e-12)
    >>> round(out["root"], 12), out["iterations"] <= 5
    (1.414213562373, True)
    """
    if tol <= 0.0:
        raise ValueError("tol must be positive.")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")
    x = float(x0)
    x_scale = abs(x) if x != 0.0 else 1.0
    history = []
    converged = False
    for step in range(1, max_iter + 1):
        fx = float(f(x))
        dfx = float(df(x))
        if dfx == 0.0 or not math.isfinite(dfx) or not math.isfinite(fx / dfx):
            raise ZeroDivisionError(f"Zero or near-zero derivative f'(x) = {dfx:.3e} at step {step}, x = {x:.6g}.")
        dx = -fx / dfx
        x_next = x + dx
        history.append((step, x, fx, dfx, x_next, abs(dx)))
        x = x_next
        if abs(dx) <= tol * max(abs(x), x_scale) or abs(float(f(x))) == 0.0:
            converged = True
            break
    return {
        "root": x,
        "f_root": float(f(x)),
        "iterations": len(history),
        "converged": converged,
        "history": history,
    }


def secant(f, x0: float, x1: float, tol: float = 1e-10, max_iter: int = 50) -> dict:
    """Derivative-free secant root-finder replacing `f'(x_k)` by the chord slope between `x_{k-1}` and `x_k`.

    Examples
    --------
    >>> out = secant(lambda x: x**2 - 2.0, 1.0, 2.0, tol=1e-12)
    >>> round(out["root"], 12), out["converged"]
    (1.414213562373, True)
    """
    if tol <= 0.0:
        raise ValueError("tol must be positive.")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")
    x_prev = float(x0)
    x_curr = float(x1)
    if x_prev == x_curr:
        raise ValueError("Initial guesses x0 and x1 must be distinct.")
    x_scale = max(abs(x_prev), abs(x_curr), 1e-30)
    f_prev = float(f(x_prev))
    f_curr = float(f(x_curr))
    history = []
    converged = False
    for step in range(1, max_iter + 1):
        if f_curr == 0.0:
            converged = True
            break
        denom = f_curr - f_prev
        if denom == 0.0 or abs(denom) <= 1e-15 * max(abs(f_curr), abs(f_prev)):
            raise ZeroDivisionError(f"Horizontal secant chord (f_curr - f_prev = {denom:.3e}) at step {step}.")
        dx = -f_curr * (x_curr - x_prev) / denom
        x_next = x_curr + dx
        history.append((step, x_prev, x_curr, f_curr, x_next, abs(dx)))
        x_prev, f_prev = x_curr, f_curr
        x_curr, f_curr = x_next, float(f(x_next))
        if abs(dx) <= tol * max(abs(x_curr), x_scale) or f_curr == 0.0:
            converged = True
            break
    return {
        "root": x_curr,
        "f_root": f_curr,
        "iterations": len(history),
        "converged": converged,
        "history": history,
    }
