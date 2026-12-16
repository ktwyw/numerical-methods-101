"""Lesson 00: Floating-point rounding, relative error, Taylor truncation, and cancellation-safe formulas."""

from __future__ import annotations

import math


def machine_eps_loop() -> float:
    """Find machine epsilon by repeatedly halving `eps` until `1.0 + eps / 2.0 == 1.0`."""
    eps = 1.0
    while 1.0 + eps / 2.0 > 1.0:
        eps = eps / 2.0
    return eps


def round_sig(x: float, sig: int = 4) -> float:
    """Round a nonzero scalar `x` to `sig` significant decimal digits (simulating pocket-calculator rounding)."""
    if sig < 1:
        raise ValueError("sig must be at least 1.")
    if x == 0.0:
        return 0.0
    exponent = math.floor(math.log10(abs(x)))
    factor = 10.0 ** (sig - 1 - exponent)
    return round(x * factor) / factor


def absolute_error(approx: float, exact: float) -> float:
    """Absolute error |approx - exact|."""
    return abs(float(approx) - float(exact))


def relative_error(approx: float, exact: float) -> float:
    """Relative error |approx - exact| / |exact| (raises ValueError when exact == 0)."""
    if exact == 0.0:
        raise ValueError("Relative error is undefined when exact == 0; use absolute_error instead.")
    return abs(float(approx) - float(exact)) / abs(float(exact))


def percent_error(approx: float, exact: float) -> float:
    """Percent relative error 100 * |approx - exact| / |exact|."""
    return 100.0 * relative_error(approx, exact)


def taylor_exp(x: float, n_terms: int = 6) -> dict:
    """Evaluate exp(x) using `n_terms` of 1 + x + x^2/2! + ... with a plain `for` loop.

    Note: for negative x with large |x|, alternating signs suffer subtractive cancellation;
    compare `taylor_exp(-10, 25)` against `1.0 / taylor_exp(10, 25)['value']`.
    """
    if n_terms < 1:
        raise ValueError("n_terms must be at least 1.")
    total = 1.0
    term = 1.0
    partial_sums = [total]
    for k in range(1, n_terms):
        term = term * x / k
        total = total + term
        partial_sums.append(total)
    return {"value": total, "partial_sums": partial_sums, "n_terms": n_terms}


def quadratic_roots_naive(a: float, b: float, c: float) -> tuple[float, float]:
    """Textbook (-b +- sqrt(b^2 - 4ac)) / (2a), which loses digits when b^2 >> 4|ac|."""
    if a == 0.0:
        raise ValueError("Leading coefficient a must be nonzero.")
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        raise ValueError("Discriminant b^2 - 4ac is negative; roots are complex.")
    s = math.sqrt(disc)
    r1 = (-b + s) / (2.0 * a)
    r2 = (-b - s) / (2.0 * a)
    return (r1, r2) if r1 >= r2 else (r2, r1)


def quadratic_roots_safe(a: float, b: float, c: float) -> tuple[float, float]:
    """Cancellation-free real quadratic roots using Vieta's product r1 * r2 = c / a."""
    if a == 0.0:
        if b == 0.0:
            raise ValueError("Both a and b cannot be zero.")
        r = -c / b
        return (r, r)
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        raise ValueError("Discriminant b^2 - 4ac is negative; roots are complex.")
    s = math.sqrt(disc)
    # Add terms of the same sign so we never subtract nearly equal numbers
    if b >= 0.0:
        q = -0.5 * (b + s)
    else:
        q = -0.5 * (b - s)
    if q == 0.0:
        return (0.0, 0.0)
    r1 = q / a
    r2 = c / q
    return (r1, r2) if r1 >= r2 else (r2, r1)
