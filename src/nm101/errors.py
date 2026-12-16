"""Lesson 00: Floating-point rounding, relative error, Taylor truncation, and cancellation-safe formulas."""

from __future__ import annotations

import math


def machine_eps_loop() -> float:
    """Find machine epsilon by repeatedly halving `eps` until `1.0 + eps / 2.0 == 1.0`.

    Examples
    --------
    >>> machine_eps_loop() == 2.0 ** -52
    True
    """
    eps = 1.0
    while 1.0 + eps / 2.0 > 1.0:
        eps = eps / 2.0
    return eps


def round_sig(x: float, sig: int = 4) -> float:
    """Round a scalar `x` to `sig` significant decimal digits (simulating pocket-calculator rounding).

    Examples
    --------
    >>> round_sig(3.14159265, 4)
    3.142
    >>> round_sig(-0.0045678, 3)
    -0.00457
    """
    if sig < 1:
        raise ValueError("sig must be at least 1.")
    val = float(x)
    if not math.isfinite(val):
        raise ValueError("x must be finite.")
    if val == 0.0:
        return 0.0
    exponent = math.floor(math.log10(abs(val)))
    factor = 10.0 ** (sig - 1 - exponent)
    return round(val * factor) / factor


def absolute_error(approx: float, exact: float) -> float:
    """Absolute error `|approx - exact|`.

    Examples
    --------
    >>> round(absolute_error(3.14, 3.14159265), 6)
    0.001593
    """
    return abs(float(approx) - float(exact))


def relative_error(approx: float, exact: float) -> float:
    """Relative error `|approx - exact| / |exact|` (raises `ValueError` when `exact == 0`).

    Examples
    --------
    >>> round(relative_error(99.5, 100.0), 6)
    0.005
    """
    ex = float(exact)
    if ex == 0.0:
        raise ValueError("Relative error is undefined when exact == 0; use absolute_error instead.")
    return abs(float(approx) - ex) / abs(ex)


def percent_error(approx: float, exact: float) -> float:
    """Percent relative error `100 * |approx - exact| / |exact|`.

    Examples
    --------
    >>> round(percent_error(99.5, 100.0), 4)
    0.5
    """
    return 100.0 * relative_error(approx, exact)


def taylor_exp(x: float, n_terms: int = 6) -> dict:
    """Evaluate `exp(x)` using `n_terms` of `1 + x + x^2/2! + ...` with a plain `for` loop.

    Note: for negative `x` with large `|x|`, alternating signs suffer subtractive cancellation;
    compare `taylor_exp(-10, 25)` against `1.0 / taylor_exp(10, 25)['value']`.

    Examples
    --------
    >>> res = taylor_exp(1.0, n_terms=18)
    >>> abs(res["value"] - math.e) < 1e-14
    True
    """
    if n_terms < 1:
        raise ValueError("n_terms must be at least 1.")
    val = float(x)
    total = 1.0
    term = 1.0
    partial_sums = [total]
    for k in range(1, n_terms):
        term = term * val / k
        total = total + term
        partial_sums.append(total)
    return {"value": total, "partial_sums": partial_sums, "n_terms": n_terms}


def quadratic_roots_naive(a: float, b: float, c: float) -> tuple[float, float]:
    """Textbook `(-b +- sqrt(b^2 - 4ac)) / (2a)`, which loses digits when `b^2 >> 4|ac|`.

    Examples
    --------
    >>> quadratic_roots_naive(1.0, -5.0, 6.0)
    (3.0, 2.0)
    """
    a_f, b_f, c_f = float(a), float(b), float(c)
    if a_f == 0.0:
        raise ValueError("Leading coefficient a must be nonzero.")
    disc = b_f * b_f - 4.0 * a_f * c_f
    if disc < 0.0:
        raise ValueError("Discriminant b^2 - 4ac is negative; roots are complex.")
    s = math.sqrt(disc)
    r1 = (-b_f + s) / (2.0 * a_f)
    r2 = (-b_f - s) / (2.0 * a_f)
    return (r1, r2) if r1 >= r2 else (r2, r1)


def quadratic_roots_safe(a: float, b: float, c: float) -> tuple[float, float]:
    """Cancellation-free real quadratic roots using Vieta's product `r1 * r2 = c / a`.

    Examples
    --------
    >>> r_pos, r_neg = quadratic_roots_safe(1.0, 1.0e8, -1.0)
    >>> abs(r_pos - 1.0e-8) < 1e-22
    True
    """
    a_f, b_f, c_f = float(a), float(b), float(c)
    if a_f == 0.0:
        if b_f == 0.0:
            raise ValueError("Both a and b cannot be zero.")
        r = -c_f / b_f
        return (r, r)
    disc = b_f * b_f - 4.0 * a_f * c_f
    if disc < 0.0:
        raise ValueError("Discriminant b^2 - 4ac is negative; roots are complex.")
    s = math.sqrt(disc)
    # Add terms of the same sign so we never subtract nearly equal numbers
    if b_f >= 0.0:
        q = -0.5 * (b_f + s)
    else:
        q = -0.5 * (b_f - s)
    if q == 0.0:
        return (0.0, 0.0)
    r1 = q / a_f
    r2 = c_f / q
    return (r1, r2) if r1 >= r2 else (r2, r1)
