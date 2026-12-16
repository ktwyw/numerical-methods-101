"""Unit, edge-case, invariance, and pure-NumPy isolation tests for `nm101`."""

from __future__ import annotations

import math

import numpy as np
import pytest

import nm101
from nm101 import calculus, datasets, errors, fitting, linear, odes, roots


def test_version_and_datasets_catalog():
    assert nm101.__version__ == "1.1.0"
    assert len(datasets.atlas()) == 15
    assert [e["number"] for e in datasets.atlas()] == list(range(1, 16))
    assert len(datasets.available()) == 4
    for name in datasets.available():
        loaded = datasets.load(name)
        assert "[SYNTHETIC TEACHING DATASET]" in loaded["header"]
        assert loaded["data"].ndim == 2 and loaded["data"].shape[0] >= 6
    with pytest.raises(FileNotFoundError):
        datasets.path("nonexistent.csv")


def test_errors_edge_cases():
    assert errors.round_sig(0.0, 4) == 0.0
    assert errors.round_sig(-12345.0, 3) == -12300.0
    with pytest.raises(ValueError):
        errors.round_sig(1.0, 0)
    with pytest.raises(ValueError):
        errors.relative_error(0.1, 0.0)
    with pytest.raises(ValueError):
        errors.taylor_exp(1.0, 0)
    with pytest.raises(ValueError):
        errors.quadratic_roots_naive(0.0, 2.0, -4.0)
    with pytest.raises(ValueError):
        errors.quadratic_roots_safe(1.0, 0.0, 1.0)
    assert errors.quadratic_roots_safe(1.0, 0.0, 0.0) == (0.0, 0.0)


def test_roots_validation_guards():
    with pytest.raises(ValueError):
        roots.bisection(math.sin, 0.1, 0.5, tol=-1e-5)
    with pytest.raises(ValueError):
        roots.bisection(math.sin, 0.1, 0.5, max_iter=0)
    with pytest.raises(ValueError):
        roots.newton(math.sin, math.cos, 0.5, tol=0.0)
    with pytest.raises(ValueError):
        roots.secant(math.sin, 0.1, 0.5, max_iter=0)


def test_linear_edge_cases_and_scale_invariance():
    with pytest.raises(ZeroDivisionError):
        linear.back_substitution([[1.0, 2.0], [0.0, 0.0]], [1.0, 2.0])
    with pytest.raises(ValueError):
        linear.gaussian_elimination([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [1.0, 2.0])
    with pytest.raises(ValueError):
        linear.gaussian_elimination_pivoting([[1.0, 0.0], [0.0, 0.0]], [1.0, 0.0])
    with pytest.raises(ZeroDivisionError):
        linear.gauss_seidel([[0.0, 1.0], [1.0, 2.0]], [1.0, 2.0])

    A = np.array([[4.0, -1.0], [-1.0, 3.0]])
    b = np.array([7.0, 8.0])
    x1 = linear.gaussian_elimination_pivoting(A, b)
    x_scaled = linear.gaussian_elimination_pivoting(1e6 * A, 1e6 * b)
    assert np.allclose(x1, x_scaled, rtol=1e-13)


def test_fitting_and_calculus_guards():
    with pytest.raises(ValueError):
        fitting.r_squared([1.0], [1.0])
    assert fitting.r_squared([3.0, 3.0, 3.0], [3.0, 3.0, 3.0]) == 1.0
    with pytest.raises(ValueError):
        fitting.polynomial_fit([1.0, 2.0], [3.0, 4.0], degree=2)
    with pytest.raises(ValueError):
        calculus.forward_diff(math.sin, 0.5, 0.0)
    with pytest.raises(ValueError):
        calculus.backward_diff(math.sin, 0.5, 0.0)
    with pytest.raises(ValueError):
        calculus.second_diff(math.sin, 0.5, 0.0)
    with pytest.raises(ValueError):
        calculus.trapezoid_rule(math.sin, 0.0, 1.0, 0)
    with pytest.raises(ValueError):
        calculus.simpson_table([0.0, 1.0, 2.5], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        odes.tridiagonal_solve([1.0], [2.0, 2.0, 2.0], [1.0, 1.0], [1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        odes.heat_rod_ftcs(1e-5, 1.0, nx=4, dt=0.1, n_steps=2, t_left=0.0, t_right=0.0, t_init=[1.0, 2.0])
    with pytest.raises(ValueError):
        linear.sor([[4.0, -1.0], [-1.0, 4.0]], [3.0, 3.0], omega=0.0)
    with pytest.raises(ValueError):
        calculus.observed_order(0.1, 0.025, step_ratio=1.0)
    with pytest.raises(ValueError):
        odes.heun_solve(lambda t, y: -y, 0.0, 1.0, 1.0, n_steps=0)
