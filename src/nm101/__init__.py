"""nm101: A gentle second-year engineering numerical methods library written with plain loops.

Modules
-------
errors   : Machine epsilon by loop, significant-figure rounding, relative error, safe quadratic roots.
roots    : Bisection, Newton-Raphson, and secant scalar root-finding with full iteration tables.
linear   : Naive Gaussian elimination, partial pivoting, condition number, Jacobi, Gauss-Seidel, and SOR.
fitting  : Straight-line and polynomial least squares, piecewise linear, and natural cubic splines.
calculus : Finite differences, trapezoid and Simpson integration, golden-section search, and observed order.
odes     : Euler, Heun (RK2), classical RK4, 1D finite-difference pin-fin BVP, and 1D explicit FTCS heat conduction.
datasets : 15-method curriculum atlas and pure-NumPy loader for 4 synthetic teaching CSV datasets.
plotting : Lazy-loaded Matplotlib publication figure helpers (`josey2024` palette).
"""

from __future__ import annotations

import importlib

from . import calculus, datasets, errors, fitting, linear, odes, roots

__version__ = "1.1.0"

__all__ = [
    "__version__",
    "calculus",
    "datasets",
    "errors",
    "fitting",
    "linear",
    "odes",
    "plotting",
    "roots",
]


def __getattr__(name: str):
    if name == "plotting":
        return importlib.import_module(".plotting", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
