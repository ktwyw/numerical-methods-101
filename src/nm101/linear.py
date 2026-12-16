"""Lessons 03-05: Small linear systems A x = b by plain loops — elimination, pivoting, Jacobi, Gauss-Seidel, SOR."""

from __future__ import annotations

import numpy as np


def _validate_square_system(A, b) -> tuple[np.ndarray, np.ndarray, int]:
    A_arr = np.array(A, dtype=float, copy=True)
    b_arr = np.array(b, dtype=float, copy=True)
    if A_arr.ndim != 2 or A_arr.shape[0] == 0 or A_arr.shape[0] != A_arr.shape[1]:
        raise ValueError("A must be a non-empty square 2D array (n, n).")
    n = A_arr.shape[0]
    if b_arr.shape != (n,):
        raise ValueError(f"Right-hand side b must have shape ({n},).")
    return A_arr, b_arr, n


def back_substitution(U, rhs) -> np.ndarray:
    """Solve an upper-triangular system `U x = rhs` from the bottom row up using plain nested `for` loops.

    Examples
    --------
    >>> back_substitution([[2.0, 1.0], [0.0, 3.0]], [5.0, 3.0]).tolist()
    [2.0, 1.0]
    """
    U_arr, b_arr, n = _validate_square_system(U, rhs)
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        if U_arr[i, i] == 0.0:
            raise ZeroDivisionError(f"Zero diagonal entry U[{i}, {i}] = 0 in back_substitution.")
        row_sum = 0.0
        for j in range(i + 1, n):
            row_sum += U_arr[i, j] * x[j]
        x[i] = (b_arr[i] - row_sum) / U_arr[i, i]
    return x


def gaussian_elimination(A, b) -> np.ndarray:
    """Naive Gaussian elimination WITHOUT row swapping (shows how forward elimination + back-substitution works,
    and why a zero or tiny pivot on the diagonal requires partial pivoting).

    Examples
    --------
    >>> gaussian_elimination([[4.0, -1.0], [-2.0, 5.0]], [7.0, 8.0]).round(6).tolist()
    [2.388889, 2.555556]
    """
    U, rhs, n = _validate_square_system(A, b)
    for k in range(n - 1):
        if U[k, k] == 0.0:
            raise ZeroDivisionError(f"Zero pivot U[{k}, {k}] = 0; use gaussian_elimination_pivoting instead.")
        for i in range(k + 1, n):
            factor = U[i, k] / U[k, k]
            U[i, k] = 0.0
            for j in range(k + 1, n):
                U[i, j] = U[i, j] - factor * U[k, j]
            rhs[i] = rhs[i] - factor * rhs[k]
    return back_substitution(U, rhs)


def gaussian_elimination_pivoting(A, b) -> np.ndarray:
    """Gaussian elimination WITH partial pivoting: swap the largest entry in column `k` onto the pivot first.

    Examples
    --------
    >>> gaussian_elimination_pivoting([[0.0, 2.0], [3.0, 1.0]], [4.0, 5.0]).tolist()
    [1.0, 2.0]
    """
    U, rhs, n = _validate_square_system(A, b)
    for k in range(n - 1):
        # Find row >= k with largest |U[row, k]|
        pivot_row = k
        best_val = abs(U[k, k])
        for r in range(k + 1, n):
            if abs(U[r, k]) > best_val:
                best_val = abs(U[r, k])
                pivot_row = r
        if best_val == 0.0:
            raise ValueError(f"Matrix is singular: column {k} has no nonzero pivot.")
        if pivot_row != k:
            U[[k, pivot_row], :] = U[[pivot_row, k], :]
            rhs[k], rhs[pivot_row] = rhs[pivot_row], rhs[k]
        for i in range(k + 1, n):
            factor = U[i, k] / U[k, k]
            U[i, k] = 0.0
            for j in range(k + 1, n):
                U[i, j] = U[i, j] - factor * U[k, j]
            rhs[i] = rhs[i] - factor * rhs[k]
    if abs(U[n - 1, n - 1]) == 0.0:
        raise ValueError("Matrix is singular at the final pivot.")
    return back_substitution(U, rhs)


def residual_norm(A, x, b) -> float:
    """Maximum absolute equation mismatch `max_i |(A x - b)_i|`.

    Examples
    --------
    >>> residual_norm([[2.0, 1.0], [1.0, 3.0]], [1.0, 2.0], [4.0, 7.0])
    0.0
    """
    A_arr, b_arr, n = _validate_square_system(A, b)
    x_arr = np.asarray(x, dtype=float)
    if x_arr.shape != (n,):
        raise ValueError(f"Solution vector x must have shape ({n},).")
    return float(np.max(np.abs(A_arr @ x_arr - b_arr)))


def condition_number_2(A) -> float:
    """2-norm condition number `sigma_max / sigma_min` measuring how strongly `A` amplifies relative input noise.

    Examples
    --------
    >>> round(condition_number_2([[2.0, 0.0], [0.0, 0.5]]), 6)
    4.0
    """
    A_arr = np.asarray(A, dtype=float)
    if A_arr.ndim != 2 or A_arr.shape[0] == 0 or A_arr.shape[1] == 0:
        raise ValueError("A must be a non-empty 2D matrix.")
    s = np.linalg.svd(A_arr, compute_uv=False)
    if s[0] == 0.0 or s[-1] <= np.finfo(float).eps * max(A_arr.shape) * s[0]:
        return float("inf")
    return float(s[0] / s[-1])


def is_strictly_diagonally_dominant(A) -> bool:
    """Check whether `|A[i, i]| > sum_{j != i} |A[i, j]|` in every row (sufficient guarantee for Jacobi/GS).

    Examples
    --------
    >>> is_strictly_diagonally_dominant([[4.0, -1.0], [-1.0, 4.0]])
    True
    >>> is_strictly_diagonally_dominant([[1.0, 2.0], [3.0, 1.0]])
    False
    """
    A_arr = np.asarray(A, dtype=float)
    if A_arr.ndim != 2 or A_arr.shape[0] == 0 or A_arr.shape[0] != A_arr.shape[1]:
        raise ValueError("A must be a non-empty square 2D matrix.")
    n = A_arr.shape[0]
    for i in range(n):
        diag = abs(A_arr[i, i])
        off_sum = 0.0
        for j in range(n):
            if j != i:
                off_sum += abs(A_arr[i, j])
        if diag <= off_sum:
            return False
    return True


def _validate_iterative_inputs(A, b, x0, tol: float, max_iter: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    if tol <= 0.0:
        raise ValueError("tol must be positive.")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")
    A_arr, b_arr, n = _validate_square_system(A, b)
    for i in range(n):
        if A_arr[i, i] == 0.0:
            raise ZeroDivisionError(f"Zero diagonal A[{i}, {i}] = 0 in iterative solver.")
    if x0 is None:
        x_init = np.zeros(n, dtype=float)
    else:
        x_init = np.array(x0, dtype=float, copy=True)
        if x_init.shape != (n,):
            raise ValueError(f"Initial guess x0 must have shape ({n},).")
    return A_arr, b_arr, x_init, n


def jacobi(A, b, x0=None, tol: float = 1e-8, max_iter: int = 500) -> dict:
    """Jacobi iteration: compute every new component `x_new[i]` using ONLY the previous sweep's vector `x_old`.

    Examples
    --------
    >>> res = jacobi([[4.0, -1.0], [-1.0, 4.0]], [3.0, 3.0], tol=1e-10)
    >>> res["converged"], res["x"].round(8).tolist()
    (True, [1.0, 1.0])
    """
    A_arr, b_arr, x_old, n = _validate_iterative_inputs(A, b, x0, tol, max_iter)
    history = []
    converged = False
    for _step in range(1, max_iter + 1):
        x_new = np.zeros(n, dtype=float)
        for i in range(n):
            off_sum = 0.0
            for j in range(n):
                if j != i:
                    off_sum += A_arr[i, j] * x_old[j]
            x_new[i] = (b_arr[i] - off_sum) / A_arr[i, i]
        change = float(np.max(np.abs(x_new - x_old)))
        history.append(change)
        x_old = x_new
        if change <= tol * max(1.0, float(np.max(np.abs(x_old)))):
            converged = True
            break
    return {"x": x_old, "iterations": len(history), "converged": converged, "history": history}


def gauss_seidel(A, b, x0=None, tol: float = 1e-8, max_iter: int = 500) -> dict:
    """Gauss-Seidel iteration: overwrite `x[i]` in place so later rows immediately use freshly updated values.

    Examples
    --------
    >>> res = gauss_seidel([[4.0, -1.0], [-1.0, 4.0]], [3.0, 3.0], tol=1e-10)
    >>> res["converged"], res["x"].round(8).tolist()
    (True, [1.0, 1.0])
    """
    A_arr, b_arr, x, n = _validate_iterative_inputs(A, b, x0, tol, max_iter)
    history = []
    converged = False
    for _step in range(1, max_iter + 1):
        max_change = 0.0
        for i in range(n):
            off_sum = 0.0
            for j in range(n):
                if j != i:
                    off_sum += A_arr[i, j] * x[j]
            new_xi = (b_arr[i] - off_sum) / A_arr[i, i]
            diff = abs(new_xi - x[i])
            if diff > max_change:
                max_change = diff
            x[i] = new_xi
        history.append(float(max_change))
        if max_change <= tol * max(1.0, float(np.max(np.abs(x)))):
            converged = True
            break
    return {"x": x, "iterations": len(history), "converged": converged, "history": history}


def sor(A, b, omega: float = 1.25, x0=None, tol: float = 1e-8, max_iter: int = 500) -> dict:
    """Successive Over-Relaxation (SOR): blend `x[i]` and the Gauss-Seidel update with weight `omega` in `(0, 2)`.

    Setting `omega = 1.0` reproduces `gauss_seidel`; `1 < omega < 2` accelerates diffusive tridiagonal grids.

    Examples
    --------
    >>> res = sor([[4.0, -1.0], [-1.0, 4.0]], [3.0, 3.0], omega=1.05, tol=1e-10)
    >>> res["converged"], res["x"].round(8).tolist()
    (True, [1.0, 1.0])
    """
    w = float(omega)
    if not (0.0 < w < 2.0):
        raise ValueError("Relaxation parameter omega must satisfy 0 < omega < 2.")
    A_arr, b_arr, x, n = _validate_iterative_inputs(A, b, x0, tol, max_iter)
    history = []
    converged = False
    for _step in range(1, max_iter + 1):
        max_change = 0.0
        for i in range(n):
            off_sum = 0.0
            for j in range(n):
                if j != i:
                    off_sum += A_arr[i, j] * x[j]
            gs_xi = (b_arr[i] - off_sum) / A_arr[i, i]
            new_xi = (1.0 - w) * x[i] + w * gs_xi
            diff = abs(new_xi - x[i])
            if diff > max_change:
                max_change = diff
            x[i] = new_xi
        history.append(float(max_change))
        if max_change <= tol * max(1.0, float(np.max(np.abs(x)))):
            converged = True
            break
    return {"x": x, "iterations": len(history), "converged": converged, "history": history, "omega": w}
