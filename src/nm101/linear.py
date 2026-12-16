"""Lessons 03-05: Small linear systems A x = b by plain loops — Gaussian elimination, pivoting, Jacobi, Gauss-Seidel."""

from __future__ import annotations

import numpy as np


def back_substitution(U, rhs) -> np.ndarray:
    """Solve an upper-triangular system U x = rhs from the bottom row up using plain nested `for` loops."""
    U_arr = np.array(U, dtype=float)
    b_arr = np.array(rhs, dtype=float)
    n = U_arr.shape[0]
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
    and why a zero or tiny pivot on the diagonal requires partial pivoting)."""
    U = np.array(A, dtype=float, copy=True)
    rhs = np.array(b, dtype=float, copy=True)
    n = U.shape[0]
    if U.shape != (n, n) or rhs.shape != (n,):
        raise ValueError("A must be (n, n) and b must be (n,).")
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
    """Gaussian elimination WITH partial pivoting: swap the largest entry in column k onto the pivot first."""
    U = np.array(A, dtype=float, copy=True)
    rhs = np.array(b, dtype=float, copy=True)
    n = U.shape[0]
    if U.shape != (n, n) or rhs.shape != (n,):
        raise ValueError("A must be (n, n) and b must be (n,).")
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
    """Maximum absolute equation mismatch max_i |(A x - b)_i|."""
    A_arr = np.asarray(A, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    return float(np.max(np.abs(A_arr @ x_arr - b_arr)))


def condition_number_2(A) -> float:
    """2-norm condition number sigma_max / sigma_min measuring how strongly A amplifies relative input noise."""
    A_arr = np.asarray(A, dtype=float)
    s = np.linalg.svd(A_arr, compute_uv=False)
    if s[0] == 0.0 or s[-1] <= np.finfo(float).eps * max(A_arr.shape) * s[0]:
        return float("inf")
    return float(s[0] / s[-1])


def is_strictly_diagonally_dominant(A) -> bool:
    """Check whether |A[i, i]| > sum_{j != i} |A[i, j]| in every row (sufficient guarantee for Jacobi/GS)."""
    A_arr = np.asarray(A, dtype=float)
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


def jacobi(A, b, x0=None, tol: float = 1e-8, max_iter: int = 500) -> dict:
    """Jacobi iteration: compute every new component x_new[i] using ONLY the previous sweep's vector x_old."""
    A_arr = np.asarray(A, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    n = A_arr.shape[0]
    for i in range(n):
        if A_arr[i, i] == 0.0:
            raise ZeroDivisionError(f"Zero diagonal A[{i}, {i}] = 0 in Jacobi iteration.")
    x_old = np.zeros(n, dtype=float) if x0 is None else np.array(x0, dtype=float, copy=True)
    history = []
    converged = False
    for step in range(1, max_iter + 1):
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
    """Gauss-Seidel iteration: overwrite x[i] in place so later rows immediately use freshly updated values."""
    A_arr = np.asarray(A, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    n = A_arr.shape[0]
    for i in range(n):
        if A_arr[i, i] == 0.0:
            raise ZeroDivisionError(f"Zero diagonal A[{i}, {i}] = 0 in Gauss-Seidel iteration.")
    x = np.zeros(n, dtype=float) if x0 is None else np.array(x0, dtype=float, copy=True)
    history = []
    converged = False
    for step in range(1, max_iter + 1):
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
