"""Assignment 2, problem P3. Group 6. Run: python task_3_p3.py"""
import numpy as np

TOL = 1e-6
MAX_ITER = 100
OMEGA = 1.1

A = np.array([[5, 1, 1, 1],
              [1, 7, 1, 1],
              [1, 1, 6, 1],
              [1, 1, 1, 4]], dtype=float)
b = np.array([4, 12, -5, -6], dtype=float)


def residual_inf(A, x, b):
    """Infinity norm of b - Ax: the largest absolute error in any equation."""
    return float(np.linalg.norm(b - A @ x, np.inf))


def determinant(A):
    """Determinant by cofactor expansion along the first row (recursive)."""
    n = A.shape[0]
    if n == 1:
        return float(A[0, 0])
    total = 0.0
    for j in range(n):
        # minor: remove row 0 and column j
        minor = np.delete(A[1:, :], j, axis=1)
        total += (-1) ** j * A[0, j] * determinant(minor)
    return float(total)


def cramer(A, b):
    """x_j = det(A_j) / det(A), where A_j has column j replaced by b."""
    det_a = determinant(A)
    if det_a == 0:
        raise ValueError("det(A) = 0: Cramer's rule cannot be used")
    x = np.zeros(len(b))
    for j in range(len(b)):
        a_j = A.copy()
        a_j[:, j] = b
        x[j] = determinant(a_j) / det_a
    return x


def swap_in_pivot(M, k):
    """Move the row with the largest |entry| in column k (rows k..n) to row k."""
    p = k + int(np.argmax(np.abs(M[k:, k])))
    if M[p, k] == 0:
        raise ValueError("zero pivot: the matrix is singular")
    if p != k:
        M[[k, p]] = M[[p, k]]


def back_substitution(U, c):
    """Solve Ux = c for an upper triangular U, from the last row upwards."""
    n = len(c)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (c[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def gaussian_elimination(A, b, show=False):
    """Eliminate below each pivot, then use back substitution."""
    n = len(b)
    M = np.column_stack([A, b])          # augmented matrix [A | b]
    for k in range(n - 1):
        swap_in_pivot(M, k)
        for i in range(k + 1, n):
            m = M[i, k] / M[k, k]        # multiplier
            M[i, k:] -= m * M[k, k:]
            if show:
                print(f"  column {k + 1}: m = {m:.6g}, new row {i + 1} = {M[i]}")
    return back_substitution(M[:, :n], M[:, n])


def gauss_jordan(A, b):
    """Scale each pivot to 1 and eliminate above and below it: [A|b] -> [I|x]."""
    n = len(b)
    M = np.column_stack([A, b])
    for k in range(n):
        swap_in_pivot(M, k)
        M[k] /= M[k, k]
        for i in range(n):
            if i != k:
                M[i] -= M[i, k] * M[k]
    return M[:, n].copy()


def jacobi_sweep(A, b, x):
    """Every new value uses only the values of the previous sweep."""
    new = np.zeros_like(x)
    for i in range(len(b)):
        s = 0.0
        for j in range(len(b)):
            if j != i:
                s += A[i, j] * x[j]
        new[i] = (b[i] - s) / A[i, i]
    return new


def gauss_seidel_sweep(A, b, x):
    """New values are used at once, inside the same sweep."""
    x = x.copy()
    for i in range(len(b)):
        s = 0.0
        for j in range(len(b)):
            if j != i:
                s += A[i, j] * x[j]      # x[j] is already new when j < i
        x[i] = (b[i] - s) / A[i, i]
    return x


def sor_sweep(A, b, x, omega=OMEGA):
    """Weighted mix of the old value and the Gauss-Seidel value."""
    x = x.copy()
    for i in range(len(b)):
        s = 0.0
        for j in range(len(b)):
            if j != i:
                s += A[i, j] * x[j]
        gs_value = (b[i] - s) / A[i, i]
        x[i] = (1 - omega) * x[i] + omega * gs_value
    return x


def iterate(sweep, A, b, history=None):
    """Repeat a sweep from x = 0. Returns x, residual, sweep count, status.

    The zero start is not counted. The residual is checked after each full
    sweep, including sweep 100. If values ever overflow, the comparison
    r < TOL is False, so the run simply continues to max_iter.
    """
    x = np.zeros(len(b))
    r = residual_inf(A, x, b)
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(1, MAX_ITER + 1):
            x = sweep(A, b, x)
            r = residual_inf(A, x, b)
            if history is not None:
                history.append((x.copy(), r))
            if r < TOL:
                return x, r, k, "converged"
    return x, r, MAX_ITER, "max_iter"


np.set_printoptions(precision=6)
for solve in (cramer, gaussian_elimination, gauss_jordan):
    x = solve(A, b)
    print(f"{solve.__name__}: x = {x}, residual = {residual_inf(A, x, b):.2e}")
for sweep in (jacobi_sweep, gauss_seidel_sweep, sor_sweep):
    x, r, k, status = iterate(sweep, A, b)
    print(f"{sweep.__name__}: x = {x}, residual = {r:.2e}, {k} sweeps, {status}")
