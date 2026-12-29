"""Assignment 2, problem P4. Group 6. Run: python task_4_p4.py"""
import numpy as np

B = np.array([[1, 10, 1],
              [2, 0, 1],
              [3, 3, 2]], dtype=float)


def lu_partial_pivoting(A):
    """Return P, L, U with PA = LU."""
    n = A.shape[0]
    U = A.astype(float).copy()
    L = np.eye(n)
    P = np.eye(n)
    for k in range(n - 1):
        p = k + int(np.argmax(np.abs(U[k:, k])))
        if U[p, k] == 0:
            raise ValueError("zero pivot: the matrix is singular")
        if p != k:
            U[[k, p]] = U[[p, k]]
            P[[k, p]] = P[[p, k]]
            L[[k, p], :k] = L[[p, k], :k]    # move the stored multipliers too
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]
            U[i, k] = 0.0                    # exact zero below the pivot
    return P, L, U


def forward_substitution(L, c):
    """Solve Lz = c for a unit lower triangular L, from the first row down."""
    z = np.zeros(len(c))
    for i in range(len(c)):
        z[i] = c[i] - L[i, :i] @ z[:i]
    return z


def back_substitution(U, c):
    """Solve Ux = c for an upper triangular U, from the last row upwards."""
    n = len(c)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (c[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def inverse_by_lu(A):
    """Solve Lz = Pe_j and Uy = z for each j; the y_j are the columns of X."""
    n = A.shape[0]
    P, L, U = lu_partial_pivoting(A)
    X = np.zeros((n, n))
    for j in range(n):
        e_j = np.eye(n)[:, j]
        z = forward_substitution(L, P @ e_j)
        X[:, j] = back_substitution(U, z)
    res = float(np.linalg.norm(np.eye(n) - A @ X, np.inf))
    return P, L, U, X, res


np.set_printoptions(precision=6, suppress=True)
P, L, U, X, res = inverse_by_lu(B)
print("P =", P, "L =", L, "U =", U, "X =", X, sep="\n")
print(f"residual = {res:.2e}")
