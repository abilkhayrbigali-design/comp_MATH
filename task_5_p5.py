"""Assignment 2, problem P5. Group 6. Run: python task_5_p5.py"""
import numpy as np

C = np.array([[5, 0, 1],
              [0, -2, 0],
              [1, 0, 5]], dtype=float)


def jacobi_rotation(C):
    """One 45 degree rotation in the (1, 3) plane (indices 0 and 2)."""
    if C[0, 0] != C[2, 2]:
        raise ValueError("45 degrees is only correct when C11 = C33")
    c = s = 1 / np.sqrt(2)
    Q = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    D = Q.T @ C @ Q
    pairs = []
    for i in range(3):
        lam, v = float(D[i, i]), Q[:, i]     # diagonal entry i <-> column i
        pairs.append({"eigenvalue": lam, "eigenvector": v.tolist(),
                      "residual": float(np.linalg.norm(C @ v - lam * v, 2))})
    dominant = max(range(3), key=lambda i: abs(pairs[i]["eigenvalue"]))
    return Q, D, pairs, dominant


np.set_printoptions(precision=6, suppress=True)
Q, D, pairs, dominant = jacobi_rotation(C)
print("Q =", Q, "Q^T C Q =", D, sep="\n")
for i, p in enumerate(pairs):
    mark = "  <- dominant" if i == dominant else ""
    print(f"lambda = {p['eigenvalue']:.6f}, v = {np.array(p['eigenvector'])}, "
          f"residual = {p['residual']:.2e}{mark}")
