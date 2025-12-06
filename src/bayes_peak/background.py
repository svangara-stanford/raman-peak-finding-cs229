from __future__ import annotations
import numpy as np
from scipy.interpolate import BSpline

def _augmented_knots(xmin: float, xmax: float, n_internal: int, degree: int) -> np.ndarray:
    """
    Create a clamped (open) knot vector with repeated boundary knots.
    """
    # internal knots uniform in (xmin, xmax)
    if n_internal < 0:
        raise ValueError("n_internal must be >= 0")
    if xmax <= xmin:
        raise ValueError("xmax must be > xmin")
    if n_internal == 0:
        t_internal = np.array([])
    else:
        t_internal = np.linspace(xmin, xmax, n_internal + 2)[1:-1]
    # pad degree+1 times at each boundary
    t = np.r_[np.repeat(xmin, degree + 1), t_internal, np.repeat(xmax, degree + 1)]
    return t

def bspline_design_matrix(x: np.ndarray, n_internal: int = 8, degree: int = 3) -> np.ndarray:
    """
    Build a B-spline design matrix Phi of shape (N, nbasis), where each column is a basis function.
    Uses a clamped open-uniform knot vector.
    """
    xmin, xmax = float(np.min(x)), float(np.max(x))
    t = _augmented_knots(xmin, xmax, n_internal=n_internal, degree=degree)
    nbasis = len(t) - degree - 1
    Phi = np.empty((x.size, nbasis), dtype=float)
    # basis j: coefficient vector e_j
    for j in range(nbasis):
        c = np.zeros(nbasis, dtype=float)
        c[j] = 1.0
        b = BSpline(t, c, degree, extrapolate=True)
        Phi[:, j] = b(x)
    return Phi

def second_diff_penalty_matrix(nbasis: int) -> np.ndarray:
    """
    (nbasis-2) x nbasis matrix D implementing second differences: D @ beta ≈ 0 for smoothness.
    """
    if nbasis < 3:
        return np.zeros((0, nbasis))
    D = np.zeros((nbasis - 2, nbasis))
    for i in range(nbasis - 2):
        D[i, i] = 1.0
        D[i, i + 1] = -2.0
        D[i, i + 2] = 1.0
    return D
