"""
B-spline baseline modeling and Gaussian updates.
"""

import numpy as np
from scipy.interpolate import BSpline


def bspline_basis(x: np.ndarray, n_internal_knots: int, degree: int = 3) -> np.ndarray:
    """
    Build clamped uniform B-spline basis matrix.
    
    Parameters:
    -----------
    x : np.ndarray
        Wavenumber axis
    n_internal_knots : int
        Number of internal knots
    degree : int
        Degree of B-spline (default: 3 for cubic)
        
    Returns:
    --------
    np.ndarray
        B-spline basis matrix of shape (n, m)
    """
    x_min, x_max = x.min(), x.max()
    knots_internal = np.linspace(x_min, x_max, n_internal_knots)
    
    # Clamped: pad boundary knots degree+1 times
    t = np.concatenate([
        np.repeat(x_min, degree + 1),
        knots_internal[1:-1],
        np.repeat(x_max, degree + 1)
    ])
    
    m = len(t) - degree - 1
    B = np.zeros((x.size, m))
    
    for j in range(m):
        c = np.zeros(m)
        c[j] = 1.0
        B[:, j] = BSpline(t, c, degree)(x)
    
    return B


def second_difference_matrix(m: int) -> np.ndarray:
    """
    Create second-difference matrix for smoothness penalty.
    
    Parameters:
    -----------
    m : int
        Number of basis functions
        
    Returns:
    --------
    np.ndarray
        Second-difference matrix of shape (m-2, m)
    """
    D = np.zeros((m - 2, m))
    for i in range(m - 2):
        D[i, i] = 1.0
        D[i, i + 1] = -2.0
        D[i, i + 2] = 1.0
    return D


def sample_beta(y_minus_peaks: np.ndarray, B: np.ndarray, lam: float, 
                sigma2: float, rng: np.random.Generator) -> np.ndarray:
    """
    Sample B-spline coefficients from Gaussian posterior.
    
    Parameters:
    -----------
    y_minus_peaks : np.ndarray
        Data minus peak contributions
    B : np.ndarray
        B-spline basis matrix
    lam : float
        Smoothness penalty parameter
    sigma2 : float
        Noise variance
    rng : np.random.Generator
        Random number generator
        
    Returns:
    --------
    np.ndarray
        Sampled B-spline coefficients
    """
    from numpy.linalg import cholesky, solve
    
    D = second_difference_matrix(B.shape[1])
    Lambda = (B.T @ B) / sigma2 + lam * (D.T @ D)
    chol = cholesky(Lambda)
    b = (B.T @ y_minus_peaks) / sigma2
    m = solve(chol.T, solve(chol, b))
    z = rng.normal(size=B.shape[1])
    beta = m + solve(chol.T, z)
    return beta
