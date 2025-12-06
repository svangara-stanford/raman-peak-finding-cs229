import numpy as np
from typing import Literal, Tuple

PeakShape = Literal["lorentzian", "gaussian"]


def lorentzian(x: np.ndarray, mu: float, fwhm: float, H: float) -> np.ndarray:
    # FWHM = 2*gamma
    gamma = max(fwhm, 1e-9) * 0.5
    return H * (gamma**2) / ((x - mu) ** 2 + gamma**2)


def gaussian(x: np.ndarray, mu: float, fwhm: float, H: float) -> np.ndarray:
    # For Gaussian, FWHM = 2*sqrt(2*ln 2)*sigma
    sigma = max(fwhm, 1e-9) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return H * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def component(x: np.ndarray, mu: float, fwhm: float, H: float, shape: PeakShape) -> np.ndarray:
    if shape == "lorentzian":
        return lorentzian(x, mu, fwhm, H)
    elif shape == "gaussian":
        return gaussian(x, mu, fwhm, H)
    else:
        raise ValueError(f"Unknown peak shape: {shape}")


def forward_sum(
    x: np.ndarray,
    params: np.ndarray,
    shape: PeakShape,
    background: float = 0.0
) -> np.ndarray:
    """
    params: shape (K, 3) with columns [mu, fwhm, H]
    """
    K = params.shape[0]
    yhat = np.full_like(x, float(background), dtype=float)
    for k in range(K):
        mu, fwhm, H = float(params[k, 0]), float(params[k, 1]), float(params[k, 2])
        if H <= 0 or fwhm <= 0:
            continue
        yhat += component(x, mu, fwhm, H, shape)
    return yhat


def snr_in_window(
    x: np.ndarray,
    residuals: np.ndarray,
    mu: float,
    window_cm1: float = 15.0
) -> float:
    if not np.isfinite(mu):
        return 0.0
    mask = (x >= mu - window_cm1) & (x <= mu + window_cm1)
    local_std = np.std(residuals[mask]) if np.any(mask) else np.std(residuals)
    if local_std <= 1e-12:
        return 0.0
    # Height is measured on the reconstructed signal later; this function just returns denom proxy.
    return 1.0 / local_std


def logistic_conf(snr: float, beta: float = 1.5, s0: float = 3.0) -> float:
    # map snr to [0,1]
    return float(1.0 / (1.0 + np.exp(-beta * (snr - s0))))


