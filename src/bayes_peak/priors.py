"""
Load and process prior information for Bayesian peak detection.
"""

import numpy as np
from dataclasses import dataclass

EPS = 1e-12

@dataclass
class PeakWindow:
    mu_min: float
    mu_max: float
    fwhm_min: float
    fwhm_max: float

def window_mid_spread(lo: float, hi: float):
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    return mid, half

def log_prior_mu_normal(mu: float, w: PeakWindow) -> float:
    """Normal prior centered in the window with stdev = window_half / 2 (tight but not too tight)."""
    mid, half = window_mid_spread(w.mu_min, w.mu_max)
    sd = max(half / 2.0, 1.0)
    return -0.5 * ((mu - mid) / sd) ** 2 - np.log(sd + EPS)

def log_prior_logfwhm_normal(log_fwhm: float, w: PeakWindow) -> float:
    """Normal prior on log FWHM centered at log(mid) with sd = 0.25 (≈ multiplicative ~e^0.25)."""
    fmid, _ = window_mid_spread(w.fwhm_min, w.fwhm_max)
    mu0 = np.log(max(fmid, 1e-3))
    sd = 0.25
    return -0.5 * ((log_fwhm - mu0) / sd) ** 2 - np.log(sd + EPS)

def log_prior_area_half_student_t(A: float, scale: float, nu: float = 3.0) -> float:
    """Half-Student-t prior on area A >= 0 (heavy-tailed, weakly informative)."""
    if A < 0:
        return -np.inf
    # log pdf for half-Student-t (symmetric t truncated to A>=0, ignore additive constants)
    z = (A / (scale + EPS)) ** 2
    return -0.5 * (nu + 1) * np.log1p(z / nu) - np.log(scale + EPS)

def log_prior_eta_beta(eta: float, a: float = 2.0, b: float = 2.0) -> float:
    if eta <= 0.0 or eta >= 1.0:
        return -np.inf
    # up to additive constant
    return (a - 1) * np.log(eta) + (b - 1) * np.log(1.0 - eta)

def log_prior_logscale_normal(log_s: float, sd: float = 0.5) -> float:
    return -0.5 * (log_s / sd) ** 2 - np.log(sd + EPS)

def log_prior_spline_beta(beta: np.ndarray, D2: np.ndarray, tau: float) -> float:
    """
    Roughness penalty prior: (D^2 beta) ~ N(0, (1/tau) I).
    Larger tau => stronger smoothing.
    """
    if D2.size == 0:
        return 0.0
    r = D2 @ beta
    return -0.5 * tau * np.dot(r, r)


def build_peak_priors(config, windows, peak_names, init_theta=None):
    priors = {}
    for k in peak_names:
        lo, hi = windows[k].mu_min, windows[k].mu_max
        if init_theta is not None and k in init_theta:
            mu0   = float(init_theta[k]["mu"])
            f0    = float(init_theta[k]["fwhm"])
            A0    = float(init_theta[k]["A"])
            mu_sd = max(config.prior_sigma_frac_mu * abs(mu0), 1e-3)
            f_sd  = max(config.prior_sigma_frac_fwhm * abs(f0), 1e-3)
            a_sd  = max(config.prior_sigma_frac_area * abs(A0), 1e-6)
            priors[k] = {
                "mu":   {"dist": "truncnorm", "mean": mu0, "sd": mu_sd, "lo": lo, "hi": hi},
                "fwhm": {"dist": "truncnorm", "mean": f0,  "sd": f_sd,  "lo": 1e-6, "hi": (hi-lo)},
                "A":    {"dist": "lognormal", "mean": np.log(max(1e-12, A0)), "sd": np.log(1.0 + config.prior_sigma_frac_area)},
            }
        else:
            priors[k] = {
                "mu":   {"dist": "truncnorm", "mean": 0.5*(lo+hi), "sd": 0.25*(hi-lo), "lo": lo, "hi": hi},
                "fwhm": {"dist": "truncnorm", "mean": 0.2*(hi-lo), "sd": 0.1*(hi-lo), "lo": 1e-6, "hi": (hi-lo)},
                "A":    {"dist": "halfnormal", "scale":  1.0},
            }
    return priors
