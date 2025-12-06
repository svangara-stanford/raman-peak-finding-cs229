"""
Main Bayesian peak detection engine.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Optional
from .lineshapes import (
    lorentz_height, pseudo_voigt_height,
    area_to_height_lorentz, area_to_height_pv,
    lorentz_height_batch, pseudo_voigt_height_batch
)
from .background import bspline_design_matrix, second_diff_penalty_matrix
from .priors import (
    PeakWindow, log_prior_mu_normal, log_prior_logfwhm_normal,
    log_prior_area_half_student_t, log_prior_eta_beta, log_prior_logscale_normal,
    log_prior_spline_beta
)
from .sampler import Sampler

def _student_t_loglik(resid: np.ndarray, sigma: float, nu: float) -> float:
    # up to additive constants (cancel in MH ratios)
    s2 = (sigma + 1e-12) ** 2
    return -0.5 * (nu + 1.0) * np.sum(np.log1p((resid * resid) / (nu * s2))) - resid.size * np.log(sigma + 1e-12)

def _mad(x: np.ndarray) -> float:
    return 1.4826 * np.median(np.abs(x - np.median(x)))

def _sideband_mad_init(x: np.ndarray, y: np.ndarray, left=(410, 430), right=(670, 690)) -> float:
    """Estimate noise scale from sidebands (cm^-1 ranges)."""
    xl, xr = left, right
    mask = ((x >= xl[0]) & (x <= xl[1])) | ((x >= xr[0]) & (x <= xr[1]))
    if not np.any(mask):
        return _mad(y)
    return max(_mad(y[mask]), 1e-6)

@dataclass
class BayesPeakConfig:
    use_pseudo_voigt: bool = True
    t_nu: float = 5.0
    background_type: str = "pspline"         # "none" | "pspline"
    bg_knots: int = 8
    bg_degree: int = 3
    bg_tau: float = 1000.0
    use_global_scale: bool = True
    # Warm-start controls
    warm_start: bool = True              # enable warm-start seeding
    warm_jitter_frac: float = 0.05       # add ~5% jitter to mu/fwhm/area
    burnin_override: Optional[int] = 500 # if set, reduce burn-in when warm-started
    # Priors width around warm start (as fraction of value; used if warm start provided)
    prior_sigma_frac_mu: float = 0.02    # 2% of center
    prior_sigma_frac_fwhm: float = 0.10  # 10% of fwhm
    prior_sigma_frac_area: float = 0.25  # 25% of area
    # Peak existence prior
    p_exist_default: float = 0.35
    # Sampler configuration
    n_iter: int = 4000
    burn_in: int = 2000
    thin: int = 1
    # Additional fields for warm start
    sigma: float = 1.0
    beta: Optional[np.ndarray] = None

class BayesPeakEngine:
    def __init__(self, x: np.ndarray, y: np.ndarray, config: BayesPeakConfig, windows: dict):
        self.x = x
        self.y = y
        self.cfg = config
        self.windows = windows  # dict peak_name -> PeakWindow
        self.peak_names = list(windows.keys())
        
        # background basis
        if self.cfg.background_type == "pspline":
            self.Phi = bspline_design_matrix(x, n_internal=self.cfg.bg_knots, degree=self.cfg.bg_degree)
            self.D2 = second_diff_penalty_matrix(self.Phi.shape[1])
        else:
            self.Phi = None
            self.D2 = None
        
        # noise init
        self.sigma = _sideband_mad_init(self.x, self.y)
        self.nu = float(self.cfg.t_nu)

    # ---------------------------------------------------------------------
    # Model forward
    def peak_component(self, name: str, mu: float, fwhm: float, A: float, eta: float = 1.0) -> np.ndarray:
        """
        Peak in area-parameterization. If pseudo-Voigt enabled, uses eta as Lorentzian fraction.
        """
        if self.cfg.use_pseudo_voigt:
            H = area_to_height_pv(A, fwhm, eta)
            return pseudo_voigt_height(self.x, mu, fwhm, H, eta)
        else:
            H = area_to_height_lorentz(A, fwhm)
            return lorentz_height(self.x, mu, fwhm, H)

    def model_mean(self, theta) -> np.ndarray:
        """
        y_hat = background(x) + s * sum_k z_k * peak_k(x; mu, fwhm, A, eta)
        Vectorized across peaks to avoid Python loops in the hot path.
        """
        # Background term
        if self.Phi is not None:
            y_bg = self.Phi @ theta["beta"]
        else:
            y_bg = np.zeros_like(self.x, dtype=float)

        # Select active peaks
        active = [k for k in self.peak_names if theta[k]["z"] == 1]
        if not active:
            return y_bg

        mus   = np.array([theta[k]["mu"]   for k in active], dtype=float)       # (n_peaks,)
        fwhms = np.array([theta[k]["fwhm"] for k in active], dtype=float)       # (n_peaks,)
        areas = np.array([theta[k]["A"]    for k in active], dtype=float)       # (n_peaks,)

        # Convert area -> height for each peak (n_peaks,). 3 peaks → negligible overhead if looped.
        if self.cfg.use_pseudo_voigt:
            etas  = np.array([theta[k].get("eta", 1.0) for k in active], dtype=float)
            H = np.array([area_to_height_pv(A, f, e)  for A, f, e in zip(areas, fwhms, etas)], dtype=float)
            peaks_matrix = pseudo_voigt_height_batch(self.x, mus, fwhms, H, etas)  # (n_peaks, n_x)
        else:
            H = np.array([area_to_height_lorentz(A, f) for A, f in zip(areas, fwhms)], dtype=float)
            peaks_matrix = lorentz_height_batch(self.x, mus, fwhms, H)             # (n_peaks, n_x)

        # Global scale
        s = np.exp(theta["log_s"]) if self.cfg.use_global_scale else 1.0

        # Sum peaks in one go and add background
        y_peaks = s * peaks_matrix.sum(axis=0)                                     # (n_x,)
        return y_bg + y_peaks

    # ---------------------------------------------------------------------
    # Log posterior = loglik + logprior
    def log_likelihood(self, theta) -> float:
        resid = self.y - self.model_mean(theta)
        sigma = theta["sigma"]
        return _student_t_loglik(resid, sigma, self.nu)

    def log_prior(self, theta) -> float:
        lp = 0.0
        # peaks
        for k in self.peak_names:
            w: PeakWindow = self.windows[k]
            mu = theta[k]["mu"]
            f = theta[k]["fwhm"]
            A = theta[k]["A"]
            z = int(theta[k]["z"])
            if not (w.mu_min <= mu <= w.mu_max and w.fwhm_min <= f <= w.fwhm_max and A >= 0.0):
                return -np.inf
            lp += log_prior_mu_normal(mu, w)
            lp += log_prior_logfwhm_normal(np.log(f + 1e-12), w)
            # area prior scale ~ half of IQR of y (weak)
            area_scale = 0.5 * (np.percentile(self.y, 75) - np.percentile(self.y, 25)) * (w.fwhm_min + w.fwhm_max) * 0.5
            lp += log_prior_area_half_student_t(A, scale=max(area_scale, 1e-3), nu=3.0)
            if self.cfg.use_pseudo_voigt:
                lp += log_prior_eta_beta(theta[k]["eta"], a=2.0, b=2.0)

            # Bernoulli prior on existence z
            p1 = float(self.cfg.p_exist_default)
            p1 = np.clip(p1, 1e-6, 1.0 - 1e-6)
            lp += np.log(p1) if z == 1 else np.log(1.0 - p1)

        # sigma prior (weak)
        if theta["sigma"] <= 0:
            return -np.inf
        # global scale prior
        if self.cfg.use_global_scale:
            lp += log_prior_logscale_normal(theta["log_s"], sd=0.5)
        # background roughness prior (only if background enabled)
        if self.Phi is not None:
            lp += log_prior_spline_beta(theta["beta"], self.D2, tau=self.cfg.bg_tau)
        return lp

    def log_posterior(self, theta) -> float:
        return self.log_likelihood(theta) + self.log_prior(theta)

    # ---------------------------------------------------------------------
    # Initialization helpers
    def init_theta(self):
        theta = {
            "sigma": float(max(self.sigma, 1e-6)),
            "log_s": 0.0 if self.cfg.use_global_scale else 0.0,
        }
        if self.Phi is not None:
            theta["beta"] = np.zeros(self.Phi.shape[1], dtype=float)
        for k in self.peak_names:
            w: PeakWindow = self.windows[k]
            mu0 = 0.5 * (w.mu_min + w.mu_max)
            f0 = 0.5 * (w.fwhm_min + w.fwhm_max)
            theta[k] = {
                "z": 1,
                "mu": mu0,
                "fwhm": f0,
                "A": 0.5 * np.trapz(self.y, self.x) / len(self.peak_names),  # crude split of total area
            }
            if self.cfg.use_pseudo_voigt:
                theta[k]["eta"] = 0.7  # start slightly Lorentzian
        return theta

    # ---------------------------------------------------------------------
    # Proposals (outline: adapt to your sampler if different)
    def propose(self, theta):
        """Random-walk Gaussian proposals; tune sds from config if you have them."""
        out = {k: (v.copy() if isinstance(v, dict) else np.copy(v) if isinstance(v, np.ndarray) else v)
               for k, v in theta.items()}
        # sigma in log-space
        out["sigma"] = max(1e-6, theta["sigma"] * np.exp(0.05 * np.random.randn()))
        if self.cfg.use_global_scale:
            out["log_s"] = theta["log_s"] + 0.05 * np.random.randn()
        if self.Phi is not None:
            out["beta"] = theta["beta"] + 0.02 * np.random.randn(*theta["beta"].shape)
        for k in self.peak_names:
            w = self.windows[k]
            out[k]["mu"] = np.clip(theta[k]["mu"] + 0.8 * np.random.randn(), w.mu_min, w.mu_max)
            out[k]["fwhm"] = np.clip(theta[k]["fwhm"] * np.exp(0.10 * np.random.randn()), w.fwhm_min, w.fwhm_max)
            out[k]["A"] = max(0.0, theta[k]["A"] * np.exp(0.15 * np.random.randn()))
            # toggle presence occasionally
            if np.random.rand() < 0.10:
                out[k]["z"] = 1 - theta[k]["z"]
            if self.cfg.use_pseudo_voigt:
                out[k]["eta"] = np.clip(theta[k]["eta"] + 0.05 * np.random.randn(), 0.0, 1.0)
        return out

    # Depending on your Sampler class, wire init/propose/log_posterior accordingly.
    
    def _build_priors(self, init_theta=None):
        """Build priors for all peaks, optionally centered around warm start values."""
        from .priors import build_peak_priors
        self.priors = build_peak_priors(self.cfg, self.windows, self.peak_names, init_theta=init_theta)
    
    def sample(self, init_theta=None):
        """Sample from the posterior using the configured sampler."""
        self._build_priors(init_theta=init_theta)
        sampler = Sampler(self, n_iter=self.cfg.n_iter, burn_in=self.cfg.burn_in, thin=self.cfg.thin)
        return sampler.run(init_theta=init_theta)
    
    def summarize(self, samples):
        """
        Summarize posterior. If we have a sequence of samples with z's, set
        confidence = mean(z_k). Else, fall back to a deterministic proxy:
        - 1.0 if area>0 and center inside window; else 0.0
        """
        result = {}
        if not samples:
            for k in self.peak_names:
                result[k] = {"center": 0.0, "fwhm": 0.0, "area": 0.0, "confidence": 0.0}
            return result

        # Case A: traces are provided as a list of dict-like theta samples:
        if isinstance(samples, dict) and "samples" in samples and samples["samples"]:
            thetas = samples["samples"]
            # mean over kept samples if they contain z's
            have_z_traces = all((k in s and "z" in s[k]) for s in thetas for k in self.peak_names)
            if have_z_traces:
                for k in self.peak_names:
                    zs = [int(s[k]["z"]) for s in thetas]
                    mu = float(np.mean([s[k]["mu"] for s in thetas]))
                    f  = float(np.mean([s[k]["fwhm"] for s in thetas]))
                    A  = float(np.mean([s[k]["A"] for s in thetas]))
                    result[k] = {"center": mu, "fwhm": f, "area": A, "confidence": float(np.mean(zs))}
                return result

            # Fallback: single representative sample but compute confidence via area>0
            s0 = thetas[0]
            for k in self.peak_names:
                w = self.windows[k]
                z = int(s0[k]["z"])
                A = float(s0[k]["A"])
                mu = float(s0[k]["mu"])
                f  = float(s0[k]["fwhm"])
                inside = (w.mu_min <= mu <= w.mu_max) and (A > 1e-9)
                result[k] = {"center": mu, "fwhm": f, "area": A, "confidence": 1.0 if (z==1 and inside) else 0.0}
            return result

        # Case B: completely custom sampler output—return neutral defaults
        for k in self.peak_names:
            result[k] = {"center": 0.0, "fwhm": 0.0, "area": 0.0, "confidence": 0.0}
        return result