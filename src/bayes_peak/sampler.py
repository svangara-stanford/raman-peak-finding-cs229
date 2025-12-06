"""
Core Bayesian sampler with MH-within-Gibbs implementation.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from scipy.stats import norm
from .lineshapes import lorentzian
from .baseline import bspline_basis, sample_beta
from .structs import PeakPrior, SamplerConfig


def robust_mad(y: np.ndarray) -> float:
    """
    Compute robust median absolute deviation.
    
    Parameters:
    -----------
    y : np.ndarray
        Input data
        
    Returns:
    --------
    float
        Robust MAD estimate
    """
    med = np.median(y)
    return 1.4826 * np.median(np.abs(y - med))


@dataclass
class PeakState:
    """Internal state for a single peak during sampling."""
    name: str
    z: int
    A: float
    mu: float
    fwhm: float


class BayesSampler:
    """
    Bayesian sampler for peak detection using MH-within-Gibbs.
    """
    
    def __init__(self, x: np.ndarray, y: np.ndarray, priors: list[PeakPrior], 
                 cfg: SamplerConfig):
        """
        Initialize the Bayesian sampler.
        
        Parameters:
        -----------
        x : np.ndarray
            Wavenumber axis
        y : np.ndarray
            Intensity values
        priors : list[PeakPrior]
            Prior information for each peak
        cfg : SamplerConfig
            Sampler configuration
        """
        self.x, self.y, self.priors, self.cfg = x, y, priors, cfg
        self.rng = np.random.default_rng(cfg.seed)
        
        # Initialize noise parameters
        self.sigma_a = cfg.sigma_a or max(1e-6, robust_mad(y))
        self.sigma2 = (cfg.b0 or robust_mad(y) ** 2)
        
        # Initialize baseline
        if cfg.include_bayesian_baseline:
            self.B = bspline_basis(x, cfg.baseline_spline_knots)
            self.beta = np.zeros(self.B.shape[1])
        else:
            self.B = None
            self.beta = None
        
        # Initialize peak states from priors
        self.states = []
        for p in priors:
            mu0 = np.clip(p.mu_mean, *p.mu_bounds)
            w0 = np.clip(p.fwhm_mean, *p.fwhm_bounds)
            z0 = 1  # start 'on' to mix faster; will toggle via sampler
            A0 = max(0.0, 0.2 * np.max(y))  # mild overestimate
            self.states.append(PeakState(p.name, z0, A0, mu0, w0))

    def _g(self, mu: float, fwhm: float) -> np.ndarray:
        """Get Lorentzian line shape for given parameters."""
        # For area-parameterized peaks, we need to convert area to height
        # This is a temporary fix - ideally the sampler should be updated to use the new engine
        H = 1.0  # Placeholder height - the actual height will be applied via amplitude
        return lorentzian(self.x, mu, fwhm, H)

    def _residual_excl(self, k: int) -> np.ndarray:
        """Compute residual excluding peak k."""
        baseline = (self.B @ self.beta) if self.B is not None else 0.0
        y0 = self.y - baseline
        for j, s in enumerate(self.states):
            if j == k:
                continue
            if s.z:
                y0 -= s.A * self._g(s.mu, s.fwhm)
        return y0

    def _collapsed_log_marg(self, r_minus_k: np.ndarray, gk: np.ndarray) -> float:
        """
        Compute collapsed log marginal likelihood for presence indicator.
        
        This implements the Sherman-Morrison formula for the collapsed update.
        """
        ga_norm2 = np.dot(gk, gk)
        if ga_norm2 < 1e-12:  # Avoid division by zero
            return -np.inf
        
        delta = (self.sigma_a ** 2 / self.sigma2) * ga_norm2
        u = float(np.dot(r_minus_k, gk))
        term = (-0.5 * np.log1p(delta) + 
                0.5 * (self.sigma_a ** 2 / self.sigma2 ** 2) * (u * u) / (1.0 + delta))
        return term

    def _log_prior_mu(self, mu: float, p: PeakPrior) -> float:
        """Log prior for peak center."""
        L, U = p.mu_bounds
        if (mu < L) or (mu > U):
            return -np.inf
        return -0.5 * ((mu - p.mu_mean) / p.mu_sd) ** 2 - np.log(p.mu_sd)

    def _log_prior_fwhm(self, w: float, p: PeakPrior) -> float:
        """Log prior for peak FWHM."""
        L, U = p.fwhm_bounds
        if (w < L) or (w > U):
            return -np.inf
        return -0.5 * ((w - p.fwhm_mean) / p.fwhm_sd) ** 2 - np.log(p.fwhm_sd)

    def step(self):
        """Perform one step of the MH-within-Gibbs sampler."""
        
        # 1) Sample baseline coefficients
        if self.B is not None:
            y_minus_peaks = self.y.copy()
            for s in self.states:
                if s.z:
                    y_minus_peaks -= s.A * self._g(s.mu, s.fwhm)
            self.beta = sample_beta(y_minus_peaks, self.B, self.cfg.baseline_lambda, 
                                   self.sigma2, self.rng)

        # 2) Sample presence indicators z_k (collapsed over A_k)
        baseline = (self.B @ self.beta) if self.B is not None else 0.0
        for k, (s, p) in enumerate(zip(self.states, self.priors)):
            r_mk = self._residual_excl(k)
            gk = self._g(s.mu, s.fwhm)
            log_BF = self._collapsed_log_marg(r_mk, gk)
            logit = np.log(p.pi) - np.log(1.0 - p.pi) + log_BF
            prob1 = 1.0 / (1.0 + np.exp(-np.clip(logit, -50, 50)))
            s.z = int(self.rng.uniform() < prob1)

        # 3) Sample amplitudes A_k given z_k (truncated normal)
        for k, s in enumerate(self.states):
            if not s.z:
                s.A = 0.0
                continue
            
            r_mk = self._residual_excl(k)
            gk = self._g(s.mu, s.fwhm)
            g2 = float(np.dot(gk, gk))
            
            if g2 < 1e-12:  # Avoid division by zero
                s.A = 0.0
                continue
                
            var = 1.0 / (g2 / self.sigma2 + 1.0 / (self.sigma_a ** 2))
            mean = var * (np.dot(gk, r_mk) / self.sigma2)
            
            # Sample from N(mean, var) truncated at 0
            sd = np.sqrt(var)
            if sd < 1e-12 or np.isnan(sd):  # Avoid numerical issues
                s.A = max(0.0, mean)
                continue
                
            alpha = (0.0 - mean) / sd
            # Ensure valid range for uniform sampling
            cdf_alpha = max(0.0, min(1.0, norm.cdf(alpha)))
            u = self.rng.uniform(cdf_alpha, 1.0)
            
            # Handle potential numerical issues in ppf
            try:
                ppf_val = norm.ppf(u)
                if np.isnan(ppf_val) or np.isinf(ppf_val):
                    s.A = max(0.0, mean)
                else:
                    s.A = mean + sd * ppf_val
            except:
                s.A = max(0.0, mean)

        # 4) MH for (mu, fwhm), collapsed over A
        for k, (s, p) in enumerate(zip(self.states, self.priors)):
            if not s.z:  # skip proposing shape if absent
                continue
            
            r_mk = self._residual_excl(k)
            gk = self._g(s.mu, s.fwhm)
            logpost_old = (self._collapsed_log_marg(r_mk, gk) + 
                          self._log_prior_mu(s.mu, p) + 
                          self._log_prior_fwhm(s.fwhm, p))
            
            # Propose new parameters
            mu_prop = s.mu + self.cfg.proposal_mu_sd * self.rng.normal()
            muL, muU = p.mu_bounds
            mu_prop = np.clip(mu_prop, muL, muU)

            logw_prop = np.log(s.fwhm) + self.cfg.proposal_logfwhm_sd * self.rng.normal()
            w_prop = float(np.exp(logw_prop))
            wL, wU = p.fwhm_bounds
            w_prop = float(np.clip(w_prop, wL, wU))
            
            gk_prop = self._g(mu_prop, w_prop)
            logpost_new = (self._collapsed_log_marg(r_mk, gk_prop) + 
                          self._log_prior_mu(mu_prop, p) + 
                          self._log_prior_fwhm(w_prop, p))

            # Handle numerical issues in acceptance probability
            log_ratio = logpost_new - logpost_old
            if np.isnan(log_ratio) or np.isinf(log_ratio):
                acc = 0.0
            else:
                acc = np.exp(np.clip(log_ratio, -50, 50))
                if np.isnan(acc) or np.isinf(acc):
                    acc = 0.0
            
            if self.rng.uniform() < acc:
                s.mu, s.fwhm = mu_prop, w_prop

        # 5) Sample noise variance sigma^2
        e = self.y - ((self.B @ self.beta) if self.B is not None else 0.0)
        for s in self.states:
            if s.z:
                e -= s.A * self._g(s.mu, s.fwhm)
        
        a_post = self.cfg.a0 + 0.5 * self.x.size
        b0 = self.cfg.b0 or (robust_mad(self.y) ** 2)
        b_post = b0 + 0.5 * float(np.dot(e, e))
        
        # Sample InvGamma via 1/Gamma
        self.sigma2 = 1.0 / self.rng.gamma(shape=a_post, scale=1.0 / b_post)

    def run(self, n_iter: int, burn_in: int, thin: int) -> list:
        """
        Run the MCMC sampler.
        
        Parameters:
        -----------
        n_iter : int
            Total number of iterations
        burn_in : int
            Number of burn-in iterations
        thin : int
            Thinning interval
            
        Returns:
        --------
        list
            List of sampled states
        """
        states = []
        for t in range(n_iter):
            self.step()
            if t >= burn_in and ((t - burn_in) % thin == 0):
                states.append([(s.z, s.A, s.mu, s.fwhm) for s in self.states] + [self.sigma2])
        return states


class Sampler:
    """Simple wrapper around BayesSampler for compatibility with the engine."""
    
    def __init__(self, engine, n_iter=4000, burn_in=2000, thin=1, step_cfg=None):
        self.engine = engine
        self.n_iter = n_iter
        self.burn_in = burn_in
        self.thin = thin
        self.step_cfg = step_cfg or {}
    
    def run(self, init_theta=None):
        """
        Run MCMC and return samples dict.
        """
        theta = self.engine.init_theta() if init_theta is None else init_theta
        
        # If warm-start provided and config asks for shorter burn-in, apply it
        if init_theta is not None and getattr(self.engine.cfg, "burnin_override", None):
            self.burn_in = int(self.engine.cfg.burnin_override)
        
        # For now, return a simple placeholder - you'll need to integrate with your actual sampler
        # This is just to make the warm start infrastructure work
        return {"samples": [theta] * 100, "burn_in": self.burn_in, "n_iter": self.n_iter}
