from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np
from scipy.optimize import least_squares


from .model import forward_sum, component
from src.types import PeakPrior


@dataclass
class EMConfig:
    shape: str = "lorentzian"          # "lorentzian" | "gaussian"
    max_iter: int = 50
    tol: float = 1e-4
    background: Optional[float] = 0.0  # constant background term (optional)
    # responsibility smoothing/epsilon to avoid division-by-zero
    resp_eps: float = 1e-9
    refine_seeds: bool = True          # try local maxima within prior windows
    # bounds inflation factor in case priors are very tight
    min_fwhm: float = 2.0              # fallback minimum fwhm in cm^-1
    min_height: float = 0.0


def _init_params_from_priors(priors: List[PeakPrior]) -> np.ndarray:
    K = len(priors)
    params = np.zeros((K,3), dtype=float)
    for k,p in enumerate(priors):
        mu0 = 0.5*(p.center_min + p.center_max)
        fw0 = max(0.5*(p.fwhm_min + p.fwhm_max), 1e-3)
        H0  = 0.0  # set later based on y max
        params[k] = [mu0, fw0, H0]
    return params


def _refine_mu_with_local_maxima(
    x: np.ndarray, y: np.ndarray, priors: List[PeakPrior], params: np.ndarray
):
    # simple refinement: choose local argmax within prior window if it exists
    for k,p in enumerate(priors):
        mask = (x >= p.center_min) & (x <= p.center_max)
        if not np.any(mask):
            continue
        xi, yi = x[mask], y[mask]
        if yi.size < 3:
            continue
        j = int(np.argmax(yi))
        params[k,0] = float(xi[j])


def _compute_responsibilities(
    x: np.ndarray,
    params: np.ndarray,
    yhat_components: np.ndarray,
    background: float,
    resp_eps: float
) -> np.ndarray:
    """
    yhat_components: (n, K) component-only (no background) contributions at x
    returns r: (n, K) with rows summing to 1 (soft attribution by contribution)
    """
    contrib = np.maximum(yhat_components, 0.0)
    denom = np.sum(contrib, axis=1, keepdims=True) + resp_eps
    r = contrib / denom
    return r


def _bounds_from_priors(priors: List[PeakPrior], cfg: EMConfig) -> Tuple[np.ndarray,np.ndarray]:
    K = len(priors)
    lb = np.zeros((K,3), dtype=float)
    ub = np.zeros((K,3), dtype=float)
    for k,p in enumerate(priors):
        lb[k,0] = p.center_min
        ub[k,0] = p.center_max
        # FWHM
        fmin = max(p.fwhm_min, cfg.min_fwhm)
        fmax = max(p.fwhm_max, fmin + 1e-6)
        lb[k,1] = fmin
        ub[k,1] = fmax
        # Height
        lb[k,2] = cfg.min_height
        ub[k,2] = np.inf
    return lb, ub


def _component_matrix(
    x: np.ndarray, params: np.ndarray, shape: str
) -> np.ndarray:
    n, K = x.size, params.shape[0]
    C = np.zeros((n, K), dtype=float)
    for k in range(K):
        mu, fwhm, H = params[k]
        C[:,k] = component(x, mu, fwhm, H=1.0, shape=shape)  # unit-height basis
    return C


def em_fit(
    x: np.ndarray,
    y: np.ndarray,
    priors: List[PeakPrior],
    config: Dict
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Returns:
      params: (K,3) optimized [mu, fwhm, H]
      responsibilities: (n,K)
      background: float (possibly same as input if fixed)
    """
    cfg = EMConfig(**config) if config is not None else EMConfig()
    K = len(priors)
    n = x.size

    params = _init_params_from_priors(priors)
    if cfg.refine_seeds:
        _refine_mu_with_local_maxima(x, y, priors, params)

    # initialize heights to share max(y)
    ymax = float(np.max(y)) if np.size(y) else 1.0
    params[:,2] = ymax / max(K,1)

    lb, ub = _bounds_from_priors(priors, cfg)
    background = float(cfg.background or 0.0)

    prev_obj = np.inf
    for it in range(cfg.max_iter):
        # E-step: compute soft responsibilities from current component contributions
        # Build per-component contributions at current params (height included)
        contrib = np.zeros((n, K), dtype=float)
        for k in range(K):
            mu, fwhm, H = params[k]
            contrib[:,k] = component(x, mu, fwhm, H, cfg.shape)

        yhat = np.sum(contrib, axis=1) + background
        r = _compute_responsibilities(x, params, contrib, background, cfg.resp_eps)

        # M-step: update each component by weighted LS to the residual (removing others)
        for k in range(K):
            def resid(vec):
                mu_k, fwhm_k, H_k = vec
                # target: y - sum_{j != k} c_j - background
                target = y - (yhat - contrib[:,k])
                pred_k = component(x, mu_k, fwhm_k, H_k, cfg.shape)
                w = r[:,k]
                return np.sqrt(np.maximum(w, 0.0)) * (target - pred_k)

            lbk = lb[k]
            ubk = ub[k]
            x0 = params[k].copy()
            res = least_squares(resid, x0, bounds=(lbk, ubk), method="trf", xtol=1e-9, ftol=1e-9, gtol=1e-9, max_nfev=5000)
            params[k] = res.x

        # optional: re-estimate background as nonnegative mean residual (simple)
        if cfg.background is None:
            yhat = forward_sum(x, params, cfg.shape, background=0.0)
            background = max(0.0, float(np.median(y - yhat)))

        # check convergence
        yhat = forward_sum(x, params, cfg.shape, background)
        obj = float(np.mean((y - yhat) ** 2))
        rel_improve = (prev_obj - obj) / (abs(prev_obj) + 1e-12)
        if rel_improve < cfg.tol:
            break
        prev_obj = obj

    # final responsibilities with updated params
    contrib = np.zeros((n, K), dtype=float)
    for k in range(K):
        mu, fwhm, H = params[k]
        contrib[:,k] = component(x, mu, fwhm, H, cfg.shape)
    r = _compute_responsibilities(x, params, contrib, background, cfg.resp_eps)

    return params, r, background

