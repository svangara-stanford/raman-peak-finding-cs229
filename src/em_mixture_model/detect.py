from typing import Dict, List, Tuple
import numpy as np


from src.types import PeakPrior, PeakResult
from .fit import em_fit
from .model import forward_sum, component, logistic_conf


# Try to import shared preprocessing; fall back to no-op if not present
try:
    from src.preprocessing import preprocess_spectrum
except Exception:
    def preprocess_spectrum(w: np.ndarray, y: np.ndarray, config: Dict) -> Tuple[np.ndarray,np.ndarray]:
        return w, y


def _mad(x: np.ndarray) -> float:
    med = np.median(x)
    return 1.4826 * np.median(np.abs(x - med))


def detect_peaks(
    wavenumbers: "np.ndarray",
    intensities: "np.ndarray",
    priors: "List[PeakPrior]",
    config: "Dict"
) -> "List[PeakResult]":
    """
    Canonical detect_peaks interface for EM mixture model.
    Assumes spectrum already clipped to region.
    Respects prior windows and emits row-complete results.
    """
    # Preprocess (shared)
    w, y = preprocess_spectrum(wavenumbers, intensities, config.get("preprocessing", {}))

    # Fit EM with bounded LS M-step
    params, resp, background = em_fit(w, y, priors, config.get("em", {}))

    # Build results
    yhat = forward_sum(w, params, config.get("em", {}).get("shape", "lorentzian"), background)
    resid = y - yhat
    sigma = _mad(resid)
    alpha = float(config.get("present_alpha", 3.0))
    conf_beta = float(config.get("conf_beta", 1.5))
    conf_s0   = float(config.get("conf_s0", 3.0))
    snr_window = float(config.get("snr_window_cm1", 15.0))

    results: List[PeakResult] = []
    for k, p in enumerate(priors):
        mu, fwhm, H = float(params[k,0]), float(params[k,1]), float(params[k,2])

        # Presence criterion: height above noise floor
        present = bool(H > max(0.0, alpha * sigma))

        # SNR-based confidence: compute local SNR using reconstructed component height at mu
        # Evaluate peak height at exactly mu on reconstructed component
        peak_height = float(component(np.array([mu]), mu, fwhm, H, config.get("em", {}).get("shape", "lorentzian"))[0]) if np.isfinite(mu) else 0.0
        # local std around mu
        mask = (w >= mu - snr_window) & (w <= mu + snr_window)
        local_std = float(np.std(resid[mask])) if np.any(mask) else float(np.std(resid))
        snr = peak_height / (local_std + 1e-12) if local_std > 0 else 0.0
        conf = logistic_conf(snr, beta=conf_beta, s0=conf_s0)
        if not present:
            conf = 0.0

        results.append(
            PeakResult(
                name=p.name,
                present=present,
                center=mu if present else 0.0,
                height=H if present else 0.0,
                fwhm=fwhm if present else 0.0,
                confidence=float(np.clip(conf, 0.0, 1.0))
            )
        )

    return results

