"""
Bayesian peak detection adapter for standardized output format.

This module provides a wrapper around the existing Bayesian peak detection
code to return standardized peak information for A1g_c, A1g_d, and Eg peaks.
"""

import numpy as np
from typing import Dict, Optional, Tuple, Any
from .peak_detection_bayes import detect_peaks
from .bayes_peak.engine import BayesPeakEngine, BayesPeakConfig
from .bayes_peak.priors import PeakWindow


def _default_windows() -> Dict[str, PeakWindow]:
    """
    Default windows for the three target peaks.
    
    This is kept for backward compatibility. For new code, use
    priors_io.priors_rows_to_windows() to load from CSV instead.
    
    Returns:
    --------
    Dict[str, PeakWindow]
        Dictionary mapping internal peak names to their windows
    """
    return {
        'a1g_c': PeakWindow(mu_min=590.0, mu_max=610.0, fwhm_min=35.0, fwhm_max=75.0),     # A1g (charged)
        'a1g_d': PeakWindow(mu_min=530.0, mu_max=550.0, fwhm_min=35.0, fwhm_max=75.0),    # A1g (discharged)  
        'eg': PeakWindow(mu_min=460.0, mu_max=490.0, fwhm_min=25.0, fwhm_max=65.0)         # Eg
    }


def fit_three_peaks_bayes(wavenumbers: np.ndarray, intensities: np.ndarray, 
                         conf_threshold: float = 0.90, **kwargs) -> Dict[str, Dict]:
    """
    Fit the three target peaks (A1g_c, A1g_d, Eg) using Bayesian peak detection.
    
    Parameters:
    -----------
    wavenumbers : np.ndarray
        Wavenumber axis (cm⁻¹)
    intensities : np.ndarray
        Intensity values (should be preprocessed)
    conf_threshold : float
        Confidence threshold for peak detection (default: 0.90)
    **kwargs : dict
        Additional parameters for Bayesian peak detection
        
    Returns:
    --------
    Dict[str, Dict]
        Dictionary with keys 'a1g_c', 'a1g_d', 'eg', each containing:
        - center: float (peak center in cm⁻¹)
        - fwhm: float (full width at half maximum in cm⁻¹)
        - model_y: np.ndarray (fitted component curve for this peak only)
        - confidence: float (Bayesian probability the peak exists, 0-1)
        - area: float (area under the peak component curve)
    """
    
    # Use default windows
    windows = _default_windows()
    
    cfg = BayesPeakConfig(
        background_type="none",
        p_exist_default=0.35,
    )
    engine = BayesPeakEngine(wavenumbers, intensities, cfg, windows=windows)
    
    # Optional warm start
    init_theta = None
    if cfg.warm_start:
        try:
            init_theta = _compute_warm_start_theta(wavenumbers, intensities, cfg, engine.windows, engine.peak_names)
        except Exception as _:
            init_theta = None  # fall back to default init
    
    samples = engine.sample(init_theta=init_theta)
    post = engine.summarize(samples)
    
    # Convert the results to the expected format
    result = {
        'a1g_c': {'center': 0.0, 'fwhm': 0.0, 'model_y': np.zeros_like(wavenumbers), 
                  'confidence': 0.0, 'area': 0.0},
        'a1g_d': {'center': 0.0, 'fwhm': 0.0, 'model_y': np.zeros_like(wavenumbers), 
                  'confidence': 0.0, 'area': 0.0},
        'eg': {'center': 0.0, 'fwhm': 0.0, 'model_y': np.zeros_like(wavenumbers), 
               'confidence': 0.0, 'area': 0.0}
    }
    
    # Map detected peaks to standardized names
    peak_name_mapping = {
        'a1g_c': 'a1g_c',
        'a1g_d': 'a1g_d',
        'eg': 'eg'
    }
    
    # Process detected peaks from the engine results
    for peak_name, peak_data in post.items():
        if peak_name in peak_name_mapping and peak_data.get('confidence', 0) >= conf_threshold:
            std_name = peak_name_mapping[peak_name]
            
            # Get the individual peak contribution
            if hasattr(engine, 'peak_component'):
                model_y = engine.peak_component(
                    peak_name, 
                    peak_data['center'], 
                    peak_data['fwhm'], 
                    peak_data['area']
                )
            else:
                # Fallback: create a simple peak model
                model_y = _create_simple_peak_model(wavenumbers, peak_data['center'], peak_data['fwhm'], peak_data['area'])
            
            # Calculate area under the peak component
            area = _integrate_component_area(wavenumbers, model_y, peak_data['center'], peak_data['fwhm'])
            
            result[std_name] = {
                'center': float(peak_data['center']),
                'fwhm': float(peak_data['fwhm']),
                'model_y': model_y,
                'confidence': float(peak_data['confidence']),
                'area': float(area)
            }
    
    return result


def _create_simple_peak_model(wavenumbers: np.ndarray, center: float, fwhm: float, height: float) -> np.ndarray:
    """
    Create a simple Lorentzian peak model as fallback.
    
    Parameters:
    -----------
    wavenumbers : np.ndarray
        Wavenumber axis
    center : float
        Peak center
    fwhm : float
        Full width at half maximum
    height : float
        Peak height
        
    Returns:
    --------
    np.ndarray
        Simple Lorentzian peak model
    """
    gamma = fwhm / 2.0
    return height * (gamma**2) / ((wavenumbers - center)**2 + gamma**2)


def _integrate_component_area(wavenumbers: np.ndarray, model_y: np.ndarray, 
                            center: Optional[float] = None, fwhm: Optional[float] = None) -> float:
    """
    Integrate the area under a peak component curve.
    
    Parameters:
    -----------
    wavenumbers : np.ndarray
        Wavenumber axis
    model_y : np.ndarray
        Peak component curve
    center : float, optional
        Peak center for windowing
    fwhm : float, optional
        Peak FWHM for windowing
        
    Returns:
    --------
    float
        Area under the peak component
    """
    if center is not None and fwhm is not None and np.isfinite(fwhm):
        # Integrate over a window around the peak
        lo, hi = center - 3*fwhm, center + 3*fwhm
        mask = (wavenumbers >= lo) & (wavenumbers <= hi)
    else:
        # Integrate over the entire range
        mask = np.ones_like(wavenumbers, dtype=bool)
    
    if mask.sum() < 2:
        return 0.0
    
    return float(np.trapz(model_y[mask], wavenumbers[mask]))


def _compute_warm_start_theta(x: np.ndarray,
                              y: np.ndarray,
                              cfg: BayesPeakConfig,
                              windows: Dict[str, Any],
                              peak_names) -> Dict[str, Any]:
    """
    Fast deterministic seed for MCMC:
      - within each peak window, find local max -> mu0, H0
      - estimate FWHM0 from half-height crossings
      - convert height->area for Lorentzian (A = 0.5*pi*H*FWHM)
      - assemble theta with small jitter
    Returns a complete theta dict compatible with engine/sampler.
    """
    theta = {}
    x = np.asarray(x)
    y = np.asarray(y)

    # Background beta: simple constant offset (median) if background basis present
    if hasattr(windows, "Phi") and windows.Phi is not None:
        # defensive: if using basis, let engine handle beta; else constant baseline
        pass
    
    # Add background beta if needed
    if hasattr(windows, "Phi") and windows.Phi is not None:
        theta["beta"] = np.zeros(windows.Phi.shape[1], dtype=float)

    # Global scale
    theta["log_s"] = 0.0 if cfg.use_global_scale else 0.0
    theta["sigma"] = max(np.std(y) * 0.1, 1e-6)

    # Helper: estimate FWHM in data space around a center index
    def _estimate_fwhm(xwin, ywin, mu0_idx) -> float:
        H0 = ywin[mu0_idx]
        half = H0 / 2.0
        # to the left
        li = mu0_idx
        while li > 0 and ywin[li] > half:
            li -= 1
        # to the right
        ri = mu0_idx
        n = ywin.size
        while ri < n - 1 and ywin[ri] > half:
            ri += 1
        return max(1e-6, float(xwin[min(ri, n-1)] - xwin[max(li, 0)]))

    rng = np.random.default_rng(42)
    for k in peak_names:
        xlo, xhi = windows[k].mu_min, windows[k].mu_max
        mask = (x >= xlo) & (x <= xhi)
        xw = x[mask]
        yw = y[mask]
        if xw.size < 5:
            # fallback: center at window mid
            mu0 = 0.5 * (xlo + xhi)
            H0  = max(yw.max() if yw.size else 0.0, 1e-6)
            f0  = max(10.0, (xhi - xlo) * 0.1)
        else:
            idx_max = int(np.argmax(yw))
            mu0 = float(xw[idx_max])
            H0 = float(max(yw[idx_max], 1e-6))
            try:
                f0 = float(_estimate_fwhm(xw, yw, idx_max))
                if not np.isfinite(f0) or f0 <= 0:
                    raise ValueError
            except Exception:
                f0 = max(10.0, (xhi - xlo) * 0.1)

        # Area from Lorentzian height param (engine supports PV too; height->area converter exists)
        A0 = 0.5 * np.pi * H0 * f0

        # Small jitter to avoid pathological identical starts
        j = cfg.warm_jitter_frac
        mu0  *= float(1.0 + j * rng.normal())
        f0   *= float(1.0 + j * rng.normal())
        A0   *= float(1.0 + j * rng.normal())

        theta[k] = {
            "z": 1,            # start as present; downstream gating may zero area
            "mu": mu0,
            "fwhm": max(1e-6, f0),
            "A": max(1e-12, A0),
        }

        if cfg.use_pseudo_voigt:
            theta[k]["eta"] = 1.0  # start as Lorentz-like; sampler will adjust

    return theta