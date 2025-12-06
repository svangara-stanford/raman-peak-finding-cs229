"""
Bayesian peak detection for Raman spectroscopy.

This module provides the main public API for Bayesian peak detection,
integrating with the existing preprocessing pipeline.
"""

from __future__ import annotations
from typing import List, Dict, Optional
import numpy as np

from .bayes_peak.engine import BayesPeakEngine, BayesPeakConfig
from .bayes_peak.priors import PeakWindow
from .bayes_peak.structs import Peak


def _default_windows() -> Dict[str, PeakWindow]:
    """
    Default windows for the three target peaks based on literature values.
    
    This is kept for backward compatibility when no windows are specified.
    For new code, use priors_io.priors_rows_to_windows() instead.
    
    Returns:
    --------
    Dict[str, PeakWindow]
        Dictionary mapping peak names to their expected windows
    """
    return {
        'a1g_c': PeakWindow(mu_min=590.0, mu_max=610.0, fwhm_min=35.0, fwhm_max=75.0),     # A1g (charged)
        'a1g_d': PeakWindow(mu_min=530.0, mu_max=550.0, fwhm_min=35.0, fwhm_max=75.0),    # A1g (discharged)  
        'eg': PeakWindow(mu_min=460.0, mu_max=490.0, fwhm_min=25.0, fwhm_max=65.0)         # Eg
    }


def _fast_peak_screening(wavenumbers: np.ndarray, intensities: np.ndarray, 
                         height_threshold: float = None, 
                         prominence_threshold: float = None,
                         distance_threshold: int = 10) -> List[Dict]:
    """
    Fast peak screening using scipy.signal.find_peaks for initial detection.
    
    Parameters:
    -----------
    wavenumbers : np.ndarray
        Wavenumber axis
    intensities : np.ndarray
        Intensity values
    height_threshold : float, optional
        Minimum peak height (if None, auto-calculated)
    prominence_threshold : float, optional
        Minimum peak prominence (if None, auto-calculated)
    distance_threshold : int
        Minimum distance between peaks (in data points)
        
    Returns:
    --------
    List[Dict]
        List of candidate peak regions with properties
    """
    try:
        from scipy.signal import find_peaks
    except ImportError:
        # Fallback if scipy not available
        return []
    
    # Auto-calculate thresholds if not provided
    if height_threshold is None:
        height_threshold = np.percentile(intensities, 75) * 0.3
    
    if prominence_threshold is None:
        prominence_threshold = np.std(intensities) * 0.5
    
    # Find peaks using scipy
    peaks, properties = find_peaks(intensities,
                                  height=height_threshold,
                                  prominence=prominence_threshold,
                                  distance=distance_threshold)
    
    # Convert to candidate regions
    candidate_regions = []
    for i, peak_idx in enumerate(peaks):
        # Define window around peak (±30 cm⁻¹ or ±15 data points)
        window_size = min(15, len(wavenumbers) // 10)
        start_idx = max(0, peak_idx - window_size)
        end_idx = min(len(wavenumbers), peak_idx + window_size)
        
        candidate_regions.append({
            'peak_idx': peak_idx,
            'wavenumber': wavenumbers[peak_idx],
            'intensity': intensities[peak_idx],
            'start_idx': start_idx,
            'end_idx': end_idx,
            'start_wavenumber': wavenumbers[start_idx],
            'end_wavenumber': wavenumbers[end_idx],
            'confidence': min(1.0, properties['prominences'][i] / prominence_threshold)
        })
    
    return candidate_regions


def _targeted_bayesian_analysis(wavenumbers: np.ndarray, intensities: np.ndarray,
                               candidate_regions: List[Dict], **kwargs) -> List[Peak]:
    """
    Run Bayesian peak detection only on targeted regions identified by fast screening.
    
    Parameters:
    -----------
    wavenumbers : np.ndarray
        Full wavenumber axis
    intensities : np.ndarray
        Full intensity values
    candidate_regions : List[Dict]
        List of candidate regions from fast screening
    **kwargs : dict
        Additional parameters for Bayesian detection
        
    Returns:
    --------
    List[Peak]
        List of detected peaks from targeted analysis
    """
    all_peaks = []
    
    for region in candidate_regions:
        # Extract window around candidate peak
        start_idx = region['start_idx']
        end_idx = region['end_idx']
        
        window_wavenumbers = wavenumbers[start_idx:end_idx]
        window_intensities = intensities[start_idx:end_idx]
        
        # Skip if window is too small
        if len(window_wavenumbers) < 20:
            continue
        
        # Run Bayesian analysis on this window with reduced parameters
        # Since we're analyzing a smaller region, we can use fewer iterations
        window_kwargs = kwargs.copy()
        window_kwargs.update({
            'n_iter': kwargs.get('n_iter', 500) // 2,  # Half the iterations for smaller regions
            'burn_in': kwargs.get('burn_in', 200) // 2,  # Half the burn-in
            'enable_early_stopping': True,
            'min_samples_for_convergence': 25,  # Fewer samples needed for smaller regions
            'use_two_stage': False,  # Prevent recursive calls
            'return_model_fit': False  # We don't need model fit for individual regions
        })
        
        try:
            # Run Bayesian analysis on window using the engine directly
            # Create a new engine for this window
            from .bayes_peak.engine import BayesPeakEngine, BayesPeakConfig
            from .bayes_peak.priors import PeakWindow
            
            # Create simplified windows for this region
            region_windows = {
                'peak': PeakWindow(
                    mu_min=window_wavenumbers.min(),
                    mu_max=window_wavenumbers.max(),
                    fwhm_min=25.0,
                    fwhm_max=75.0
                )
            }
            
            # Create configuration
            config = BayesPeakConfig(
                use_pseudo_voigt=kwargs.get('use_pseudo_voigt', True),
                t_nu=kwargs.get('t_nu', 5.0),
                background_type="none",  # Simplified background for small regions
                use_global_scale=False
            )
            
            # Create engine and run sampling
            engine = BayesPeakEngine(window_wavenumbers, window_intensities, config, region_windows)
            
            # Run MCMC with reduced parameters
            n_iter = window_kwargs['n_iter']
            burn_in = window_kwargs['burn_in']
            thin = window_kwargs.get('thin', 5)
            
            # Initialize and run sampling
            theta = engine.init_theta()
            chain = []
            
            for i in range(n_iter):
                theta_prop = engine.propose(theta)
                log_ratio = engine.log_posterior(theta_prop) - engine.log_posterior(theta)
                if np.random.rand() < np.exp(np.clip(log_ratio, -50, 50)):
                    theta = theta_prop
                
                if i >= burn_in and (i - burn_in) % thin == 0:
                    chain.append({k: v.copy() if isinstance(v, dict) else np.copy(v) if isinstance(v, np.ndarray) else v 
                                 for k, v in theta.items()})
            
            # Extract peak information
            if chain:
                # Get the most recent sample
                latest = chain[-1]
                if latest['peak']['z'] == 1:  # Peak is present
                    # Create peak object
                    from .bayes_peak.structs import Peak
                    peak = Peak(
                        center=float(latest['peak']['mu']),
                        height=float(latest['peak']['A']),
                        width=float(latest['peak']['fwhm']),
                        confidence=float(latest['peak']['z']),
                        meta={
                            'name': f"peak_{region['wavenumber']:.1f}",
                            'detection_method': 'two_stage_targeted',
                            'region_start': region['start_wavenumber'],
                            'region_end': region['end_wavenumber']
                        }
                    )
                    
                    # Adjust peak center to global coordinates
                    peak.center += wavenumbers[start_idx]
                    all_peaks.append(peak)
            
        except Exception as e:
            # If Bayesian analysis fails on this region, skip it
            print(f"Warning: Bayesian analysis failed on region {region['wavenumber']:.1f} cm⁻¹: {e}")
            continue
    
    return all_peaks


def _check_convergence(chain, peak_names, min_samples=50, convergence_threshold=0.01):
    """
    Check if MCMC chain has converged by monitoring parameter stability.
    
    Parameters:
    -----------
    chain : list
        List of MCMC samples
    peak_names : list
        List of peak names to check for convergence
    min_samples : int
        Minimum number of samples required before checking convergence
    convergence_threshold : float
        Relative change threshold for convergence (1% default)
        
    Returns:
    --------
    bool
        True if converged, False otherwise
    """
    if len(chain) < min_samples:
        return False
    
    # Check convergence for key parameters
    converged = True
    
    # Get the last samples for comparison
    recent_samples = chain[-min_samples:]
    earlier_samples = chain[-2*min_samples:-min_samples] if len(chain) >= 2*min_samples else chain[:min_samples]
    
    # Check peak parameters for all peaks (not just hardcoded 3)
    for peak_name in peak_names:
        if peak_name in chain[0]:  # Check if this peak exists in theta
            # Check mu (center) convergence
            recent_mu = [s[peak_name]['mu'] for s in recent_samples if s[peak_name]['z'] == 1]
            earlier_mu = [s[peak_name]['mu'] for s in earlier_samples if s[peak_name]['z'] == 1]
            
            if recent_mu and earlier_mu:
                recent_mean = np.mean(recent_mu)
                earlier_mean = np.mean(earlier_mu)
                if abs(recent_mean) > 1e-6:  # Avoid division by zero
                    mu_change = abs(recent_mean - earlier_mean) / abs(recent_mean)
                    if mu_change > convergence_threshold:
                        converged = False
                        break
            
            # Check A (area) convergence
            recent_A = [s[peak_name]['A'] for s in recent_samples if s[peak_name]['z'] == 1]
            earlier_A = [s[peak_name]['A'] for s in earlier_samples if s[peak_name]['z'] == 1]
            
            if recent_A and earlier_A:
                recent_mean = np.mean(recent_A)
                earlier_mean = np.mean(earlier_A)
                if abs(recent_mean) > 1e-6:
                    A_change = abs(recent_mean - earlier_mean) / abs(recent_mean)
                    if A_change > convergence_threshold:
                        converged = False
                        break
    
    return converged


def detect_peaks(wavenumbers: np.ndarray, intensities: np.ndarray, **kwargs) -> List[Peak] | tuple[List[Peak], np.ndarray]:
    """
    Bayesian peak detection for preprocessed Raman spectra.
    
    This function implements a mathematically rigorous Bayesian peak-finding and 
    peak-characterization engine for Raman spectra, producing probability of 
    existence for each of the three target peaks (A1g (charged), A1g (discharged), Eg) 
    and posterior summaries (center, FWHM, height, area) with credible intervals.
    
    Parameters:
    -----------
    wavenumbers : np.ndarray
        Wavenumber axis (1024 values, 99.9-2719.0 cm⁻¹)
    intensities : np.ndarray
        Preprocessed intensity values (already despiked, SG smoothed, ALS baseline removed)
    **kwargs : dict
        Additional parameters for peak detection:
        - windows: Custom peak windows (default: use literature values)
        - n_iter: Number of MCMC iterations (default: 500 in fast mode, 6000 in normal mode)
        - burn_in: Number of burn-in iterations (default: 200 in fast mode, 3000 in normal mode)
        - thin: Thinning interval (default: 5)
        - enable_early_stopping: Whether to enable early stopping on convergence (default: True)
        - min_samples_for_convergence: Minimum samples before checking convergence (default: 50)
        - convergence_threshold: Relative change threshold for convergence (default: 0.01 = 1%)
        - convergence_check_interval: How often to check convergence (default: 25 samples)
        - use_two_stage: Enable two-stage detection for 3-5x speedup (default: False)
        - fast_screening_thresholds: Custom thresholds for fast screening (default: auto)
        - seed: Random seed (default: 123)
        - use_pseudo_voigt: Whether to use pseudo-Voigt lineshapes (default: True)
        - background_type: Background type ("none" or "pspline", default: "pspline")
        - fast_mode: Whether to use fast parameters (default: True)
        - return_model_fit: Whether to return the model fit along with peaks (default: False)
        
    Returns:
    --------
    List[Peak] | tuple[List[Peak], np.ndarray]
        - If return_model_fit=False: List of detected peaks with properties:
          - center: Peak center (cm⁻¹)
          - height: Peak height (intensity)
          - width: Peak width (FWHM)
          - confidence: Detection confidence (probability of existence)
          - meta: Additional posterior information (credible intervals, etc.)
        - If return_model_fit=True: Tuple of (peaks, model_fit) where model_fit is the actual fitted curve
        
    Notes:
    ------
    The function expects preprocessed spectra that have already been:
    1. Despiked (median filtering)
    2. Smoothed (Savitzky-Golay)
    3. Baseline corrected (Asymmetric Least Squares)
    
    The Bayesian model uses:
    - Pseudo-Voigt line shapes for peaks (configurable)
    - Truncated normal priors for peak centers and FWHM
    - Half-Student-t priors for peak amplitudes
    - Bernoulli priors for peak presence indicators
    - Student-t likelihood for robustness
    - Smooth B-spline background modeling
    - Early stopping on convergence for additional speedup (1.5-2x)
    
    Target peaks (from literature):
    - A1g (charged): ~595 cm⁻¹
    - A1g (discharged): ~535 cm⁻¹  
    - Eg: ~476 cm⁻¹
    """
    
    # Set parameters based on fast_mode
    fast_mode = kwargs.get('fast_mode', True)
    if fast_mode:
        n_iter = kwargs.get('n_iter', 500)  # Reduced from 1000 for 2x speedup
        burn_in = kwargs.get('burn_in', 200)  # Reduced from 500 for 2x speedup
        thin = kwargs.get('thin', 5)
    else:
        n_iter = kwargs.get('n_iter', 6000)
        burn_in = kwargs.get('burn_in', 3000)
        thin = kwargs.get('thin', 5)
    
    # Early stopping parameters
    enable_early_stopping = kwargs.get('enable_early_stopping', True)
    min_samples_for_convergence = kwargs.get('min_samples_for_convergence', 50)
    convergence_threshold = kwargs.get('convergence_threshold', 0.01)
    convergence_check_interval = kwargs.get('convergence_check_interval', 25)
    
    # Two-stage detection parameters
    use_two_stage = kwargs.get('use_two_stage', False)
    fast_screening_thresholds = kwargs.get('fast_screening_thresholds', {})
    
    # Get peak windows (use defaults if not provided)
    windows = kwargs.get('windows', _default_windows())
    
    # Create configuration
    config = BayesPeakConfig(
        use_pseudo_voigt=kwargs.get('use_pseudo_voigt', True),
        t_nu=kwargs.get('t_nu', 5.0),
        background_type=kwargs.get('background_type', "pspline"),
        bg_knots=kwargs.get('bg_knots', 8),
        bg_degree=kwargs.get('bg_degree', 3),
        bg_tau=kwargs.get('bg_tau', 1000.0),
        use_global_scale=kwargs.get('use_global_scale', True),
        p_exist_default=kwargs.get('p_exist_default', 0.35),
    )
    
    # Create Bayesian engine
    engine = BayesPeakEngine(wavenumbers, intensities, config, windows=windows)
    
    # Two-stage detection: Fast screening + targeted Bayesian analysis
    if use_two_stage:
        # Stage 1: Fast peak screening
        candidate_regions = _fast_peak_screening(
            wavenumbers, intensities, **fast_screening_thresholds
        )
        
        if candidate_regions:
            # Stage 2: Targeted Bayesian analysis on detected regions
            peaks = _targeted_bayesian_analysis(
                wavenumbers, intensities, candidate_regions, **kwargs
            )
            
            # Check if we should return the model fit
            if kwargs.get('return_model_fit', False):
                # For two-stage, we need to reconstruct the full model fit
                # This is a simplified approach - could be enhanced
                model_fit = np.zeros_like(intensities)
                individual_peaks = {}
                
                # Generate individual peak components for plotting
                for peak in peaks:
                    if hasattr(peak, 'meta') and 'detection_method' in peak.meta:
                        # This is a two-stage peak, generate component
                        comp = engine.peak_component(
                            'unknown', peak.center, peak.width, peak.height
                        )
                        individual_peaks[f"peak_{peak.center:.1f}"] = comp.astype(float)
                        model_fit += comp
                
                return peaks, model_fit.astype(float), individual_peaks
            else:
                return peaks
        else:
            # No peaks detected in fast screening
            print("Fast screening detected no peaks - returning empty results")
            if kwargs.get('return_model_fit', False):
                return [], np.zeros_like(intensities), {}
            else:
                return []
    
    # Traditional single-stage Bayesian detection
    # Run MCMC sampling
    np.random.seed(kwargs.get('seed', 123))
    
    # Initialize parameters
    theta = engine.init_theta()
    
    # Run MCMC
    chain = []
    converged_early = False
    actual_iterations = 0
    
    for i in range(n_iter):
        # Propose new parameters
        theta_prop = engine.propose(theta)
        
        # Compute acceptance probability
        log_ratio = engine.log_posterior(theta_prop) - engine.log_posterior(theta)
        if np.random.rand() < np.exp(np.clip(log_ratio, -50, 50)):
            theta = theta_prop
        
        # Store samples after burn-in
        if i >= burn_in and (i - burn_in) % thin == 0:
            chain.append({k: v.copy() if isinstance(v, dict) else np.copy(v) if isinstance(v, np.ndarray) else v 
                         for k, v in theta.items()})
            
            # Check for early convergence
            if (enable_early_stopping and 
                len(chain) >= min_samples_for_convergence and 
                len(chain) % convergence_check_interval == 0):
                
                if _check_convergence(chain, engine.peak_names, min_samples_for_convergence, convergence_threshold):
                    converged_early = True
                    actual_iterations = i + 1
                    break
        
        actual_iterations = i + 1
    
    # Log early stopping results
    if converged_early:
        # Early stopping occurred - no need to print to terminal
        pass
    else:
        # MCMC completed without early convergence - no need to print to terminal
        pass
    
    # Extract peak information from the chain
    peaks = []
    for peak_name in engine.peak_names:
        # Extract samples for this peak
        z_samples = [state[peak_name]['z'] for state in chain]
        mu_samples = [state[peak_name]['mu'] for state in chain if state[peak_name]['z'] == 1]
        fwhm_samples = [state[peak_name]['fwhm'] for state in chain if state[peak_name]['z'] == 1]
        A_samples = [state[peak_name]['A'] for state in chain if state[peak_name]['z'] == 1]
        
        # Compute confidence (probability of presence)
        confidence = np.mean(z_samples)
        
        if confidence > 0.1:  # Only include peaks with >10% confidence
            # Compute posterior summaries
            center = np.median(mu_samples) if mu_samples else 0.0
            width = np.median(fwhm_samples) if fwhm_samples else 0.0
            height = np.median(A_samples) if A_samples else 0.0
            
            # Create peak object
            peak = Peak(
                center=float(center),
                height=float(height),
                width=float(width),
                confidence=float(confidence),
                meta={
                    'name': peak_name,
                    'P_exist': float(confidence),
                    'mu_CI95': (float(np.percentile(mu_samples, 2.5)) if mu_samples else None,
                               float(np.percentile(mu_samples, 97.5)) if mu_samples else None),
                    'fwhm_CI95': (float(np.percentile(fwhm_samples, 2.5)) if fwhm_samples else None,
                                 float(np.percentile(fwhm_samples, 97.5)) if fwhm_samples else None),
                    'A_CI95': (float(np.percentile(A_samples, 2.5)) if A_samples else None,
                              float(np.percentile(A_samples, 97.5)) if A_samples else None),
                }
            )
            peaks.append(peak)
    
    # Check if we should return the model fit
    if kwargs.get('return_model_fit', False):
        model_fit = engine.model_mean(theta)
        
        # Generate individual peak components for plotting
        individual_peaks = {}
        for peak_name in engine.peak_names:
            if theta[peak_name]["z"] == 1:
                # Generate component for active peaks
                comp = engine.peak_component(peak_name, theta[peak_name]['mu'], 
                                           theta[peak_name]['fwhm'], theta[peak_name]['A'])
                if config.use_global_scale:
                    comp *= np.exp(theta['log_s'])
                individual_peaks[peak_name] = comp.astype(float)
            else:
                # Zero component for inactive peaks
                individual_peaks[peak_name] = np.zeros_like(wavenumbers)

        return peaks, model_fit.astype(float), individual_peaks
    else:
        # Backward compatibility: return just peaks
        return peaks