from scipy.signal import savgol_filter
from scipy.ndimage import median_filter
import numpy as np

import math
from pathlib import Path

def infer_grid_size(data_dir: Path, sample_file: str = "0.txt") -> int:
    """
    Look in data_dir/sample_file, count lines, and return the integer
    grid size (side length) assuming a square raster.
    """
    p = data_dir / sample_file
    with p.open("r") as f:
        n_lines = sum(1 for _ in f)
    grid_size = int(math.sqrt(n_lines))
    if grid_size * grid_size != n_lines:
        raise ValueError(
            f"Expected a perfect square number of spectra, "
            f"but got {n_lines} lines ({grid_size}×{grid_size} ≠ {n_lines})."
        )
    return grid_size


def load_spectrum(path: str) -> np.ndarray:
    """Load spectra from a txt file, skipping the first column which contains NaN values."""
    data = np.genfromtxt(path, delimiter='\t')
    if data.ndim == 1:
        data = data[np.newaxis, :]
    # Skip the first column which contains NaN values
    return data[:, 1:]


def despike(intensities: np.ndarray, kernel_size: int = 3, thresh: float = 3.0) -> np.ndarray:
    """
    Replace spikes beyond `thresh` × MAD with local median.
    
    Parameters:
    -----------
    intensities : np.ndarray
        Input intensity values
    kernel_size : int
        Size of median filter kernel
    thresh : float
        Threshold multiplier for MAD (Median Absolute Deviation)
        
    Returns:
    --------
    np.ndarray
        Despiked intensity values
    """
    med = median_filter(intensities, size=kernel_size)
    diff = intensities - med
    mad = np.median(np.abs(diff))
    mask = np.abs(diff) > thresh * mad
    cleaned = intensities.copy()
    cleaned[mask] = med[mask]
    return cleaned


def baseline_als(y: np.ndarray, lam: float = 1e5, p: float = 0.01, niter: int = 10) -> np.ndarray:
    """
    Asymmetric Least Squares baseline removal.
    
    This is the exact working version from robust_fitting.py that produces
    good results without being overly aggressive.
    
    Parameters:
    -----------
    y : np.ndarray
        Input intensity values
    lam : float
        Smoothness parameter
    p : float
        Asymmetry parameter
    niter : int
        Number of iterations
        
    Returns:
    --------
    np.ndarray
        Baseline estimate
    """
    L = len(y)
    if L < 3:  # Ensure valid length
        raise ValueError("Input array length must be at least 3 for baseline_als.")
    
    D = np.zeros((L-2, L))
    for i in range(L-2):
        D[i, i] = 1
        D[i, i+1] = -2
        D[i, i+2] = 1
    H = lam * D.T @ D
    w = np.ones(L)
    
    for _ in range(niter):
        W = np.diag(w)
        z = np.linalg.solve(W + H, w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    
    return z


def subtract_baseline(wavenumbers: np.ndarray, intensity: np.ndarray, 
                     method: str = "als", **kwargs) -> np.ndarray:
    """
    Remove baseline from spectrum using improved ALS method.
    
    This function now uses the improved ALS baseline removal by default,
    which preserves spectral features much better than the old polynomial method.
    
    Parameters:
    -----------
    wavenumbers : np.ndarray
        Wavenumber axis (for compatibility, not used in ALS)
    intensity : np.ndarray
        Intensity values
    method : str
        Baseline removal method: "als" (default, recommended) or "polynomial" (legacy)
    **kwargs
        Additional parameters passed to the baseline method
        
    Returns:
    --------
    np.ndarray
        Baseline-subtracted intensity values
    """
    if method.lower() == "als":
        # Use improved ALS baseline removal (default and recommended)
        baseline = baseline_als(intensity, **kwargs)
        result = intensity - baseline
        # Ensure no negative values
        result = np.maximum(result, 0)
        return result
    
    elif method.lower() == "polynomial":
        # Legacy polynomial method (kept for backward compatibility only)
        # WARNING: This method is known to produce poor results
        poly_order = kwargs.get('poly_order', 3)
        coeffs = np.polyfit(wavenumbers, intensity, poly_order)
        baseline = np.polyval(coeffs, wavenumbers)
        return intensity - baseline
    
    else:
        raise ValueError(f"Unknown baseline method: {method}. Use 'als' (recommended) or 'polynomial' (legacy).")


def denoise(intensity, window_length=None, polyorder=None):
    """
    Apply enhanced Savitzky–Golay filter with configurable parameters.
    
    The default parameters are loaded from configuration and provide better smoothing
    while preserving spectral features, based on the successful preprocessing
    pipeline from create_better_plots.py.
    
    Parameters:
    -----------
    intensity : np.ndarray
        Input intensity values
    window_length : int, optional
        Window length for Savitzky-Golay filter (default: from config, or 31)
    polyorder : int, optional
        Polynomial order for Savitzky-Golay filter (default: from config, or 2)
        
    Returns:
    --------
    np.ndarray
        Smoothed intensity values
    """
    # Load default parameters from config if not provided
    if window_length is None or polyorder is None:
        try:
            from .utils import load_params
            import os
            config_path = os.path.join(os.path.dirname(__file__), "config", "params.yaml")
            config = load_params(config_path)
            if window_length is None:
                window_length = config.get('savgol_window_length', 31)
            if polyorder is None:
                polyorder = config.get('savgol_polyorder', 2)
        except Exception:
            # Fallback to hardcoded defaults if config loading fails
            if window_length is None:
                window_length = 31
            if polyorder is None:
                polyorder = 2
    
    # Ensure window length is valid
    if window_length < 5:
        window_length = 5
    elif window_length > len(intensity):
        window_length = min(window_length, len(intensity) // 2 * 2 + 1)
    
    return savgol_filter(intensity, window_length, polyorder)


def process_spectrum_comprehensive(wavenumbers: np.ndarray, intensities: np.ndarray,
                                 clip_lower: float = 200.0, clip_upper: float = 800.0,
                                 verbose: bool = False) -> np.ndarray:
    """
    Process a Raman spectrum using the improved preprocessing pipeline.
    
    This function combines the best practices from robust_fitting.py:
    1. Data clipping between clip_lower-clip_upper cm^-1 (wavenumbers)
    2. Despiking to remove outliers
    3. Enhanced Savitzky-Golay smoothing
    4. ALS baseline removal
    5. Safety checks for positive intensities
    
    Parameters:
    -----------
    wavenumbers : np.ndarray
        Wavenumber axis (for compatibility)
    intensities : np.ndarray
        Raw intensity values
    clip_lower : float
        Lower bound for clipping window (default: 200.0 cm⁻¹)
    clip_upper : float
        Upper bound for clipping window (default: 800.0 cm⁻¹)
    verbose : bool
        Whether to print processing steps
        
    Returns:
    --------
    np.ndarray
        Processed spectrum with improved baseline removal and denoising
    """
    if verbose:
        print(f"Original length of intensities: {len(intensities)}")
    
    # Step 1: Data clipping using configurable window
    mask = (wavenumbers >= clip_lower) & (wavenumbers <= clip_upper)
    wavenumbers_clipped = wavenumbers[mask]
    intensities_clipped = intensities[mask]
    
    if verbose:
        print(f"Length after clipping ({clip_lower}-{clip_upper} cm^-1): {len(intensities_clipped)}")
        print(f"Wavenumber range: {wavenumbers_clipped.min():.1f} - {wavenumbers_clipped.max():.1f} cm^-1")
    
    # Step 2: Despiking
    y = despike(intensities_clipped)
    if verbose:
        print(f"Length after despike: {len(y)}")
    
    # Step 3: Enhanced Savitzky-Golay smoothing
    # Use configurable smoothing with larger window and lower polynomial order
    try:
        from .utils import load_params
        import os
        config_path = os.path.join(os.path.dirname(__file__), "config", "params.yaml")
        config = load_params(config_path)
        winlen = config.get('savgol_window_length', 71)
        polyorder = config.get('savgol_polyorder', 2)
    except Exception:
        # Fallback to hardcoded defaults if config loading fails
        winlen = 9
        polyorder = 2
    
    # Ensure window length is valid
    winlen = min(winlen, len(y) // 2 * 2 + 1)  # Use configurable window length
    if winlen < 5:
        winlen = 5
    if verbose:
        print(f"Using Savitzky-Golay window length: {winlen} (from config)")
    
    y = savgol_filter(y, window_length=winlen, polyorder=polyorder)
    if verbose:
        print(f"Length after Savitzky–Golay filter: {len(y)}")
    
    # Step 4: ALS baseline removal
    baseline = baseline_als(y)  # Use the working version without constraints
    if verbose:
        print(f"Length after baseline removal: {len(baseline)}")
    
    y_baselined = y - baseline
    
    # Step 5: Final safety check - ensure no negative values
    y_final = np.maximum(y_baselined, 0)
    
    if verbose:
        print(f"Length after preprocessing: {len(y_final)}")
    
    return y_final


def preprocess_spectrum_comprehensive(wavenumbers: np.ndarray, intensities: np.ndarray,
                                    method: str = "improved", clip_lower: float = 200.0,
                                    clip_upper: float = 800.0, verbose: bool = False) -> np.ndarray:
    """
    Main preprocessing function that provides different preprocessing methods.
    
    Parameters:
    -----------
    wavenumbers : np.ndarray
        Wavenumber axis
    intensities : np.ndarray
        Raw intensity values
    method : str
        Preprocessing method:
        - "improved" (default): Uses the new ALS-based pipeline
        - "legacy": Uses the old polynomial baseline subtraction
        - "custom": Allows manual control of parameters
    clip_lower : float
        Lower bound for clipping window (default: 200.0 cm⁻¹)
    clip_upper : float
        Upper bound for clipping window (default: 800.0 cm⁻¹)
    verbose : bool
        Whether to print processing information
        
    Returns:
    --------
    np.ndarray
        Processed spectrum
    """
    if method.lower() == "improved":
        # Use the improved pipeline from create_better_plots.py
        return process_spectrum_comprehensive(wavenumbers, intensities, 
                                            clip_lower=clip_lower, clip_upper=clip_upper,
                                            verbose=verbose)
    
    elif method.lower() == "legacy":
        # Use the old pipeline for backward compatibility
        baseline_subtracted = subtract_baseline(wavenumbers, intensities, method="polynomial")
        denoised = denoise(baseline_subtracted)
        return denoised
    
    elif method.lower() == "custom":
        # Allow users to manually configure the pipeline
        # This could be extended with additional parameters
        return process_spectrum_comprehensive(wavenumbers, intensities,
                                            clip_lower=clip_lower, clip_upper=clip_upper,
                                            verbose=verbose)
    
    else:
        raise ValueError(f"Unknown preprocessing method: {method}. Use 'improved', 'legacy', or 'custom'.")


# Main preprocessing function - now supports config-style invocation for EM module
def preprocess_spectrum(
    wavenumbers: np.ndarray,
    intensities: np.ndarray,
    *args,
    **kwargs,
):
    """
    Main preprocessing entry point.

    Supports two calling conventions:
      1. Legacy: preprocess_spectrum(wavenumbers, intensities, clip_lower=..., clip_upper=...)
         Returns the processed intensities array (np.ndarray).
      2. Config: preprocess_spectrum(wavenumbers, intensities, config_dict)
         Returns a tuple (clipped_wavenumbers, processed_intensities).
         The config dict may contain `lower_clip`, `upper_clip`, and optional `verbose`.
    """
    if args and isinstance(args[0], dict) and len(args) == 1 and not kwargs:
        config = args[0] or {}
        lower = config.get("lower_clip")
        upper = config.get("upper_clip")
        verbose = bool(config.get("verbose", False))

        if lower is None or upper is None:
            # Graceful no-op if clip bounds missing.
            return wavenumbers, intensities

        lower_f = float(lower)
        upper_f = float(upper)

        processed = process_spectrum_comprehensive(
            wavenumbers, intensities, clip_lower=lower_f, clip_upper=upper_f, verbose=verbose
        )

        mask = (wavenumbers >= lower_f) & (wavenumbers <= upper_f)
        clipped_wavenumbers = wavenumbers[mask]

        if processed.shape[0] != clipped_wavenumbers.shape[0]:
            min_len = min(processed.shape[0], clipped_wavenumbers.shape[0])
            processed = processed[:min_len]
            clipped_wavenumbers = clipped_wavenumbers[:min_len]

        return clipped_wavenumbers, processed

    clip_lower = kwargs.pop("clip_lower", None)
    clip_upper = kwargs.pop("clip_upper", None)

    if args:
        if clip_lower is None:
            clip_lower = args[0]
        if len(args) > 1 and clip_upper is None:
            clip_upper = args[1]

    if clip_lower is None:
        clip_lower = 200.0
    if clip_upper is None:
        clip_upper = 800.0

    verbose = bool(kwargs.pop("verbose", False))

    return process_spectrum_comprehensive(
        wavenumbers,
        intensities,
        clip_lower=float(clip_lower),
        clip_upper=float(clip_upper),
        verbose=verbose,
    )


# Legacy function for backward compatibility - now redirects to improved method
def preprocess_spectrum_legacy(wavenumbers: np.ndarray, intensities: np.ndarray) -> np.ndarray:
    """
    Legacy preprocessing function (kept for backward compatibility).
    
    WARNING: This function uses the old polynomial baseline subtraction
    method which is known to produce poor results. Use preprocess_spectrum()
    instead for better results.
    
    Parameters:
    -----------
    wavenumbers : np.ndarray
        Wavenumber axis
    intensities : np.ndarray
        Raw intensity values
        
    Returns:
    --------
    np.ndarray
        Processed spectrum using legacy polynomial baseline subtraction
    """
    # Apply old pipeline: polynomial baseline + basic denoising
    baseline_subtracted = subtract_baseline(wavenumbers, intensities, method="polynomial")
    denoised = denoise(baseline_subtracted, window_length=21, polyorder=3)  # Old defaults
    return denoised

