### src/robust-fitting.py
"""
robust-fitting.py

Pipeline for Raman spectra preprocessing:
 1. Despiking
 2. Savitzky–Golay smoothing
 3. Baseline removal (Asymmetric Least Squares)
 4. PCA denoising
"""
import argparse
import numpy as np
from sklearn.decomposition import PCA
from scipy.signal import savgol_filter
from scipy.ndimage import median_filter
import matplotlib.pyplot as plt

# --- Step 1: Despiking ---
def despike(intensities: np.ndarray, kernel_size: int = 3, thresh: float = 3.0) -> np.ndarray:
    """Replace spikes beyond `thresh` × MAD with local median."""
    med = median_filter(intensities, size=kernel_size)
    diff = intensities - med
    mad = np.median(np.abs(diff))
    mask = np.abs(diff) > thresh * mad
    cleaned = intensities.copy()
    cleaned[mask] = med[mask]
    return cleaned

# --- Step 2 & 4: Savgol smoothing and PCA denoise ---
def pca_denoise(intensities: np.ndarray, n_components: int = 5) -> np.ndarray:
    """Denoise spectrum via reconstruction from first `n_components` principal components."""
    X = intensities.reshape(1, -1)
    pca = PCA(n_components=min(n_components, X.shape[1] - 1))
    scores = pca.fit_transform(X)
    recon = pca.inverse_transform(scores)
    return recon.ravel()

# --- Step 3: Baseline removal using ALS ---
def baseline_als(y: np.ndarray, lam: float = 1e5, p: float = 0.01, niter: int = 10) -> np.ndarray:
    """Asymmetric Least Squares baseline removal."""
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

# --- Full processing pipeline ---
def process_spectrum(wavenumbers: np.ndarray, intensities: np.ndarray) -> np.ndarray:
    """Process a Raman spectrum using robust preprocessing methods."""
    print(f"Original length of intensities: {len(intensities)}")
    y = despike(intensities)
    print(f"Length after despike: {len(y)}")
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
        winlen = 71
        polyorder = 2
    
    # Ensure window length is valid
    winlen = min(winlen, len(y) // 2 * 2 + 1)  # Use configurable window length
    if winlen < 5:
        winlen = 5
    print(f"Using Savitzky-Golay window length: {winlen} (from config)")
    y = savgol_filter(y, window_length=winlen, polyorder=polyorder)
    print(f"Length after Savitzky–Golay filter: {len(y)}")
    base = baseline_als(y)
    print(f"Length after baseline removal: {len(base)}")
    y_baselined = y - base
    # Skip PCA denoising for single spectrum
    y_final = y_baselined
    print(f"Length after preprocessing: {len(y_final)}")
    return y_final

# --- CLI entrypoint ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process a single spectrum with preprocessing.")
    parser.add_argument("--data-file", required=True, help="Path to data/<n>.txt")
    parser.add_argument("--line", type=int, required=True, help="Line number to extract from file")
    parser.add_argument("--xscale", default="data/x-scale.txt", help="Path to wavenumber axis")
    parser.add_argument("--plot", action="store_true", help="Show plot of original vs processed spectrum")
    args = parser.parse_args()
    
    wvn = np.loadtxt(args.xscale)
    data = np.genfromtxt(args.data_file, delimiter='\t')
    if data.ndim == 1:
        data = data[np.newaxis, :]
    
    # Skip the first column which contains NaN values
    spec = data[args.line, 1:]  # Start from column 1 to skip NaN column
    
    # Ensure wavenumbers and spectrum have the same length
    min_len = min(len(wvn), len(spec))
    wvn = wvn[:min_len]
    spec = spec[:min_len]
    
    proc = process_spectrum(wvn, spec)
    
    print(f"\nProcessed spectrum from line {args.line}")
    print(f"Original intensity range: [{spec.min():.2f}, {spec.max():.2f}]")
    print(f"Processed intensity range: [{proc.min():.2f}, {proc.max():.2f}]")
    
    if args.plot:
        plt.figure(figsize=(10, 6))
        plt.plot(wvn, spec, 'b-', alpha=0.7, label='Original')
        plt.plot(wvn, proc, 'r-', label='Processed')
        plt.xlabel('Wavenumber (cm⁻¹)')
        plt.ylabel('Intensity')
        plt.title(f'Spectrum Processing - Line {args.line}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
