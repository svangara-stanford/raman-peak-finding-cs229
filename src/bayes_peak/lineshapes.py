from __future__ import annotations
import numpy as np

def lorentz_height(x: np.ndarray, mu: float, fwhm: float, H: float) -> np.ndarray:
    """Lorentzian parameterized by height H and FWHM."""
    return H / (1.0 + 4.0 * ((x - mu) / fwhm) ** 2)

def gaussian_height(x: np.ndarray, mu: float, fwhm: float, H: float) -> np.ndarray:
    """Gaussian parameterized by height H and FWHM."""
    # relation: sigma = fwhm / (2 * sqrt(2*ln 2))
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return H * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

def pseudo_voigt_height(x: np.ndarray, mu: float, fwhm: float, H: float, eta: float) -> np.ndarray:
    r"""
    Pseudo-Voigt as a convex mixture of Lorentzian and Gaussian shapes, both height-parameterized.
    eta \in [0,1] is the Lorentzian fraction.
    """
    eta = np.clip(eta, 0.0, 1.0)
    return eta * lorentz_height(x, mu, fwhm, H) + (1.0 - eta) * gaussian_height(x, mu, fwhm, H)

def area_to_height_lorentz(A: float, fwhm: float) -> float:
    """Convert Lorentzian area A to height H."""
    return (2.0 * A) / (np.pi * fwhm)

def area_to_height_gauss(A: float, fwhm: float) -> float:
    """Convert Gaussian area A to height H."""
    # Area = H * fwhm * sqrt(pi/(4 ln 2))
    return A / (fwhm * np.sqrt(np.pi / (4.0 * np.log(2.0))))

def area_to_height_pv(A: float, fwhm: float, eta: float) -> float:
    """
    Approximate area->height conversion for pseudo-Voigt by mixing the
    Lorentzian and Gaussian conversions with the same eta.
    """
    eta = np.clip(eta, 0.0, 1.0)
    H_L = area_to_height_lorentz(A, fwhm)
    H_G = area_to_height_gauss(A, fwhm)
    return eta * H_L + (1.0 - eta) * H_G

# Backward compatibility functions
def lorentzian(x: np.ndarray, center: float, width: float, height: float = None) -> np.ndarray:
    """
    Backward compatibility function for the old lorentzian signature.
    
    Parameters:
    -----------
    x : np.ndarray
        Wavenumber axis
    center : float
        Peak center (mu)
    width : float
        Peak width (FWHM)
    height : float, optional
        Peak height. If None, returns normalized lineshape.
        
    Returns:
    --------
    np.ndarray
        Lorentzian lineshape values
    """
    if height is None:
        height = 1.0
    return lorentz_height(x, center, width, height)

# -----------------------------
# Batch / vectorized utilities
# -----------------------------
import numpy as _np

def lorentz_height_batch(x: _np.ndarray,
                         mu: _np.ndarray,
                         fwhm: _np.ndarray,
                         H: _np.ndarray) -> _np.ndarray:
    """
    Vectorized Lorentzian, height-parameterized.
    Shapes:
      x     : (n_x,)
      mu    : (n_peaks,)
      fwhm  : (n_peaks,)
      H     : (n_peaks,)
    Returns:
      (n_peaks, n_x) array of peak values.
    """
    x2   = _np.asarray(x)[_np.newaxis, :]         # (1, n_x)
    mu2  = _np.asarray(mu)[:, _np.newaxis]        # (n_peaks, 1)
    f2   = _np.asarray(fwhm)[:, _np.newaxis]      # (n_peaks, 1)
    H2   = _np.asarray(H)[:, _np.newaxis]         # (n_peaks, 1)
    return H2 / (1.0 + 4.0 * ((x2 - mu2) / (f2 + 1e-12))**2)

def pseudo_voigt_height_batch(x: _np.ndarray,
                              mu: _np.ndarray,
                              fwhm: _np.ndarray,
                              H: _np.ndarray,
                              eta: _np.ndarray) -> _np.ndarray:
    """
    Vectorized pseudo-Voigt (height-parameterized) as eta*Lorentz + (1-eta)*Gaussian.
    Shapes:
      x     : (n_x,)
      mu    : (n_peaks,)
      fwhm  : (n_peaks,)
      H     : (n_peaks,)
      eta   : (n_peaks,)   # Lorentzian fraction in [0,1]
    Returns:
      (n_peaks, n_x) array.
    """
    x2   = _np.asarray(x)[_np.newaxis, :]         # (1, n_x)
    mu2  = _np.asarray(mu)[:, _np.newaxis]        # (n_peaks, 1)
    f2   = _np.asarray(fwhm)[:, _np.newaxis]      # (n_peaks, 1)
    H2   = _np.asarray(H)[:, _np.newaxis]         # (n_peaks, 1)
    e2   = _np.asarray(eta)[:, _np.newaxis]       # (n_peaks, 1)

    # Lorentzian part (height-param)
    L = H2 / (1.0 + 4.0 * ((x2 - mu2) / (f2 + 1e-12))**2)
    # Gaussian part (height-param)
    sigma = f2 / (2.0 * _np.sqrt(2.0 * _np.log(2.0)))
    G = H2 * _np.exp(-0.5 * ((x2 - mu2) / (sigma + 1e-12))**2)

    return e2 * L + (1.0 - e2) * G
