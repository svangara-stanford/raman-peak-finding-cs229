"""
Line-scan Raman analysis suite.

This package provides preprocessing and analysis tools for line-scan Raman spectroscopy data.
"""

from .preprocessing import (
    load_spectrum,
    denoise,
    subtract_baseline,
    infer_grid_size,
    despike,
    baseline_als,
    process_spectrum_comprehensive,
    preprocess_spectrum_comprehensive,
    preprocess_spectrum,
    preprocess_spectrum_legacy
)
from .mapping import reshape_to_grid, smooth_map
from .utils import load_params
from .peak_detection_bayes import detect_peaks

__all__ = [
    'load_spectrum',
    'denoise',
    'subtract_baseline',
    'infer_grid_size',
    'despike',
    'baseline_als',
    'process_spectrum_comprehensive',
    'preprocess_spectrum_comprehensive',
    'preprocess_spectrum',
    'preprocess_spectrum_legacy',
    'reshape_to_grid',
    'smooth_map',
    'load_params',
    'detect_peaks'
]
