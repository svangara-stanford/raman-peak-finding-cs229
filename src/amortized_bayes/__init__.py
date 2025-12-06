"""
Public API for amortized Bayesian peak detection.

This package currently exposes both the legacy detector interface (used by the
shared demo tooling) and the lightweight MVP utilities introduced for the fast
training/inference pipeline.
"""

from .detector import AmortizedBayesConfig, detect_peaks, load_model
from .detect import detect_peaks_mvp

__all__ = [
    "AmortizedBayesConfig",
    "detect_peaks",
    "detect_peaks_mvp",
    "load_model",
]