"""
Bayesian MCMC-based Raman peak detection.

This package encapsulates the legacy Bayesian peak finder (previously exposed via
``src/peak_detection_bayes.py``) and adapts it to the unified detection interface.
"""

from .detector import detect_peaks, load_model_from_priors

__all__ = [
    "detect_peaks",
    "load_model_from_priors",
]

