"""
Unified interfaces and shared utilities for Raman peak detection modules.

Each detection backend (e.g., Bayesian, EM mixture model, VAE, amortized Bayesian,
NMF/PCA) is expected to expose a ``detect_peaks`` function returning a sequence of
``DetectedPeak`` objects.  The helper dataclasses defined here provide a common
language for interchange between modules, downstream evaluation code, and CSV I/O.
"""

from .results import DetectedPeak, DetectionResult, PeakIdentifier

__all__ = [
    "DetectedPeak",
    "DetectionResult",
    "PeakIdentifier",
]

