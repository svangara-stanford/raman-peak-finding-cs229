"""
Neural amortized Bayesian inference for Raman peak detection.

The amortized model mimics the posterior summaries produced by the Bayesian MCMC
detector, enabling fast prediction at inference time.  The module below defines the
public API; training/inference implementations will be added subsequently.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..peak_detection import DetectedPeak, DetectionResult, PeakIdentifier


@dataclass
class AmortizedBayesConfig:
    """Configuration for the amortized Bayesian detector."""

    model_path: Optional[Path] = None
    confidence_calibration: str = "none"  # e.g. "temperature", "isotonic"


def load_model(path: Path):
    """Load a trained amortized model from disk."""
    raise NotImplementedError("Amortized Bayesian model loading not yet implemented.")


def detect_peaks(
    wavenumbers: np.ndarray,
    intensities: np.ndarray,
    *,
    prior_windows=None,
    expected_peak_ids: Optional[Sequence[PeakIdentifier]] = None,
    config: Optional[AmortizedBayesConfig] = None,
) -> DetectionResult:
    """
    Predict Bayesian peak parameters using a neural network surrogate.
    """
    if config is None:
        config = AmortizedBayesConfig()

    peaks: list[DetectedPeak] = []

    result = DetectionResult(peaks=peaks)
    if expected_peak_ids is not None:
        result = result.ensure_all_peaks(expected_peak_ids)

    return result

