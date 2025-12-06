"""
Adapter around the legacy Bayesian peak detection implementation.

The long-term goal is to relocate the full Bayesian engine into this package.  For the
initial re-organization we wrap the existing ``peak_detection_bayes.detect_peaks`` entry
point so that downstream code can depend on ``src.bayesian`` without refactoring all
call sites at once.
"""

from __future__ import annotations

from typing import Iterable, List, Mapping, Optional, Tuple

import numpy as np

from ..peak_detection import DetectedPeak, DetectionResult, PeakIdentifier

# Legacy implementation (to be migrated)
from .. import peak_detection_bayes as legacy_bayesian


def load_model_from_priors(prior_rows: Iterable[Mapping[str, str]]):
    """
    Convenience wrapper that converts priors CSV rows into Bayesian peak windows.
    """
    from ..priors_io import priors_rows_to_windows

    return priors_rows_to_windows(list(prior_rows))


def _legacy_peak_to_detected(peak) -> DetectedPeak:
    """Convert a ``bayes_peak.structs.Peak`` to the unified ``DetectedPeak``."""
    identifier = peak.meta.get("name") if peak.meta else None
    if identifier is None:
        identifier = peak.meta.get("label") if peak.meta else None if peak.meta else None
    if not identifier:
        identifier = peak.meta.get("peak_id") if peak.meta else None
    if not identifier:
        identifier = "peak"

    return DetectedPeak(
        identifier=identifier,
        center=float(peak.center),
        height=float(peak.height),
        width=float(peak.width),
        confidence=float(peak.confidence),
        metadata=peak.meta,
    )


def detect_peaks(
    wavenumbers: np.ndarray,
    intensities: np.ndarray,
    *,
    expected_peak_ids: Optional[Iterable[PeakIdentifier]] = None,
    return_model_fit: bool = False,
    **kwargs,
) -> DetectionResult:
    """
    Run Bayesian detection via the legacy implementation and convert the results.
    """
    output = legacy_bayesian.detect_peaks(
        wavenumbers,
        intensities,
        return_model_fit=return_model_fit,
        **kwargs,
    )

    if return_model_fit:
        peaks, model_fit = output
    else:
        peaks = output
        model_fit = None

    detected = [_legacy_peak_to_detected(peak) for peak in peaks]

    result = DetectionResult(
        peaks=detected,
        model_fit=model_fit.tolist() if isinstance(model_fit, np.ndarray) else model_fit,
        diagnostics=None,
    )

    if expected_peak_ids is not None:
        result = result.ensure_all_peaks(expected_peak_ids)

    return result

