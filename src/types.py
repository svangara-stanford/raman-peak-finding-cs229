from __future__ import annotations

"""
Common dataclasses and type aliases shared across peak detection modules.

These structures provide a uniform contract for reading priors, exchanging
per-peak results between algorithms, and writing standardized CSV outputs.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class PeakPrior:
    """
    Prior constraints for a single Raman peak.

    Parameters are derived from the end-members CSV files provided with the
    dataset.  Each prior defines bounds on the expected center and FWHM of the
    peak; algorithms may use the named prior for initialization and regularisation.
    """

    name: str
    center_min: float
    center_max: float
    fwhm_min: float
    fwhm_max: float


@dataclass
class PeakResult:
    """
    Normalised representation of a detected peak.

    Algorithms must emit one `PeakResult` per prior.  When a peak is not present
    in the spectrum, `present` should be False and all numeric parameters set to
    zero.  Confidence values are expected in [0, 1].
    """

    name: str
    present: bool
    center: float
    height: float
    fwhm: float
    confidence: float


DetectPeaksReturn = List[PeakResult]
DetectConfig = Dict[str, object]


