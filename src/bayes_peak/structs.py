"""
Data structures and configuration for Bayesian peak detection.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple
import numpy as np


@dataclass
class Peak:
    """Peak data structure for detected peaks."""
    center: float
    height: float
    width: float   # FWHM
    confidence: float
    meta: Optional[Dict[str, Any]] = None  # posterior intervals etc.


@dataclass
class PeakPrior:
    """Prior information for a single peak."""
    name: str
    mu_mean: float
    mu_bounds: Tuple[float, float]
    mu_sd: float
    fwhm_mean: float
    fwhm_bounds: Tuple[float, float]
    fwhm_sd: float
    pi: float  # prior presence prob


@dataclass
class SamplerConfig:
    """Configuration for the Bayesian sampler."""
    n_iter: int = 6000
    burn_in: int = 3000
    thin: int = 5
    seed: int = 123
    include_bayesian_baseline: bool = False
    baseline_spline_knots: int = 20
    baseline_lambda: float = 1e5  # links to ALS scale
    sigma_a: Optional[float] = None  # if None, infer from data robustly
    a0: float = 2.0
    b0: Optional[float] = None  # if None, infer from MAD
    proposal_mu_sd: float = 0.8
    proposal_logfwhm_sd: float = 0.15
    target_accept: Tuple[float, float] = (0.2, 0.4)
