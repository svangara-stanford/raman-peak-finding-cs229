"""
Bayesian peak detection module for Raman spectroscopy.

This module implements a mathematically rigorous Bayesian peak-finding and 
peak-characterization engine for Raman spectra, producing probability of 
existence for each target peak and posterior summaries with credible intervals.
"""

from .structs import Peak, PeakPrior, SamplerConfig
from .engine import BayesPeakEngine, BayesPeakConfig
from .priors import PeakWindow
from .lineshapes import (
    lorentz_height, gaussian_height, pseudo_voigt_height,
    area_to_height_lorentz, area_to_height_gauss, area_to_height_pv
)
from .background import bspline_design_matrix, second_diff_penalty_matrix

__all__ = [
    'Peak', 'PeakPrior', 'SamplerConfig', 'BayesPeakEngine', 'BayesPeakConfig',
    'PeakWindow', 'lorentz_height', 'gaussian_height', 'pseudo_voigt_height',
    'area_to_height_lorentz', 'area_to_height_gauss', 'area_to_height_pv',
    'bspline_design_matrix', 'second_diff_penalty_matrix'
]
