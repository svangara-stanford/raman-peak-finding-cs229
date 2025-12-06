from __future__ import annotations

from typing import Dict, List

import numpy as np

from src.types import PeakPrior

BACKGROUND_LABEL = "__background__"


def _window_mask(axis: np.ndarray, lower: float, upper: float) -> np.ndarray:
    mask = (axis >= lower) & (axis <= upper)
    if not np.any(mask):
        # Fallback to the closest indices if the interval is outside the axis range
        idx_lower = np.argmin(np.abs(axis - lower))
        idx_upper = np.argmin(np.abs(axis - upper))
        lo, hi = sorted((idx_lower, idx_upper))
        mask = np.zeros_like(axis, dtype=bool)
        mask[lo : hi + 1] = True
    return mask


def _compute_scores(
    component: np.ndarray,
    window_axis: np.ndarray,
    window_mask: np.ndarray,
) -> float:
    in_window = component[window_mask]
    if in_window.size == 0:
        return float("-inf")
    peak_height = float(np.max(in_window))
    area = float(np.trapz(in_window, window_axis[window_mask]))
    return peak_height + 0.1 * area


def map_components_to_peaks(
    components: np.ndarray,
    w_resampled: np.ndarray,
    priors: List[PeakPrior],
) -> Dict[int, str]:
    """
    Assign basis components to peak names using prior windows.

    Parameters
    ----------
    components:
        Array of basis components with shape (n_components, input_len).
    w_resampled:
        Resampled wavenumber axis used during fitting.
    priors:
        Ordered list of priors for the target region.

    Returns
    -------
    dict[int, str]
        Mapping from component index to peak name. Exactly one component is
        labeled as '__background__'.
    """
    n_components = components.shape[0]
    assignments: Dict[int, str] = {}
    used = set()

    peak_union_mask = np.zeros_like(w_resampled, dtype=bool)

    for prior in priors:
        window_mask = _window_mask(w_resampled, prior.center_min, prior.center_max)
        peak_union_mask |= window_mask
        best_idx = None
        best_score = float("-inf")
        for idx in range(n_components):
            if idx in used:
                continue
            score = _compute_scores(components[idx], w_resampled, window_mask)
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx is not None:
            assignments[best_idx] = prior.name
            used.add(best_idx)

    unassigned = [idx for idx in range(n_components) if idx not in assignments]

    if not np.any(peak_union_mask):
        peak_union_mask[:] = True

    if unassigned:
        background_scores = []
        outside_mask = ~peak_union_mask
        if not np.any(outside_mask):
            outside_mask = np.ones_like(peak_union_mask, dtype=bool)
        for idx in unassigned:
            component = components[idx]
            edge_energy = float(np.trapz(component[outside_mask], w_resampled[outside_mask]))
            smoothness = float(np.sum(np.abs(np.diff(component))))
            background_scores.append((edge_energy - 0.01 * smoothness, idx))
        _, background_idx = max(background_scores, key=lambda pair: pair[0])
        assignments[background_idx] = BACKGROUND_LABEL
        used.add(background_idx)
        # If more remain, leave them unassigned so downstream code can ignore them
    else:
        # All components assigned; promote the lowest-energy component to background
        energy = [float(np.trapz(components[idx], w_resampled)) for idx in assignments]
        min_idx = int(np.argmin(np.asarray(energy)))
        comp_indices = list(assignments.keys())
        assignments[comp_indices[min_idx]] = BACKGROUND_LABEL

    return assignments

