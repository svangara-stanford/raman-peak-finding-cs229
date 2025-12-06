from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Tuple

import numpy as np
from scipy.optimize import nnls

from src.preprocessing import preprocess_spectrum
from src.types import PeakPrior, PeakResult

BACKGROUND_LABEL = "__background__"
EPS = 1e-12


@dataclass(frozen=True)
class ModelArtifacts:
    method: str
    components: np.ndarray
    w_axis: np.ndarray
    coef_percentiles: np.ndarray
    scaler_percentile: float
    shift_strategy: str
    global_shift: float
    scale_defaults: Dict[str, float]
    mean_vector: np.ndarray | None


def _load_model_artifacts(path: Path) -> ModelArtifacts:
    data = np.load(path, allow_pickle=False)
    method = str(data["method"][0])
    w_axis = np.asarray(data["w_axis"], dtype=np.float32)
    components = np.asarray(data["components"], dtype=np.float32)
    coef_percentiles = np.asarray(data["coef_percentiles"], dtype=np.float32)
    scaler_percentile = float(data["scaler_percentile"][0]) if "scaler_percentile" in data else 95.0
    shift_strategy = str(data["shift_strategy"][0]) if "shift_strategy" in data else "per_spectrum_min"
    global_shift = float(data["global_shift"][0]) if "global_shift" in data else 0.0
    scale_defaults = {
        "median": float(data["scale_median"][0]) if "scale_median" in data else 1.0,
        "mean": float(data["scale_mean"][0]) if "scale_mean" in data else 1.0,
        "min": float(data["scale_min"][0]) if "scale_min" in data else 0.0,
        "max": float(data["scale_max"][0]) if "scale_max" in data else 1.0,
    }
    mean_vector = np.asarray(data["mean_vector"], dtype=np.float32) if "mean_vector" in data else None
    return ModelArtifacts(
        method=method,
        components=components,
        w_axis=w_axis,
        coef_percentiles=coef_percentiles,
        scaler_percentile=scaler_percentile,
        shift_strategy=shift_strategy,
        global_shift=global_shift,
        scale_defaults=scale_defaults,
        mean_vector=mean_vector,
    )


def _load_mapping(path: Path) -> Tuple[Dict[int, str], Dict[int, float]]:
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if "component_to_peak" in payload:
        mapping_raw = payload["component_to_peak"]
        centers_raw = payload.get("peak_centers", {})
    else:
        mapping_raw = payload
        centers_raw = {}
    mapping = {int(k): str(v) for k, v in mapping_raw.items()}
    centers = {int(k): float(v) for k, v in centers_raw.items()}
    return mapping, centers


def _resample(
    wavenumbers: np.ndarray,
    processed: np.ndarray,
    target_axis: np.ndarray,
) -> np.ndarray:
    resampled = np.interp(target_axis, wavenumbers, processed).astype(np.float32)
    return np.nan_to_num(resampled, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


def _apply_shift_and_scale(
    spectrum: np.ndarray,
    scaler_percentile: float,
    shift_strategy: str,
    global_shift: float,
    override_shift: float | None = None,
    override_scale: float | None = None,
) -> Tuple[np.ndarray, float, float]:
    if override_shift is not None:
        shift = float(override_shift)
    elif shift_strategy == "per_spectrum_min":
        min_val = float(spectrum.min())
        shift = -min_val if min_val < 0.0 else 0.0
    else:
        shift = float(global_shift)

    shifted = spectrum + shift

    if override_scale is not None:
        scale = float(override_scale)
    else:
        scale = float(np.percentile(shifted, scaler_percentile))
        if not np.isfinite(scale) or scale <= 0.0:
            scale = float(np.max(shifted))
        if not np.isfinite(scale) or scale <= 0.0:
            scale = 1.0

    scaled = shifted / scale
    scaled = np.clip(scaled, a_min=0.0, a_max=None)

    return scaled.astype(np.float32), shift, scale


def _project_nmf(components: np.ndarray, spectrum: np.ndarray) -> np.ndarray:
    coef, _ = nnls(components.T, spectrum)
    return coef.astype(np.float32)


def _project_pca(
    components: np.ndarray,
    spectrum: np.ndarray,
    mean_vector: np.ndarray | None,
) -> np.ndarray:
    if mean_vector is None:
        raise ValueError("PCA artifacts missing mean_vector required for projection.")
    centered = spectrum - mean_vector
    return (centered @ components.T).astype(np.float32)


def _window_mask(axis: np.ndarray, lower: float, upper: float) -> np.ndarray:
    mask = (axis >= lower) & (axis <= upper)
    if not np.any(mask):
        idx_lower = np.argmin(np.abs(axis - lower))
        idx_upper = np.argmin(np.abs(axis - upper))
        lo, hi = sorted((idx_lower, idx_upper))
        mask = np.zeros_like(axis, dtype=bool)
        mask[lo : hi + 1] = True
    return mask


def _find_peak_center(
    component: np.ndarray,
    axis: np.ndarray,
    prior: PeakPrior | None,
    cached_centers: Dict[int, float],
    idx: int,
) -> Tuple[float, int]:
    if idx in cached_centers:
        target = float(cached_centers[idx])
        center_idx = int(np.argmin(np.abs(axis - target)))
        return axis[center_idx], center_idx

    if prior is not None:
        mask = _window_mask(axis, prior.center_min, prior.center_max)
    else:
        mask = np.ones_like(axis, dtype=bool)
    if not np.any(mask):
        mask = np.ones_like(axis, dtype=bool)
    window_component = component[mask]
    window_axis = axis[mask]
    if window_component.size == 0:
        center_idx = int(np.argmax(component))
        return axis[center_idx], center_idx
    local_idx = int(np.argmax(window_component))
    center_idx = np.where(mask)[0][0] + local_idx
    return float(window_axis[local_idx]), center_idx


def _estimate_fwhm(axis: np.ndarray, profile: np.ndarray, peak_idx: int) -> float:
    if profile.size == 0 or peak_idx < 0 or peak_idx >= profile.size:
        return 0.0
    peak_height = float(profile[peak_idx])
    if peak_height <= EPS:
        return 0.0
    half_height = peak_height * 0.5

    left_idx = peak_idx
    while left_idx > 0 and profile[left_idx] >= half_height:
        left_idx -= 1
    right_idx = peak_idx
    while right_idx < profile.size - 1 and profile[right_idx] >= half_height:
        right_idx += 1

    left_cross = float(axis[left_idx])
    right_cross = float(axis[right_idx])

    if left_idx < peak_idx:
        frac = (half_height - profile[left_idx]) / (profile[left_idx + 1] - profile[left_idx] + EPS)
        left_cross = float(
            axis[left_idx] + frac * (axis[left_idx + 1] - axis[left_idx])
        )
    if right_idx > peak_idx:
        frac = (half_height - profile[right_idx]) / (profile[right_idx - 1] - profile[right_idx] + EPS)
        right_cross = float(
            axis[right_idx] + frac * (axis[right_idx - 1] - axis[right_idx])
        )
    width = max(right_cross - left_cross, 0.0)
    return float(width)


def _logistic_confidence(value: float, beta: float, s0: float) -> float:
    return float(1.0 / (1.0 + np.exp(-beta * (value - s0))))


def _presence_threshold(
    coef: float,
    tau: float,
    default_tau: float,
) -> bool:
    threshold = tau if tau is not None else default_tau
    return coef > threshold


def detect_peaks(
    wavenumbers: "np.ndarray",
    intensities: "np.ndarray",
    priors: "List[PeakPrior]",
    config: "Dict",
) -> "List[PeakResult]":
    """
    Detect Raman peaks by projecting a spectrum onto fitted NMF/PCA components.
    """
    preprocessing_cfg = config.get("preprocessing", {})
    nmf_pca_cfg = config.get("nmf_pca", {})

    model_path = Path(nmf_pca_cfg.get("model_path"))
    mapping_path = Path(nmf_pca_cfg.get("mapping_path"))
    method = nmf_pca_cfg.get("method", "nmf")

    artifacts = _load_model_artifacts(model_path)
    if artifacts.method != method:
        raise ValueError(
            f"Requested method '{method}' but artifacts were fit with '{artifacts.method}'."
        )
    mapping, cached_centers = _load_mapping(mapping_path)

    processed_result = preprocess_spectrum(wavenumbers, intensities, preprocessing_cfg)
    if isinstance(processed_result, tuple) and len(processed_result) == 2:
        clipped_w, processed = processed_result
    else:
        lower = preprocessing_cfg.get("lower_clip")
        upper = preprocessing_cfg.get("upper_clip")
        if lower is None or upper is None:
            raise ValueError("Preprocessing config must include lower_clip and upper_clip.")
        mask = (wavenumbers >= float(lower)) & (wavenumbers <= float(upper))
        clipped_w = wavenumbers[mask]
        processed = np.asarray(processed_result, dtype=np.float32)

    clipped_w = np.asarray(clipped_w, dtype=np.float32)
    processed = np.asarray(processed, dtype=np.float32)

    if processed.shape[0] != clipped_w.shape[0]:
        min_len = min(processed.shape[0], clipped_w.shape[0])
        processed = processed[:min_len]
        clipped_w = clipped_w[:min_len]

    resampled = _resample(clipped_w, processed, artifacts.w_axis)

    scaled, shift_applied, scale_applied = _apply_shift_and_scale(
        resampled,
        scaler_percentile=artifacts.scaler_percentile,
        shift_strategy=artifacts.shift_strategy,
        global_shift=artifacts.global_shift,
    )

    if artifacts.method == "nmf":
        coefs = _project_nmf(artifacts.components, scaled)
        coef_for_presence = coefs
        coef_total = float(np.sum(coefs)) + EPS
    elif artifacts.method == "pca":
        coefs = _project_pca(artifacts.components, scaled, artifacts.mean_vector)
        coef_for_presence = np.abs(coefs)
        coef_total = float(np.sum(np.abs(coefs))) + EPS
    else:
        raise ValueError(f"Unknown artifacts method '{artifacts.method}'.")

    default_tau = nmf_pca_cfg.get("tau")
    beta = float(nmf_pca_cfg.get("conf_beta", 8.0))
    s0 = float(nmf_pca_cfg.get("conf_s0", 0.05))
    height_rescale = bool(nmf_pca_cfg.get("height_rescale", True))

    prior_by_name = {p.name: p for p in priors}

    results: List[PeakResult] = []

    for prior in priors:
        assigned_idx = None
        for comp_idx, name in mapping.items():
            if name == prior.name:
                assigned_idx = comp_idx
                break

        if assigned_idx is None:
            results.append(
                PeakResult(
                    name=prior.name,
                    present=False,
                    center=0.0,
                    height=0.0,
                    fwhm=0.0,
                    confidence=0.0,
                )
            )
            continue

        coef_value = float(coefs[assigned_idx])
        presence_coef = float(coef_for_presence[assigned_idx])
        default_component_tau = (
            float(artifacts.coef_percentiles[assigned_idx, 0])
            if artifacts.coef_percentiles.shape[0] > assigned_idx
            else 0.02
        )

        tau_override = None
        if isinstance(default_tau, Mapping):
            tau_override = float(default_tau.get(prior.name, default_component_tau))
        elif isinstance(default_tau, (int, float)):
            tau_override = float(default_tau)

        present = _presence_threshold(presence_coef, tau_override, default_component_tau)

        basis = artifacts.components[assigned_idx]
        reconstructed_profile = coef_value * basis
        profile_positive = np.abs(reconstructed_profile) if artifacts.method == "pca" else reconstructed_profile

        center_wavenumber, center_idx = _find_peak_center(
            profile_positive,
            artifacts.w_axis,
            prior_by_name.get(prior.name),
            cached_centers,
            assigned_idx,
        )

        peak_profile = profile_positive
        if height_rescale:
            peak_value = float(peak_profile[center_idx]) * scale_applied
            peak_value = max(peak_value - shift_applied, 0.0)
        else:
            peak_value = float(peak_profile[center_idx])

        width = _estimate_fwhm(artifacts.w_axis, peak_profile * scale_applied, center_idx)

        normalized_energy = float(presence_coef / coef_total)
        confidence = _logistic_confidence(normalized_energy, beta=beta, s0=s0)
        if not present:
            confidence = 0.0

        results.append(
            PeakResult(
                name=prior.name,
                present=present,
                center=center_wavenumber if present else 0.0,
                height=peak_value if present else 0.0,
                fwhm=width if present else 0.0,
                confidence=float(np.clip(confidence, 0.0, 1.0)),
            )
        )

    return results

