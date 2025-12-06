from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from sklearn.decomposition import NMF, PCA

from src.preprocessing import preprocess_spectrum
from src.priors_io import load_priors
from src.types import PeakPrior

from .mapping import map_components_to_peaks


DEFAULT_CACHE_ROOT = Path("parsed_data") / "nmf_cache"
DEFAULT_MODEL_ROOT = Path("models") / "nmf_pca"
BACKGROUND_LABEL = "__background__"
SCALER_PERCENTILE = 95.0


@dataclass
class ProcessedSpectrum:
    values: np.ndarray
    shift: float
    scale: float


def _load_wavenumber_axis(data_dir: Path) -> np.ndarray:
    candidates = [
        data_dir / "x-scale.txt",
        data_dir / "x_scale.txt",
        data_dir / "wavenumbers.txt",
    ]
    for candidate in candidates:
        if candidate.exists():
            axis = np.loadtxt(candidate, dtype=np.float64)
            if axis.ndim != 1:
                raise ValueError(f"Wavenumber axis in {candidate} must be 1-D.")
            return axis
    raise FileNotFoundError(
        f"Could not find wavenumber axis in {data_dir}. "
        "Expected one of x-scale.txt, x_scale.txt, wavenumbers.txt."
    )


def _iter_raw_spectra(path: Path) -> Iterable[np.ndarray]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            numeric = stripped.replace(",", " ")
            values = np.fromstring(numeric, sep=" ")
            if values.size == 0:
                continue
            yield values


def _preprocess_and_resample(
    raw: np.ndarray,
    w_axis: np.ndarray,
    preprocess_cfg: Dict[str, float],
    target_axis: np.ndarray,
) -> ProcessedSpectrum:
    result = preprocess_spectrum(w_axis, raw, preprocess_cfg)
    if isinstance(result, tuple) and len(result) == 2:
        clipped_w, processed = result
    else:
        mask = (w_axis >= preprocess_cfg["lower_clip"]) & (w_axis <= preprocess_cfg["upper_clip"])
        clipped_w = w_axis[mask]
        processed = np.asarray(result, dtype=np.float32)

    processed = np.asarray(processed, dtype=np.float64)
    clipped_w = np.asarray(clipped_w, dtype=np.float64)

    if processed.shape[0] != clipped_w.shape[0]:
        min_len = min(processed.shape[0], clipped_w.shape[0])
        processed = processed[:min_len]
        clipped_w = clipped_w[:min_len]

    resampled = np.interp(target_axis, clipped_w, processed).astype(np.float64)
    resampled = np.nan_to_num(resampled, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    min_val = float(np.min(resampled))
    shift = -min_val if min_val < 0.0 else 0.0
    if shift != 0.0:
        resampled = resampled + shift

    scale = float(np.percentile(resampled, SCALER_PERCENTILE))
    if not np.isfinite(scale) or scale <= 0.0:
        scale = float(np.max(resampled))
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0

    rescaled = resampled / scale
    rescaled = np.clip(rescaled, a_min=0.0, a_max=None)

    return ProcessedSpectrum(
        values=rescaled.astype(np.float32),
        shift=float(shift),
        scale=float(scale),
    )


def _collect_spectra(
    data_dir: Path,
    preprocess_cfg: Dict[str, float],
    input_len: int,
    cache_dir: Path | None,
    batch_limit: int | None,
) -> Tuple[np.ndarray, np.ndarray, List[float], List[float]]:
    lower = preprocess_cfg["lower_clip"]
    upper = preprocess_cfg["upper_clip"]

    cache_key = f"spectra_{int(lower)}_{int(upper)}_{input_len}.npz"
    cache_path = cache_dir / cache_key if cache_dir else None

    if cache_path and cache_path.exists():
        cached = np.load(cache_path)
        spectra = cached["spectra"]
        shifts = cached["shifts"].tolist()
        scales = cached["scales"].tolist()
        target_axis = cached["target_axis"]
        if spectra.shape[1] != input_len:
            raise ValueError(
                f"Cached spectra length {spectra.shape[1]} does not match requested input_len {input_len}."
            )
        if len(shifts) != spectra.shape[0] or len(scales) != spectra.shape[0]:
            raise ValueError("Cached metadata length mismatch.")
        if batch_limit is not None and spectra.shape[0] > batch_limit:
            spectra = spectra[:batch_limit]
            shifts = shifts[:batch_limit]
            scales = scales[:batch_limit]
        return spectra, target_axis, shifts, scales

    w_axis = _load_wavenumber_axis(data_dir)
    target_axis = np.linspace(lower, upper, input_len, dtype=np.float64)

    spectra: List[np.ndarray] = []
    shifts: List[float] = []
    scales: List[float] = []

    txt_files = sorted(p for p in data_dir.glob("*.txt") if "x-scale" not in p.name.lower())
    for txt_path in txt_files:
        for raw in _iter_raw_spectra(txt_path):
            spectrum = _preprocess_and_resample(raw, w_axis, preprocess_cfg, target_axis)
            spectra.append(spectrum.values)
            shifts.append(spectrum.shift)
            scales.append(spectrum.scale)
            if batch_limit is not None and len(spectra) >= batch_limit:
                break
        if batch_limit is not None and len(spectra) >= batch_limit:
            break

    if not spectra:
        raise ValueError(f"No spectra found in {data_dir} for region window {lower}-{upper}.")

    stacked = np.stack(spectra, axis=0)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            spectra=stacked.astype(np.float32),
            shifts=np.asarray(shifts, dtype=np.float32),
            scales=np.asarray(scales, dtype=np.float32),
            target_axis=target_axis.astype(np.float32),
        )

    return stacked.astype(np.float32), target_axis.astype(np.float32), shifts, scales


def _compute_coef_stats(matrix: np.ndarray, use_abs: bool) -> np.ndarray:
    scores = np.abs(matrix) if use_abs else matrix
    percentiles = np.percentile(scores, [20.0, 50.0, 80.0], axis=0)
    return percentiles.T.astype(np.float32)


def _compute_peak_centers(
    mapping: Dict[int, str],
    components: np.ndarray,
    target_axis: np.ndarray,
    priors: Sequence[PeakPrior],
) -> Dict[str, float]:
    centers: Dict[str, float] = {}
    priors_by_name = {p.name: p for p in priors}

    for comp_idx, peak_name in mapping.items():
        if peak_name == BACKGROUND_LABEL:
            continue
        basis = components[comp_idx]
        prior = priors_by_name.get(peak_name)
        if prior is not None:
            mask = (target_axis >= prior.center_min) & (target_axis <= prior.center_max)
        else:
            mask = np.ones_like(target_axis, dtype=bool)
        if not np.any(mask):
            mask = np.ones_like(target_axis, dtype=bool)
        masked_axis = target_axis[mask]
        masked_basis = basis[mask]
        if masked_basis.size == 0:
            idx = int(np.argmax(basis))
            centers[str(comp_idx)] = float(target_axis[idx])
            continue
        idx = int(np.argmax(masked_basis))
        centers[str(comp_idx)] = float(masked_axis[idx])
    return centers


def _fit_nmf(
    X: np.ndarray,
    n_components: int,
    max_iter: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    nmf = NMF(
        n_components=n_components,
        init="nndsvda",
        solver="cd",
        max_iter=max_iter,
        random_state=0,
    )
    W = nmf.fit_transform(X)
    components = nmf.components_.astype(np.float32)
    recon = W @ components
    mse = float(np.mean((X - recon) ** 2))
    diagnostics = {
        "reconstruction_mse": mse,
        "n_iter": int(getattr(nmf, "n_iter_", max_iter)),
        "reconstruction_err": float(getattr(nmf, "reconstruction_err_", float("nan"))),
    }
    return components, W, diagnostics


def _fit_pca(
    X: np.ndarray,
    n_components: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float], np.ndarray]:
    pca = PCA(n_components=n_components, svd_solver="auto", random_state=0)
    Z = pca.fit_transform(X)
    components = pca.components_.astype(np.float32)
    diagnostics = {
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "singular_values": pca.singular_values_.tolist(),
    }
    return components, Z, diagnostics, pca.mean_.astype(np.float32)


def _save_artifacts(
    *,
    components: np.ndarray,
    target_axis: np.ndarray,
    method: str,
    region: str,
    lower_clip: float,
    upper_clip: float,
    input_len: int,
    shift_strategy: str,
    scaler_percentile: float,
    global_shift: float,
    scale_stats: Dict[str, float],
    coef_percentiles: np.ndarray,
    diagnostics: Dict[str, float],
    outdir: Path,
    mapping: Dict[int, str],
    peak_centers: Dict[str, float],
    n_samples: int,
    mean_vector: np.ndarray | None = None,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    model_path = outdir / f"{method}_{region}.npz"
    mapping_path = outdir / f"mapping_{method}_{region}.json"
    diagnostics_path = outdir / f"diagnostics_{method}_{region}.json"

    save_kwargs = {
        "components": components.astype(np.float32),
        "w_axis": target_axis.astype(np.float32),
        "method": np.array([method]),
        "region": np.array([region]),
        "lower_clip": np.array([lower_clip], dtype=np.float32),
        "upper_clip": np.array([upper_clip], dtype=np.float32),
        "input_len": np.array([input_len], dtype=np.int32),
        "shift_strategy": np.array([shift_strategy]),
        "scaler_percentile": np.array([scaler_percentile], dtype=np.float32),
        "global_shift": np.array([global_shift], dtype=np.float32),
        "scale_median": np.array([scale_stats["median"]], dtype=np.float32),
        "scale_mean": np.array([scale_stats["mean"]], dtype=np.float32),
        "scale_min": np.array([scale_stats["min"]], dtype=np.float32),
        "scale_max": np.array([scale_stats["max"]], dtype=np.float32),
        "coef_percentiles": coef_percentiles.astype(np.float32),
    }
    if mean_vector is not None:
        save_kwargs["mean_vector"] = mean_vector.astype(np.float32)

    np.savez_compressed(model_path, **save_kwargs)

    mapping_payload = {
        "component_to_peak": {str(k): v for k, v in mapping.items()},
        "peak_centers": peak_centers,
        "region": region,
        "method": method,
        "lower_clip": lower_clip,
        "upper_clip": upper_clip,
        "input_len": input_len,
        "scaler_percentile": scaler_percentile,
        "shift_strategy": shift_strategy,
    }
    with mapping_path.open("w", encoding="utf-8") as fh:
        json.dump(mapping_payload, fh, indent=2)

    diagnostics_payload = {
        "method": method,
        "region": region,
        "n_components": components.shape[0],
        "input_len": input_len,
        "n_samples": int(n_samples),
        "diagnostics": diagnostics,
        "scale_stats": scale_stats,
        "global_shift": global_shift,
    }
    with diagnostics_path.open("w", encoding="utf-8") as fh:
        json.dump(diagnostics_payload, fh, indent=2)


def _ensure_one_background(mapping: Dict[int, str], n_components: int) -> Dict[int, str]:
    background_assigned = sum(1 for name in mapping.values() if name == BACKGROUND_LABEL)
    if background_assigned == 1:
        return mapping
    # Assign background to any unassigned or extra component
    if background_assigned == 0:
        unused = [idx for idx in range(n_components) if idx not in mapping]
        if not unused:
            unused = list(range(n_components))
        mapping[unused[0]] = BACKGROUND_LABEL
    elif background_assigned > 1:
        # Keep the first background assignment and relabel the rest as unassigned
        seen = False
        for idx, name in list(mapping.items()):
            if name == BACKGROUND_LABEL:
                if not seen:
                    seen = True
                else:
                    del mapping[idx]
    return mapping


def _run_fit(args: argparse.Namespace) -> None:
    region = args.region.lower()
    method = args.method.lower()
    lower_clip = float(args.lower_clip)
    upper_clip = float(args.upper_clip)
    input_len = int(args.input_len)
    max_iter = int(args.max_iter)
    batch_limit = int(args.batch_limit) if args.batch_limit is not None else None

    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else DEFAULT_CACHE_ROOT / region
    outdir = Path(args.outdir) if args.outdir else DEFAULT_MODEL_ROOT / region / method

    priors = load_priors(region)
    default_components = len(priors) + 1
    n_components = int(args.n_components) if args.n_components else default_components
    if n_components < len(priors):
        raise ValueError(
            f"n_components ({n_components}) must be at least number of priors ({len(priors)})."
        )

    preprocess_cfg = {
        "lower_clip": lower_clip,
        "upper_clip": upper_clip,
    }

    cache_dir.mkdir(parents=True, exist_ok=True)

    X, target_axis, shifts, scales = _collect_spectra(
        data_dir=data_dir,
        preprocess_cfg=preprocess_cfg,
        input_len=input_len,
        cache_dir=cache_dir,
        batch_limit=batch_limit,
    )

    if X.shape[0] < n_components:
        raise ValueError(
            f"Not enough spectra ({X.shape[0]}) to fit {n_components} components. "
            "Consider lowering n_components or providing more data."
        )

    if method == "nmf":
        components, weights, diagnostics = _fit_nmf(X, n_components, max_iter)
        coef_stats = _compute_coef_stats(weights, use_abs=False)
        mean_vector = None
    elif method == "pca":
        components, scores, diagnostics, mean_vector = _fit_pca(X, n_components)
        coef_stats = _compute_coef_stats(scores, use_abs=True)
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'nmf' or 'pca'.")

    mapping = map_components_to_peaks(components, target_axis, priors)
    mapping = _ensure_one_background(mapping, components.shape[0])
    peak_centers = _compute_peak_centers(mapping, components, target_axis, priors)

    scale_stats = {
        "median": float(np.median(scales)),
        "mean": float(np.mean(scales)),
        "min": float(np.min(scales)),
        "max": float(np.max(scales)),
    }
    global_shift = float(max(shifts)) if shifts else 0.0

    _save_artifacts(
        components=components,
        target_axis=target_axis,
        method=method,
        region=region,
        lower_clip=lower_clip,
        upper_clip=upper_clip,
        input_len=input_len,
        shift_strategy="per_spectrum_min",
        scaler_percentile=SCALER_PERCENTILE,
        global_shift=global_shift,
        scale_stats=scale_stats,
        coef_percentiles=coef_stats,
        diagnostics=diagnostics,
        outdir=outdir,
        mapping=mapping,
        peak_centers=peak_centers,
        n_samples=X.shape[0],
        mean_vector=mean_vector,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit NMF/PCA components for Raman peak detection by region."
    )
    parser.add_argument(
        "--region",
        required=True,
        choices=["a1g", "carbon"],
        help="Spectral region to fit.",
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        help="Directory containing spectra and x-scale.txt.",
    )
    parser.add_argument(
        "--lower-clip",
        type=float,
        required=True,
        help="Lower wavenumber bound for preprocessing.",
    )
    parser.add_argument(
        "--upper-clip",
        type=float,
        required=True,
        help="Upper wavenumber bound for preprocessing.",
    )
    parser.add_argument(
        "--input-len",
        type=int,
        required=True,
        help="Resampled spectrum length per region.",
    )
    parser.add_argument(
        "--method",
        default="nmf",
        choices=["nmf", "pca"],
        help="Decomposition method to fit.",
    )
    parser.add_argument(
        "--n-components",
        type=int,
        default=None,
        help="Number of components to fit (default K+1, K = number of priors).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=400,
        help="Maximum iterations for NMF (ignored for PCA).",
    )
    parser.add_argument(
        "--batch-limit",
        type=int,
        default=None,
        help="Optional cap on spectra used for fitting.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Cache directory for processed spectra (default parsed_data/nmf_cache/<region>).",
    )
    parser.add_argument(
        "--outdir",
        default=None,
        help="Output directory for fitted artifacts (default models/nmf_pca/<region>/<method>).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _run_fit(args)


if __name__ == "__main__":
    main()

