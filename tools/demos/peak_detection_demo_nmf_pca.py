from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

from src.preprocessing import preprocess_spectrum
from src.priors_io import load_priors
from src.nmf_pca.detect import (
    _apply_shift_and_scale,
    _load_model_artifacts,
    _project_nmf,
    _project_pca,
    _resample,
    detect_peaks,
)


def _load_w_axis(file_path: Path, override: Path | None) -> np.ndarray:
    if override and override.exists():
        return np.loadtxt(override, dtype=np.float64)

    candidates = [
        file_path.parent / "x-scale.txt",
        file_path.parent / "x_scale.txt",
        Path("data") / "x-scale.txt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return np.loadtxt(candidate, dtype=np.float64)
    raise FileNotFoundError(
        "Could not locate wavenumber axis. Provide --x-axis or ensure x-scale.txt exists."
    )


def _load_single_spectrum(file_path: Path) -> np.ndarray:
    data = np.loadtxt(file_path, dtype=np.float64)
    if data.ndim == 1:
        return data
    if data.shape[1] >= 2:
        return data[:, 1]
    return data[:, 0]


def _prepare_config(
    region: str,
    method: str,
    lower: float,
    upper: float,
    input_len: int,
    model_path: Path | None,
    mapping_path: Path | None,
) -> dict:
    base_model_dir = Path("models") / "nmf_pca" / region / method
    resolved_model = model_path or (base_model_dir / f"{method}_{region}.npz")
    resolved_mapping = mapping_path or (base_model_dir / f"mapping_{method}_{region}.json")
    return {
        "preprocessing": {
            "lower_clip": lower,
            "upper_clip": upper,
            "input_len": input_len,
        },
        "nmf_pca": {
            "method": method,
            "model_path": str(resolved_model),
            "mapping_path": str(resolved_mapping),
            "height_rescale": True,
        },
    }


def _preprocess_for_projection(
    wavenumbers: np.ndarray,
    intensities: np.ndarray,
    preprocessing_cfg: dict,
    target_axis: np.ndarray,
    scaler_percentile: float,
    shift_strategy: str,
    global_shift: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    processed = preprocess_spectrum(wavenumbers, intensities, preprocessing_cfg)
    if isinstance(processed, tuple) and len(processed) == 2:
        clipped_w, processed_y = processed
    else:
        lower = preprocessing_cfg.get("lower_clip")
        upper = preprocessing_cfg.get("upper_clip")
        if lower is None or upper is None:
            raise ValueError("Preprocessing config must include lower_clip and upper_clip.")
        mask = (wavenumbers >= float(lower)) & (wavenumbers <= float(upper))
        clipped_w = wavenumbers[mask]
        processed_y = processed

    clipped_w = np.asarray(clipped_w, dtype=np.float32)
    processed_y = np.asarray(processed_y, dtype=np.float32)
    if processed_y.shape[0] != clipped_w.shape[0]:
        min_len = min(processed_y.shape[0], clipped_w.shape[0])
        clipped_w = clipped_w[:min_len]
        processed_y = processed_y[:min_len]

    resampled = _resample(clipped_w, processed_y, target_axis)
    scaled, shift_applied, scale_applied = _apply_shift_and_scale(
        resampled,
        scaler_percentile=scaler_percentile,
        shift_strategy=shift_strategy,
        global_shift=global_shift,
    )
    return resampled, scaled, shift_applied, scale_applied


def _reconstruct_signal(
    method: str,
    components: np.ndarray,
    coefs: np.ndarray,
    mean_vector: np.ndarray | None,
) -> np.ndarray:
    if method == "nmf":
        return coefs @ components
    if method == "pca":
        if mean_vector is None:
            raise ValueError("PCA reconstruction requires mean_vector.")
        return mean_vector + coefs @ components
    raise ValueError(f"Unknown method '{method}'.")


def _plot_result(
    axis: np.ndarray,
    spectrum: np.ndarray,
    reconstruction: np.ndarray,
    results,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(axis, spectrum, label="Preprocessed Spectrum", color="black", linewidth=1.5)
    ax.plot(axis, reconstruction, label="Reconstruction", color="#d95f02", linewidth=1.5)

    ymax = float(max(np.max(spectrum), np.max(reconstruction), 1.0))
    for res in results:
        if not res.present:
            continue
        ax.axvline(res.center, color="#1b9e77", linestyle="--", linewidth=1.0)
        ax.text(
            res.center,
            ymax * 1.02,
            f"{res.name} ({res.confidence:.2f})",
            rotation=90,
            va="bottom",
            ha="center",
            fontsize=9,
            color="#1b9e77",
        )

    ax.set_xlabel("Wavenumber (cm⁻¹)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_title("NMF/PCA Peak Detection Demo")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Visual demo for NMF/PCA peak detection.")
    parser.add_argument("--region", required=True, choices=["a1g", "carbon"])
    parser.add_argument("--file", required=True, help="Path to spectrum .txt file.")
    parser.add_argument("--x-axis", default=None, help="Optional wavenumber axis file.")
    parser.add_argument("--lower-clip", type=float, required=True)
    parser.add_argument("--upper-clip", type=float, required=True)
    parser.add_argument("--input-len", type=int, required=True)
    parser.add_argument("--method", choices=["nmf", "pca"], default="nmf")
    parser.add_argument("--out", required=True, help="Output figure path.")
    parser.add_argument("--model-path", default=None, help="Override model artifact path.")
    parser.add_argument("--mapping-path", default=None, help="Override mapping path.")

    args = parser.parse_args(argv)

    spectrum_path = Path(args.file)
    x_axis_override = Path(args.x_axis) if args.x_axis else None
    w_axis_full = _load_w_axis(spectrum_path, x_axis_override)
    raw_intensities = _load_single_spectrum(spectrum_path)

    priors = load_priors(args.region)
    config = _prepare_config(
        region=args.region,
        method=args.method,
        lower=args.lower_clip,
        upper=args.upper_clip,
        input_len=args.input_len,
        model_path=Path(args.model_path) if args.model_path else None,
        mapping_path=Path(args.mapping_path) if args.mapping_path else None,
    )

    artifacts = _load_model_artifacts(Path(config["nmf_pca"]["model_path"]))
    if artifacts.w_axis.shape[0] != args.input_len:
        raise ValueError(
            f"input_len={args.input_len} does not match model axis length {artifacts.w_axis.shape[0]}"
        )

    resampled, scaled, shift_applied, scale_applied = _preprocess_for_projection(
        wavenumbers=w_axis_full,
        intensities=raw_intensities,
        preprocessing_cfg=config["preprocessing"],
        target_axis=artifacts.w_axis,
        scaler_percentile=artifacts.scaler_percentile,
        shift_strategy=artifacts.shift_strategy,
        global_shift=artifacts.global_shift,
    )

    if artifacts.method == "nmf":
        coefs = _project_nmf(artifacts.components, scaled)
    else:
        coefs = _project_pca(artifacts.components, scaled, artifacts.mean_vector)

    reconstruction_scaled = _reconstruct_signal(
        artifacts.method, artifacts.components, coefs, artifacts.mean_vector
    )
    reconstruction = reconstruction_scaled * scale_applied - shift_applied

    results = detect_peaks(w_axis_full, raw_intensities, priors, config)

    _plot_result(
        artifacts.w_axis,
        resampled,
        reconstruction,
        results,
        Path(args.out),
    )


if __name__ == "__main__":
    main()

