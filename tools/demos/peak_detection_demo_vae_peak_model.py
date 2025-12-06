"""
Visual demo for the VAE peak model on a single Raman spectrum.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.priors_io import load_priors
from src.vae_peak_model.detect import detect_peaks_with_details


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot VAE peak detections on a single spectrum.")
    parser.add_argument("--region", choices=["a1g", "carbon"], required=True, help="Spectral region to analyse.")
    parser.add_argument("--file", type=Path, required=True, help="Path to the spectrum .txt file.")
    parser.add_argument("--lower-clip", type=float, required=True, help="Lower wavenumber bound (cm^-1).")
    parser.add_argument("--upper-clip", type=float, required=True, help="Upper wavenumber bound (cm^-1).")
    parser.add_argument("--input-len", type=int, required=True, help="Input length used during training.")
    parser.add_argument("--out", type=Path, required=True, help="Destination path for the output figure.")
    parser.add_argument("--model-path", type=Path, default=None, help="Path to trained VAE checkpoint.")
    parser.add_argument("--latent-map", type=Path, default=None, help="Latent-to-peak JSON mapping.")
    parser.add_argument("--tau", type=float, default=None, help="Override latent presence threshold.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Device for running the VAE.")
    parser.add_argument(
        "--x-axis",
        type=Path,
        default=Path("data/x-scale.txt"),
        help="Wavenumber axis file (defaults to data/x-scale.txt).",
    )
    parser.add_argument(
        "--spectrum-index",
        type=int,
        default=0,
        help="Line index within the txt file (0-based). Useful when the file contains multiple spectra.",
    )
    return parser.parse_args()


def _load_wavenumbers(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Wavenumber axis not found at {path}")
    values = np.loadtxt(path, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError(f"Wavenumber axis must be 1-D; got shape {values.shape}")
    return values


def _load_spectrum(path: Path, index: int) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Spectrum file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        lines = [line.strip() for line in handle if line.strip()]
    if not lines:
        raise ValueError(f"No spectra found in {path}")
    if index < 0 or index >= len(lines):
        raise IndexError(f"spectrum-index {index} out of range (0-{len(lines) - 1}) for {path}")
    tokens = lines[index].replace(",", " ").split()
    if not tokens:
        raise ValueError(f"Unable to parse spectrum at line {index} in {path}")
    return np.asarray([float(tok) for tok in tokens], dtype=np.float32)


def _align_length(values: np.ndarray, target_len: int) -> np.ndarray:
    if values.size == target_len:
        return values
    if values.size > target_len:
        return values[:target_len]
    if values.size == 0:
        return np.zeros(target_len, dtype=np.float32)
    pad_width = target_len - values.size
    return np.pad(values, (0, pad_width), mode="edge")


def _plot_results(
    target_axis: np.ndarray,
    raw: np.ndarray,
    reconstruction: np.ndarray,
    results,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(target_axis, raw, color="#1f77b4", linewidth=1.8, label="Raw Spectrum")
    ax.plot(target_axis, reconstruction, color="#d62728", linewidth=1.8, linestyle="--", label="VAE Reconstruction")

    ymax = max(float(np.max(raw)), float(np.max(reconstruction)))
    y_text = ymax * 1.02 if ymax > 0 else 1.0

    for res in results:
        if not res.present:
            continue
        ax.axvline(res.center, color="#2ca02c", linestyle=":", linewidth=1.4)
        ax.text(
            res.center,
            y_text,
            f"{res.name}\n{res.confidence:.2f}",
            color="#2ca02c",
            rotation=90,
            va="bottom",
            ha="center",
            fontsize=9,
        )

    ax.set_xlabel("Wavenumber (cm$^{-1}$)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_title("VAE Peak Model Detection")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    region = args.region.lower()

    wavenumbers = _load_wavenumbers(args.x_axis)
    raw_spectrum = _load_spectrum(args.file, args.spectrum_index)
    raw_spectrum = _align_length(raw_spectrum, wavenumbers.size)

    preprocess_config = {
        "lower_clip": args.lower_clip,
        "upper_clip": args.upper_clip,
    }

    priors = load_priors(region)

    model_path = args.model_path or Path("models") / "vae_peak_model" / region / f"vae_{region}.pt"
    latent_map = args.latent_map or model_path.parent / "latent_to_peak.json"
    vae_cfg = {
        "model_path": str(model_path),
        "latent_map": str(latent_map),
        "device": args.device,
        "input_len": args.input_len,
    }
    if args.tau is not None:
        vae_cfg["tau"] = args.tau

    results, details = detect_peaks_with_details(
        wavenumbers=wavenumbers.astype(np.float32),
        intensities=raw_spectrum.astype(np.float32),
        priors=priors,
        config={
            "preprocessing": preprocess_config,
            "vae": vae_cfg,
        },
    )

    target_axis = np.asarray(details["target_axis"], dtype=np.float32)
    reconstruction = np.asarray(details["reconstruction"], dtype=np.float32)
    mask = (wavenumbers >= args.lower_clip) & (wavenumbers <= args.upper_clip)
    clipped_axis = wavenumbers[mask]
    clipped_intensity = raw_spectrum[mask]
    if clipped_axis.size < 2:
        raw_resampled = np.full_like(target_axis, fill_value=clipped_intensity.mean() if clipped_intensity.size else 0.0)
    else:
        raw_resampled = np.interp(target_axis, clipped_axis, clipped_intensity).astype(np.float32)

    _plot_results(
        target_axis=target_axis,
        raw=raw_resampled,
        reconstruction=reconstruction,
        results=results,
        output_path=args.out,
    )

    print(f"Saved VAE demo plot to {args.out}")
    for res in results:
        status = "present" if res.present else "absent"
        print(f"- {res.name}: {status}, conf={res.confidence:.2f}, center={res.center:.2f}")


if __name__ == "__main__":
    main()

