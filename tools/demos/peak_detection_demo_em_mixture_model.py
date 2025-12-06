"""
Demo visualization for the EM mixture model detector.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataclasses import dataclass
from typing import List

from src.bayes_peak.priors import PeakWindow
from src.em_mixture_model import detect_peaks as em_detect
from src.peak_detection.results import DetectedPeak, DetectionResult
from src.types import PeakPrior
from tools.demos.common import DEFAULT_SELECTION_PATH, DemoDetector, run_demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EM mixture model peak detection demo.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing raw spectra.")
    parser.add_argument(
        "--priors-path",
        type=Path,
        default=Path("data/end_members_a1g.csv"),
        help="CSV file defining prior windows.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/demos/em_mixture_model"),
        help="Directory to store generated figures.",
    )
    parser.add_argument(
        "--selection-path",
        type=Path,
        default=DEFAULT_SELECTION_PATH,
        help="Path to JSON file storing the shared demo spectrum selection.",
    )
    parser.add_argument("--num-spectra", type=int, default=10, help="Number of spectra to visualize.")
    parser.add_argument("--seed", type=int, default=2025, help="Seed used for random spectrum selection.")
    parser.add_argument("--clip-lower", type=float, default=200.0, help="Lower wavenumber bound.")
    parser.add_argument("--clip-upper", type=float, default=800.0, help="Upper wavenumber bound.")
    parser.add_argument("--max-iter", type=int, default=50, help="Maximum EM iterations.")
    parser.add_argument("--tol", type=float, default=1e-4, help="Relative improvement tolerance.")
    parser.add_argument(
        "--shape",
        type=str,
        default="lorentzian",
        choices=["lorentzian", "gaussian"],
        help="Peak shape for mixture components.",
    )
    return parser.parse_args()


@dataclass
class DemoEMConfig:
    clip_lower: float
    clip_upper: float
    max_iter: int
    tol: float
    shape: str = "lorentzian"
    background: float = 0.0
    refine_seeds: bool = True
    present_alpha: float = 3.0
    conf_beta: float = 1.5
    conf_s0: float = 3.0
    snr_window_cm1: float = 15.0


def _windows_to_priors(
    windows: Mapping[str, PeakWindow],
    expected_ids: Sequence[str],
) -> List[PeakPrior]:
    priors: List[PeakPrior] = []
    for peak_id in expected_ids:
        window = windows.get(peak_id)
        if window is None:
            continue
        priors.append(
            PeakPrior(
                name=peak_id,
                center_min=float(window.mu_min),
                center_max=float(window.mu_max),
                fwhm_min=float(window.fwhm_min),
                fwhm_max=float(window.fwhm_max),
            )
        )
    return priors


def detector_factory(config: DemoEMConfig) -> DemoDetector:
    def _detect(
        wavenumbers: np.ndarray,
        intensities: np.ndarray,
        windows: Mapping[str, PeakWindow],
        expected_ids: Sequence[str],
    ):
        priors = _windows_to_priors(windows, expected_ids)
        if not priors:
            return DetectionResult(peaks=[])

        # Note: preprocessing is already done by common.py's preprocess_and_clip,
        # so we pass an empty preprocessing config to avoid double preprocessing
        em_config = {
            "preprocessing": {},  # Empty - data already preprocessed by common.py
            "em": {
                "shape": config.shape,
                "max_iter": config.max_iter,
                "tol": config.tol,
                "background": config.background,
                "refine_seeds": config.refine_seeds,
            },
            "present_alpha": config.present_alpha,
            "conf_beta": config.conf_beta,
            "conf_s0": config.conf_s0,
            "snr_window_cm1": config.snr_window_cm1,
        }

        results = em_detect(wavenumbers, intensities, priors, em_config)
        peaks = [
            DetectedPeak(
                identifier=r.name,
                center=float(r.center),
                height=float(r.height),
                width=float(r.fwhm),
                confidence=float(r.confidence),
                metadata={"present": bool(r.present)},
            )
            for r in results
        ]

        return DetectionResult(
            peaks=peaks,
            model_fit=None,
            diagnostics={"em_shape": config.shape, "em_max_iter": config.max_iter},
        )

    return _detect


def main():
    args = parse_args()
    config = DemoEMConfig(
        clip_lower=args.clip_lower,
        clip_upper=args.clip_upper,
        max_iter=args.max_iter,
        tol=args.tol,
        shape=args.shape,
    )
    detector = detector_factory(config)

    saved_paths = run_demo(
        method_name="EM Mixture Model",
        detect_callable=detector,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        priors_path=args.priors_path,
        selection_path=args.selection_path,
        seed=args.seed,
        num_spectra=args.num_spectra,
        clip_lower=args.clip_lower,
        clip_upper=args.clip_upper,
    )

    print(f"Generated {len(saved_paths)} EM mixture model demo plots:")
    for path in saved_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()

