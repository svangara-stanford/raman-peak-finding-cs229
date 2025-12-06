"""
Demo visualization for the amortized Bayesian detector.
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

from src.amortized_bayes import AmortizedBayesConfig, detect_peaks as amortized_detect
from src.bayes_peak.priors import PeakWindow
from tools.demos.common import DEFAULT_SELECTION_PATH, DemoDetector, run_demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Amortized Bayesian peak detection demo.")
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
        default=Path("output/demos/amortized_bayes"),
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
    parser.add_argument(
        "--confidence-calibration",
        type=str,
        choices=["none", "temperature", "isotonic"],
        default="none",
        help="Confidence calibration strategy (placeholder until implementation).",
    )
    return parser.parse_args()


def detector_factory(config: AmortizedBayesConfig) -> DemoDetector:
    def _detect(
        wavenumbers: np.ndarray,
        intensities: np.ndarray,
        windows: Mapping[str, PeakWindow],
        expected_ids: Sequence[str],
    ):
        return amortized_detect(
            wavenumbers,
            intensities,
            prior_windows=windows,
            expected_peak_ids=expected_ids,
            config=config,
        )

    return _detect


def main():
    args = parse_args()
    config = AmortizedBayesConfig(confidence_calibration=args.confidence_calibration)
    detector = detector_factory(config)

    saved_paths = run_demo(
        method_name="Amortized Bayesian",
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

    print(f"Generated {len(saved_paths)} amortized Bayesian demo plots:")
    for path in saved_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()

