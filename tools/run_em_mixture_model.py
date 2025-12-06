#!/usr/bin/env python3
import argparse
import os
import json
import numpy as np
import pandas as pd
from pathlib import Path


from src.priors_io import load_priors  # must return List[PeakPrior]
from src.em_mixture_model import detect_peaks
from src.types import PeakResult


# Reuse your existing dataset iteration utilities if present; otherwise provide a minimal loader.
def read_spectrum_txt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    # expected 2-col txt: wavenumber, intensity
    arr = np.loadtxt(path, dtype=float)
    return arr[:,0], arr[:,1]


def write_csv_row(out_csv: Path, x: float, y: float, results: list[PeakResult]):
    # Standardized schema: x, y, per-peak center/height/FWHM/confidence
    row = {"x": x, "y": y}
    for r in results:
        # sanitize names for columns
        tag = r.name
        row[f"{tag}_center"] = r.center
        row[f"{tag}_height"] = r.height
        row[f"{tag}_fwhm"] = r.fwhm
        row[f"{tag}_confidence"] = r.confidence
    df = pd.DataFrame([row])
    header = not out_csv.exists()
    df.to_csv(out_csv, mode="a", index=False, header=header)


def main():
    ap = argparse.ArgumentParser(description="EM mixture model peak detection")
    ap.add_argument("--input-dir", required=True, help="Directory of spectra files")
    ap.add_argument("--output-dir", required=True, help="Root counts directory")
    ap.add_argument("--priors-file", required=True, choices=["a1g", "carbon"])
    ap.add_argument("--lower-clip", type=float, required=True)
    ap.add_argument("--upper-clip", type=float, required=True)
    ap.add_argument("--files", nargs="*", default=None, help="Optional subset of files")
    ap.add_argument("--shape", default="lorentzian", choices=["lorentzian","gaussian"])
    args = ap.parse_args()

    region = "a1g" if args.priors_file == "a1g" else "carbon"
    priors = load_priors(region)
    out_dir = Path(args.output_dir) / "em_mixture_model" / region
    out_dir.mkdir(parents=True, exist_ok=True)

    # unify config layout
    config = {
        "preprocessing": {
            "lower_clip": args.lower_clip,
            "upper_clip": args.upper_clip
        },
        "em": {
            "shape": args.shape,
            "max_iter": 50,
            "tol": 1e-4,
            "background": 0.0,   # set None to re-estimate
            "refine_seeds": True
        },
        "present_alpha": 3.0,
        "conf_beta": 1.5,
        "conf_s0": 3.0,
        "snr_window_cm1": 15.0
    }

    all_files = sorted([Path(args.input_dir)/f for f in os.listdir(args.input_dir)
                        if f.endswith(".txt") or f.endswith(".csv")])
    if args.files:
        sel = set(args.files)
        all_files = [p for p in all_files if p.name in sel]

    # Simple: treat each file as a single spectrum without (x,y) spatial coords
    out_csv = out_dir / "counts.csv"
    for fp in all_files:
        w, y = read_spectrum_txt(fp)
        # clip region (preprocess_spectrum can also do this; we double-guard)
        m = (w >= args.lower_clip) & (w <= args.upper_clip)
        w, y = w[m], y[m]
        results = detect_peaks(w, y, priors, config)
        write_csv_row(out_csv, x=0.0, y=0.0, results=results)


if __name__ == "__main__":
    main()

