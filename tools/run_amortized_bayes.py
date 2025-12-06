#!/usr/bin/env python3
import argparse
from pathlib import Path
import os
import numpy as np
import pandas as pd

from src.priors_io import load_priors
from src.amortized_bayes import detect_peaks_mvp
from src.types import PeakResult


def read_spectrum_txt(path: Path):
    arr = np.loadtxt(path, dtype=float)
    return arr[:,0], arr[:,1]


def write_csv_row(out_csv: Path, x: float, y: float, results: list[PeakResult]):
    row = {"x": x, "y": y}
    for r in results:
        tag = r.name
        row[f"{tag}_center"] = r.center
        row[f"{tag}_height"] = r.height
        row[f"{tag}_fwhm"] = r.fwhm
        row[f"{tag}_confidence"] = r.confidence
    header = not out_csv.exists()
    pd.DataFrame([row]).to_csv(out_csv, mode="a", index=False, header=header)


def main():
    ap = argparse.ArgumentParser(description="Amortized Bayesian peak detection")
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--priors-file", required=True, choices=["a1g","carbon"])
    ap.add_argument("--lower-clip", type=float, required=True)
    ap.add_argument("--upper-clip", type=float, required=True)
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--ckpt", default=None, help="Path to amortized.pt (optional)")
    ap.add_argument("--presence-thresh", type=float, default=0.5)
    args = ap.parse_args()

    region = args.priors_file
    priors = load_priors(region)
    out_dir = Path(args.output_dir) / "amortized_bayes" / region
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "counts.csv"

    config = {
        "region": region,
        "ckpt_path": args.ckpt or f"models/amortized_bayes/{region}/amortized.pt",
        "preprocessing": {"lower_clip": args.lower_clip, "upper_clip": args.upper_clip},
        "presence_thresh": args.presence_thresh
    }

    files = sorted([f for f in os.listdir(args.input_dir) if f.endswith(".txt") or f.endswith(".csv")])
    if args.files:
        sel = set(args.files)
        files = [f for f in files if f in sel]

    for fn in files:
        w, y = read_spectrum_txt(Path(args.input_dir)/fn)
        m = (w >= args.lower_clip) & (w <= args.upper_clip)
        w, y = w[m], y[m]
        results = detect_peaks_mvp(w, y, priors, config)
        write_csv_row(out_csv, x=0.0, y=0.0, results=results)


if __name__ == "__main__":
    main()

