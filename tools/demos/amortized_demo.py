#!/usr/bin/env python3
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.priors_io import load_priors
from src.amortized_bayes import detect_peaks_mvp


def read_spectrum_txt(path: Path):
    arr = np.loadtxt(path, dtype=float)
    return arr[:,0], arr[:,1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--priors-file", required=True, choices=["a1g","carbon"])
    ap.add_argument("--lower-clip", type=float, required=True)
    ap.add_argument("--upper-clip", type=float, required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default="amortized_demo.png")
    args = ap.parse_args()

    priors = load_priors(args.priors_file)
    w, y = read_spectrum_txt(Path(args.file))
    m = (w >= args.lower_clip) & (w <= args.upper_clip)
    w, y = w[m], y[m]

    config = {
        "region": args.priors_file,
        "ckpt_path": args.ckpt or f"models/amortized_bayes/{args.priors_file}/amortized.pt",
        "preprocessing": {"lower_clip": args.lower_clip, "upper_clip": args.upper_clip},
    }
    results = detect_peaks_mvp(w, y, priors, config)

    plt.figure(figsize=(8,4.5))
    plt.plot(w, y, label="spectrum")
    ymax = y.max() if len(y) else 1.0
    for r in results:
        if r.present:
            plt.axvline(r.center, alpha=0.4)
            plt.text(r.center, ymax*0.9, f"{r.name}\n{r.confidence:.2f}", rotation=90, va="top", ha="center", fontsize=8)
    plt.xlabel("Wavenumber (cm$^{-1}$)")
    plt.ylabel("Intensity (a.u.)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

