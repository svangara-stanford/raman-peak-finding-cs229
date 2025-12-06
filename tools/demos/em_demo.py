#!/usr/bin/env python3
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


from src.priors_io import load_priors
from src.em_mixture_model import detect_peaks


def read_spectrum_txt(path: Path):
    arr = np.loadtxt(path, dtype=float)
    return arr[:,0], arr[:,1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--priors-file", required=True, choices=["a1g","carbon"])
    ap.add_argument("--lower-clip", type=float, required=True)
    ap.add_argument("--upper-clip", type=float, required=True)
    ap.add_argument("--shape", default="lorentzian", choices=["lorentzian","gaussian"])
    ap.add_argument("--out", default="em_demo.png")
    args = ap.parse_args()

    w, y = read_spectrum_txt(Path(args.file))
    m = (w >= args.lower_clip) & (w <= args.upper_clip)
    w, y = w[m], y[m]

    priors = load_priors(args.priors_file)
    config = {
        "preprocessing": {"lower_clip": args.lower_clip, "upper_clip": args.upper_clip},
        "em": {"shape": args.shape, "max_iter": 50, "tol": 1e-4, "background": 0.0, "refine_seeds": True}
    }

    results = detect_peaks(w, y, priors, config)

    # Plot
    fig = plt.figure(figsize=(8,4.5))
    ax = fig.add_subplot(111)
    ax.plot(w, y, label="spectrum")
    # reconstruct quickly from results
    import numpy as np
    from src.em_mixture_model.model import forward_sum, component
    params = []
    for r in results:
        if r.present:
            params.append([r.center, r.fwhm, r.height])
    if params:
        params = np.array(params, dtype=float)
        yhat = forward_sum(w, params, args.shape, background=0.0)
        ax.plot(w, yhat, linestyle="--", label="EM fit")

        for r in results:
            if r.present:
                ax.axvline(r.center, alpha=0.4)
                ax.text(r.center, max(y)*0.9, f"{r.name}\n{r.confidence:.2f}", rotation=90, va="top", ha="center", fontsize=8)

    ax.set_xlabel("Wavenumber (cm$^{-1}$)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

