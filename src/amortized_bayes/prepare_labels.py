#!/usr/bin/env python3
"""
Harvest Bayesian CSV outputs into a single training table per region.

Input layout (flexible):
  counts/bayesian/<region>/**/*.csv   # one CSV per spectrum / timestep
Schema assumption for every CSV:
  x, y, and for each peak name: <name>_{center,height,fwhm,confidence}

Output:
  training/amortized_bayes/<region>/labels.parquet

The script concatenates every CSV found under counts/bayesian/<region>, adds a
'source_file' column (relative path), and preserves all original columns.
"""
from pathlib import Path
import argparse
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts-root", default="counts/bayesian", help="Root of Bayesian counts")
    ap.add_argument("--region", required=True, choices=["a1g","carbon"])
    ap.add_argument("--out-root", default="training/amortized_bayes")
    ap.add_argument("--glob", default="*.csv", help="Glob to match CSV files under the region directory")
    args = ap.parse_args()

    region_dir = Path(args.counts_root) / args.region
    if not region_dir.exists():
        raise FileNotFoundError(f"Missing {region_dir}")

    csv_paths = sorted(region_dir.rglob(args.glob))
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found under {region_dir} matching pattern '{args.glob}'")

    frames = []
    for path in csv_paths:
        df = pd.read_csv(path)
        df.insert(0, "source_file", str(path.relative_to(region_dir)))
        frames.append(df)

    df_all = pd.concat(frames, ignore_index=True, sort=True)

    out_dir = Path(args.out_root) / args.region
    out_dir.mkdir(parents=True, exist_ok=True)
    outp = out_dir / "labels.parquet"
    df_all.to_parquet(outp, index=False)
    print(f"Wrote {outp} with shape {df_all.shape} from {len(csv_paths)} CSV files")


if __name__ == "__main__":
    main()

