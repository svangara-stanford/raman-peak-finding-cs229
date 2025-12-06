#!/usr/bin/env python3
"""
Train the amortized detector on real spectra using Bayesian outputs as pseudo-labels.
Assumptions:
 - You have a spectrum loader elsewhere that yields (w, y).
 - Here we use a minimal CSV-driven loader that expects per-spectrum files under data/<region>/.
 - Labels come from training/amortized_bayes/<region>/labels.parquet (prepared by prepare_labels.py).
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from src.amortized_bayes.model import AmortizedPeakNet


# ---- Minimal dataset ----
class SpectraWithLabels(Dataset):
    def __init__(self, region: str, labels_path: Path, spectra_dir: Path, lower_clip: float, upper_clip: float):
        self.region = region
        self.labels = pd.read_parquet(labels_path)
        self.spectra_dir = Path(spectra_dir)
        self.lower = lower_clip
        self.upper = upper_clip
        # infer peak names from columns suffixes
        self.peak_names = sorted({c.rsplit("_", 1)[0] for c in self.labels.columns if c.endswith("_center")})

        # Determine column that maps to spectra filenames
        if "file" in self.labels.columns:
            self._file_col = "file"
        elif "source_file" in self.labels.columns:
            self._file_col = "source_file"
        else:
            self._file_col = None
            self.labels["generated_file"] = [f"{i}.txt" for i in range(len(self.labels))]
            self._file_col = "generated_file"

    def __len__(self):
        return len(self.labels)

    def _read_spectrum(self, fn: str):
        import numpy as np

        path = self.spectra_dir / fn
        if not path.exists():
            raise FileNotFoundError(f"Missing spectrum file: {path}")
        arr = np.loadtxt(path, dtype=float, usecols=(0, 1))
        if arr.ndim == 1:
            arr = np.expand_dims(arr, axis=0)
        w, y = arr[:, 0], arr[:, 1]
        m = (w >= self.lower) & (w <= self.upper)
        return w[m], y[m]

    def __getitem__(self, idx):
        row = self.labels.iloc[idx]
        filename = str(row[self._file_col])
        w, y = self._read_spectrum(filename)
        # Normalize y to [0,1] per spectrum for stable learning
        y = y.astype(np.float32)
        y = (y - y.min()) / (y.ptp() + 1e-9)
        x = torch.from_numpy(y[None, :])  # (1,N)

        target = {}
        for name in self.peak_names:
            target[f"{name}_presence"] = float(row.get(f"{name}_confidence", 0.0))  # P(z=1)
            target[f"{name}_center"] = float(row.get(f"{name}_center", 0.0))
            target[f"{name}_height"] = float(row.get(f"{name}_height", 0.0))
            target[f"{name}_fwhm"] = float(row.get(f"{name}_fwhm", 0.0))
        return x, target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True, choices=["a1g","carbon"])
    ap.add_argument("--labels", default=None, help="Path to labels.parquet; default training/amortized_bayes/<region>/labels.parquet")
    ap.add_argument("--spectra-dir", required=True, help="Directory of per-spectrum .txt files used in training")
    ap.add_argument("--lower-clip", type=float, required=True)
    ap.add_argument("--upper-clip", type=float, required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out-root", default="models/amortized_bayes")
    args = ap.parse_args()

    labels_path = Path(args.labels) if args.labels else Path("training/amortized_bayes") / args.region / "labels.parquet"
    ds = SpectraWithLabels(args.region, labels_path, Path(args.spectra_dir), args.lower_clip, args.upper_clip)
    peak_names = ds.peak_names

    # discover input length N
    first_file = str(ds.labels.iloc[0][ds._file_col])
    arr0 = np.loadtxt(Path(args.spectra_dir) / first_file, dtype=float, usecols=(0, 1))
    if arr0.ndim == 1:
        arr0 = np.expand_dims(arr0, axis=0)
    w0, y0 = arr0[:, 0], arr0[:, 1]
    m0 = (w0 >= args.lower_clip) & (w0 <= args.upper_clip)
    N = int(np.sum(m0))

    net = AmortizedPeakNet(N, peak_names)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    bce = nn.BCELoss()
    mse = nn.MSELoss()

    def collate(batch):
        xs, ts = zip(*batch)
        X = torch.stack(xs, dim=0)  # (B,1,N)
        # pack targets per head
        T = {k: torch.tensor([t[k] for t in ts], dtype=torch.float32).unsqueeze(-1) for k in ts[0].keys()}
        return X, T

    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)

    net.train()
    for epoch in range(1, args.epochs + 1):
        loss_sum = 0.0
        for X, T in dl:
            out = net(X)
            loss = 0.0
            for name in peak_names:
                # presence trained against Bayesian confidence
                loss += bce(out[f"{name}_presence"], T[f"{name}_presence"])
                # centers/heights/fwhm masked by presence>0.3 to downweight uncertain labels
                mask = (T[f"{name}_presence"] >= 0.3).float()
                for head in ["center", "height", "fwhm"]:
                    pred = out[f"{name}_{head}"]
                    targ = T[f"{name}_{head}"]
                    if mask.sum() > 0:
                        loss += mse(pred * mask, targ * mask)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach())
        print(f"epoch {epoch} loss {loss_sum/len(dl):.4f}")

    out_dir = Path(args.out_root) / args.region
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "peak_names": peak_names, "N": N}, out_dir / "amortized.pt")
    print(f"Saved model to {out_dir/'amortized.pt'}")


if __name__ == "__main__":
    main()

