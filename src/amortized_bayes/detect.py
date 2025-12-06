from typing import Dict, List
import numpy as np
import torch
from src.types import PeakPrior, PeakResult
from src.amortized_bayes.model import AmortizedPeakNet


# shared preprocessing (optional)
try:
    from src.preprocessing import preprocess_spectrum
except Exception:
    def preprocess_spectrum(w, y, config): return (w, y)


def detect_peaks_mvp(
    wavenumbers: "np.ndarray",
    intensities: "np.ndarray",
    priors: "List[PeakPrior]",
    config: "Dict"
) -> "List[PeakResult]":
    """
    Fast forward pass using the trained amortized model.
    Expects a checkpoint at models/amortized_bayes/<region>/amortized.pt
    """
    region = config.get("region", "a1g")
    ckpt_path = config.get("ckpt_path", f"models/amortized_bayes/{region}/amortized.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu")

    peak_names = ckpt["peak_names"]
    N = ckpt["N"]
    net = AmortizedPeakNet(N, peak_names)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    w, y = preprocess_spectrum(wavenumbers, intensities, config.get("preprocessing", {}))
    # clip length N if needed (assume same sampling)
    if len(y) != N:
        # simple resample via linear interp
        w_uniform = np.linspace(w.min(), w.max(), N)
        y = np.interp(w_uniform, w, y)
        w = w_uniform
    # normalize as in training
    y = (y - y.min()) / (y.ptp() + 1e-9)
    X = torch.from_numpy(y.astype(np.float32)).unsqueeze(0).unsqueeze(0)  # (1,1,N)

    with torch.no_grad():
        out = net(X)

    # map outputs to priors order
    name_to_idx = {p.name: i for i,p in enumerate(priors)}
    results = [None] * len(priors)
    for p in priors:
        if p.name not in peak_names:
            results[name_to_idx[p.name]] = PeakResult(p.name, False, 0.0, 0.0, 0.0, 0.0)
            continue
        pres = float(out[f"{p.name}_presence"].item())
        present = pres >= float(config.get("presence_thresh", 0.5))
        center = float(out[f"{p.name}_center"].item()) if present else 0.0
        height = float(out[f"{p.name}_height"].item()) if present else 0.0
        fwhm  = float(out[f"{p.name}_fwhm"].item()) if present else 0.0
        results[name_to_idx[p.name]] = PeakResult(
            name=p.name,
            present=present,
            center=center,
            height=height,
            fwhm=fwhm,
            confidence=pres if present else 0.0
        )
    return results

