# NMF/PCA Peak Detection - Quick Start Guide

This guide shows how to train, test, and use the NMF/PCA baseline method for Raman peak detection.

## Overview

The NMF/PCA method:
1. **Fits** basis components from a collection of spectra (per region)
2. **Maps** components to peak names using prior windows
3. **Detects** peaks by projecting new spectra onto the fitted components

## Step 1: Train/Fit the Model

### Fit A1g Region (NMF)

```bash
python -m src.nmf_pca.fit \
  --region a1g \
  --data-dir data \
  --lower-clip 200 \
  --upper-clip 800 \
  --input-len 768 \
  --method nmf \
  --max-iter 400
```

**Outputs:**
- `models/nmf_pca/a1g/nmf/nmf_a1g.npz` - Fitted components and metadata
- `models/nmf_pca/a1g/nmf/mapping_nmf_a1g.json` - Component-to-peak mapping
- `models/nmf_pca/a1g/nmf/diagnostics_nmf_a1g.json` - Fit diagnostics
- `parsed_data/nmf_cache/a1g/spectra_200_800_768.npz` - Cached preprocessed spectra

### Fit Carbon Region (NMF)

```bash
python -m src.nmf_pca.fit \
  --region carbon \
  --data-dir data \
  --lower-clip 800 \
  --upper-clip 2000 \
  --input-len 1024 \
  --method nmf \
  --max-iter 400
```

### Fit with PCA (Alternative Method)

```bash
python -m src.nmf_pca.fit \
  --region a1g \
  --data-dir data \
  --lower-clip 200 \
  --upper-clip 800 \
  --input-len 768 \
  --method pca
```

### Advanced Options

**Limit training data (for quick testing):**
```bash
python -m src.nmf_pca.fit \
  --region a1g \
  --data-dir data \
  --lower-clip 200 \
  --upper-clip 800 \
  --input-len 768 \
  --method nmf \
  --batch-limit 1000  # Use only first 1000 spectra
```

**Override component count:**
```bash
python -m src.nmf_pca.fit \
  --region a1g \
  --data-dir data \
  --lower-clip 200 \
  --upper-clip 800 \
  --input-len 768 \
  --method nmf \
  --n-components 5  # Default is K+1 (K = number of priors)
```

**Custom output directory:**
```bash
python -m src.nmf_pca.fit \
  --region a1g \
  --data-dir data \
  --lower-clip 200 \
  --upper-clip 800 \
  --input-len 768 \
  --method nmf \
  --outdir custom_models/a1g_nmf
```

## Step 2: Visualize Detection on a Single Spectrum

After fitting, test detection on a single spectrum:

### A1g Demo

```bash
python tools/demos/peak_detection_demo_nmf_pca.py \
  --region a1g \
  --file data/0.txt \
  --lower-clip 200 \
  --upper-clip 800 \
  --input-len 768 \
  --method nmf \
  --out figures/nmf_demo_a1g.png
```

### Carbon Demo

```bash
python tools/demos/peak_detection_demo_nmf_pca.py \
  --region carbon \
  --file data/0.txt \
  --lower-clip 800 \
  --upper-clip 2000 \
  --input-len 1024 \
  --method nmf \
  --out figures/nmf_demo_carbon.png
```

**Output:** A figure showing:
- Preprocessed spectrum (black)
- Reconstruction from components (orange)
- Detected peak centers with labels and confidence (green vertical lines)

## Step 3: Use Programmatically

### Basic Detection

```python
import numpy as np
from pathlib import Path
from src.priors_io import load_priors
from src.nmf_pca import detect_peaks

# Load priors for the region
priors = load_priors("a1g")

# Load your spectrum
wavenumbers = np.loadtxt("data/x-scale.txt")
intensities = np.loadtxt("data/0.txt")  # or load a single row

# Configure detection
config = {
    "preprocessing": {
        "lower_clip": 200.0,
        "upper_clip": 800.0,
    },
    "nmf_pca": {
        "method": "nmf",
        "model_path": "models/nmf_pca/a1g/nmf/nmf_a1g.npz",
        "mapping_path": "models/nmf_pca/a1g/nmf/mapping_nmf_a1g.json",
        "height_rescale": True,
        "tau": 0.02,  # Optional: presence threshold
        "conf_beta": 8.0,  # Optional: confidence sigmoid beta
        "conf_s0": 0.05,  # Optional: confidence sigmoid offset
    },
}

# Detect peaks
results = detect_peaks(wavenumbers, intensities, priors, config)

# Inspect results
for result in results:
    if result.present:
        print(f"{result.name}: center={result.center:.1f} cm⁻¹, "
              f"height={result.height:.2f}, confidence={result.confidence:.3f}")
```

### Batch Processing Multiple Spectra

```python
import numpy as np
from pathlib import Path
from src.priors_io import load_priors
from src.nmf_pca import detect_peaks

priors = load_priors("a1g")
wavenumbers = np.loadtxt("data/x-scale.txt")

config = {
    "preprocessing": {"lower_clip": 200.0, "upper_clip": 800.0},
    "nmf_pca": {
        "method": "nmf",
        "model_path": "models/nmf_pca/a1g/nmf/nmf_a1g.npz",
        "mapping_path": "models/nmf_pca/a1g/nmf/mapping_nmf_a1g.json",
    },
}

# Process all spectra in a file
data = np.loadtxt("data/0.txt")
if data.ndim == 1:
    data = data[np.newaxis, :]

all_results = []
for i, intensities in enumerate(data):
    results = detect_peaks(wavenumbers, intensities, priors, config)
    all_results.append(results)
    print(f"Spectrum {i}: {sum(r.present for r in results)} peaks detected")
```

## Step 4: Verify Model Artifacts

After fitting, check that artifacts were created:

```bash
# Check model files
ls -lh models/nmf_pca/a1g/nmf/

# Expected files:
# - nmf_a1g.npz (components, metadata)
# - mapping_nmf_a1g.json (component assignments)
# - diagnostics_nmf_a1g.json (fit statistics)
```

View diagnostics:
```bash
cat models/nmf_pca/a1g/nmf/diagnostics_nmf_a1g.json
```

View mapping:
```bash
cat models/nmf_pca/a1g/nmf/mapping_nmf_a1g.json
```

## Troubleshooting

### "FileNotFoundError: Could not find wavenumber axis"
Ensure `data/x-scale.txt` exists or provide `--x-axis` in the demo.

### "Not enough spectra to fit N components"
- Reduce `--n-components` or
- Remove `--batch-limit` to use all available spectra

### "input_len does not match model axis length"
The `--input-len` in the demo must match the `--input-len` used during fitting.

### Component count mismatch
Default is `K+1` where `K` = number of priors. If you override `--n-components`, ensure it's ≥ `K`.

## Typical Workflow

1. **First time setup:**
   ```bash
   # Fit A1g
   python -m src.nmf_pca.fit --region a1g --data-dir data \
     --lower-clip 200 --upper-clip 800 --input-len 768 --method nmf
   
   # Fit Carbon
   python -m src.nmf_pca.fit --region carbon --data-dir data \
     --lower-clip 800 --upper-clip 2000 --input-len 1024 --method nmf
   ```

2. **Test on a sample:**
   ```bash
   python tools/demos/peak_detection_demo_nmf_pca.py \
     --region a1g --file data/0.txt \
     --lower-clip 200 --upper-clip 800 --input-len 768 --method nmf \
     --out figures/test_a1g.png
   ```

3. **Use in your code:**
   Import `detect_peaks` from `src.nmf_pca` and configure as shown above.

## Next Steps

- Compare NMF vs PCA by fitting both and running demos
- Adjust `--max-iter` for NMF if convergence is slow
- Tune `tau`, `conf_beta`, `conf_s0` in detection config for your use case
- Integrate into batch processing pipelines (see `tools/generate_counts.py` for patterns)

