# Raman Peak Finding Suite

A comprehensive Python toolkit for preprocessing, peak detection, and analysis of line-scan Raman spectroscopy data from Li-ion battery cathodes. The suite implements multiple peak detection methods with rigorous evaluation metrics.

## Overview

This codebase provides a complete pipeline for analyzing Raman spectroscopy data, from raw spectral preprocessing to sophisticated peak detection using multiple algorithms. The system is designed for analyzing line-scan spectra with spatial and temporal dimensions, enabling the study of battery cathode materials through their characteristic Raman peaks.

### Key Features

- **Robust Preprocessing**: Spike removal, baseline correction, and noise reduction
- **Multiple Peak Detection Methods**: Bayesian inference, EM mixture models, and NMF
- **Spatial Analysis**: Converts spectral data into 2D spatial maps
- **Comprehensive Evaluation**: Multiple metrics for assessing peak detection quality
- **Batch Processing**: Handles multiple timepoints automatically
- **Modular Design**: Clean separation between preprocessing, analysis, and visualization components

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd raman-peak-finding
```

2. Create and activate the conda environment:
```bash
conda env create -f environment.yml
conda activate raman-linescan
```

3. Verify installation:
```bash
python -c "import numpy, scipy, xarray; print('Environment ready')"
```

## Quick Start

### Basic Preprocessing

Process a single spectrum:
```bash
python src/robust_fitting.py --data-file data/0.txt --line 0 --plot
```

### Batch Preprocessing

Process all timepoints:
```bash
python src/main.py
```

This generates:
- `output/preprocessed_maps.nc`: NetCDF dataset with spatial maps
- `output/preprocessed_summary.parquet`: Parquet summary of results
- `output/mean_intensity_t0.png`: Quick-look heatmaps

### Peak Detection

Generate peak counts using Bayesian method:
```bash
python tools/generate_counts.py --method bayesian --region a1g
```

Available methods: `bayesian`, `em`, `nmf`

## Peak Detection Methods

The suite implements three different peak detection approaches:

### 1. Bayesian Peak Detection (`bayesian`)

**Mathematical Framework**: Hierarchical Bayesian inference with MCMC sampling

- **Lineshapes**: Pseudo-Voigt (Lorentzian-Gaussian mixture)
- **Background**: B-spline basis with roughness penalty
- **Likelihood**: Robust Student-t distribution
- **Priors**: Truncated normal for centers, log-normal for FWHM, half-Student-t for amplitudes
- **Sampling**: Metropolis-Hastings within Gibbs
- **Features**: 
  - Early stopping on convergence
  - Two-stage detection for speedup
  - Uncertainty quantification with credible intervals

**Usage**:
```python
from src.peak_detection_bayes import detect_peaks
from src.preprocessing import load_spectrum, subtract_baseline, denoise

wavenumbers = np.loadtxt("data/x-scale.txt")
data = load_spectrum("data/0.txt")
spectrum = data[0]

# Preprocess
y = subtract_baseline(wavenumbers, spectrum)
y = denoise(y)

# Detect peaks
peaks = detect_peaks(wavenumbers, y, fast_mode=True)
```

### 2. EM Mixture Model (`em`)

**Mathematical Framework**: Expectation-Maximization algorithm for mixture decomposition

- **Lineshapes**: Lorentzian or Gaussian
- **Background**: Constant or adaptive
- **Optimization**: Trust Region Reflective algorithm
- **Features**: 
  - Soft responsibilities for peak assignment
  - SNR-based confidence computation
  - Automatic peak presence detection

**Usage**:
```bash
python tools/generate_counts_em.py --region a1g
```

### 3. NMF (`nmf`)

**Mathematical Framework**: Non-negative Matrix Factorization

- **Decomposition**: X ≈ W·H
- **Training**: Learns end-member components from data
- **Inference**: Projects new spectra onto learned components
- **Features**:
  - Unsupervised learning of peak patterns
  - Component-to-peak mapping
  - Coefficient-based presence detection

**Usage**:
```bash
python tools/generate_counts_nmf.py --region a1g
```

## Target Peaks

### A1g Region (200-800 cm⁻¹)
- **A1g (charged)**: ~595 cm⁻¹ (expected range: 590-610 cm⁻¹)
- **A1g (discharged)**: ~535 cm⁻¹ (expected range: 530-550 cm⁻¹)
- **Eg**: ~476 cm⁻¹ (expected range: 470-490 cm⁻¹)

### Carbon Region (800-2000 cm⁻¹)
- **D**: ~1330 cm⁻¹
- **G**: ~1596 cm⁻¹
- **U1**: ~1173 cm⁻¹
- **U2**: ~1508 cm⁻¹
- **U3**: ~1563 cm⁻¹

## Data Format

### Input Data

- **Spectra**: Tab-delimited `.txt` files (no headers) in `data/` directory
  - Format: 900 rows × 1025 columns (column 0 is NaN, ignored)
  - Each row represents one spectrum from the 30×30 spatial grid
  - Files named `0.txt` through `113.txt` for each timepoint (FOR CS 229, I HAVE ONLY INCLUDED 0.TXT)
- **Wavenumbers**: `data/x-scale.txt` contains the wavenumber axis (1024 values, 99.9-2719.0 cm⁻¹)
- **Peak Priors**: `data/end_members_{region}.csv` contains expected peak positions and ranges

### Output Format

**Preprocessing Output**:
- `output/preprocessed_maps.nc`: NetCDF dataset with spatial-temporal data
- `output/preprocessed_summary.parquet`: Parquet summary of processed data

**Peak Detection Output**:
NOTE: FOR CS229, I HAVE ONLY INCLUDED 0.CSV FOR EACH COUNTS SUBFOLDER
- `counts/{method}/{region}/{timepoint}.csv`: Peak parameters for each spectrum
  - Columns: `x`, `y`, `peak_name`, `center`, `height`, `width`, `confidence`
- `counts/{method}/{region}/`: Organized by method and spectral region

**Evaluation Output**:
- `output/evals/`: Comprehensive evaluation metrics (see Evaluation section)

## Preprocessing Pipeline

The standard preprocessing pipeline consists of:

1. **Spike Removal**: Median filtering (kernel=3, threshold=3.0×MAD)
2. **Smoothing**: Savitzky-Golay filter (window_length=31, polyorder=2)
3. **Baseline Correction**: Asymmetric Least Squares (λ=1e5, p=0.01, iterations=10)
4. **Region Clipping**: 
   - A1g: 200-800 cm⁻¹
   - Carbon: 800-2000 cm⁻¹

**Python API**:
```python
import numpy as np
from src.preprocessing import load_spectrum, subtract_baseline, denoise

# Load data
wavenumbers = np.loadtxt("data/x-scale.txt")
data = load_spectrum("data/0.txt")
spectrum = data[0]  # First spectrum

# Apply preprocessing
y = subtract_baseline(wavenumbers, spectrum)
y = denoise(y)

# Access processed spectrum
print(f"Processed range: [{y.min():.2f}, {y.max():.2f}]")
```

## Evaluation Metrics

The suite includes comprehensive evaluation metrics for assessing peak detection quality:

### 1. Spatial and Temporal Smoothness

Assesses consistency of peak parameters across spatial locations and temporal evolution.

```bash
python evaluation/spatial_temporal_smoothness.py
```

**Output**: `output/evals/smoothness/spatial_temporal_smoothness.csv`

### 2. NMSE vs Literature Priors

Evaluates how well detected peak parameters match literature-defined expected ranges.

```bash
python evaluation/literature_fit_eval.py
```

**Output**: `output/evals/nmse_peaks/nmse_by_peak.csv`

### 3. Reconstruction NMSE (Detected Peaks)

Compares preprocessed observed spectra against model-fitted spectra reconstructed from detected peaks.

```bash
python tools/calculate_reconstruction_nmse.py
```

**Output**: `output/evals/nmse_recon/nmse_by_region.csv`

### 4. Reconstruction NMSE (Fixed Windows)

Similar to above, but uses fixed windows based on literature peak centers for fair comparison across methods.

```bash
python tools/reconstruction_error_fixed_range.py
```

**Output**: `output/evals/nmse_fixed_range/nmse_by_region.csv`

### 5. Cross-Model Agreement

Evaluates agreement between different peak detection methods.

```bash
python evaluation/cross_model_agreement.py
```

### 6. Stability Across Similar Spectra

Assesses consistency of peak detection across similar spectra.

```bash
python evaluation/stability_across_similar_spectra.py
```

### 7. Synthetic Peak Recovery

Tests peak detection performance on synthetic data with known ground truth.

```bash
python evaluation/synthetic_peak_recovery.py
```

## Visualization and Demos

### Peak Detection Demos

Visualize peak detection results for individual spectra:

```bash
# Bayesian method
python tools/demos/peak_detection_demo_bayesian.py --region a1g --file data/0.txt

# EM method
python tools/demos/peak_detection_demo_em_mixture_model.py --region a1g --file data/0.txt

# NMF method
python tools/demos/peak_detection_demo_nmf_pca.py --region a1g --file data/0.txt
```

### Spatial Maps

Generate spatial maps of peak properties:

```bash
# A1g region maps
python tools/a1g/generate_combined_maps.py
python tools/a1g/generate_red_maps.py
python tools/a1g/generate_green_maps.py

# Carbon region maps
python tools/carbon/generate_D_maps.py
python tools/carbon/generate_G_maps.py
python tools/carbon/generate_DG_ratio_maps.py
```

### Videos

Generate videos showing temporal evolution:

```bash
python tools/generate_video.py --method bayesian --region a1g
```

## Configuration

### Preprocessing Parameters

Edit `src/config/params.yaml`:

```yaml
# Data paths
data_dir: "../../data/"
x_scale_path: "../../data/x-scale.txt"
output_dir: "../../output/"

# Preprocessing parameters
smoothing_window: 5
baseline_order: 2
savgol_window_length: 71
savgol_polyorder: 2

# Bayesian peak detection parameters
bayesian_peak_finding:
  include_bayesian_baseline: false
  baseline_spline_knots: 20
  baseline_lambda: 1.0e5
  n_iter: 6000
  burn_in: 3000
  thin: 5
  seed: 123
```

## Project Structure

```
raman-peak-finding/
├── src/                    # Core source code
│   ├── preprocessing.py    # Preprocessing functions
│   ├── main.py            # Main processing pipeline
│   ├── peak_detection/    # Peak detection registry
│   ├── bayes_peak/        # Bayesian peak detection
│   ├── em_mixture_model/  # EM mixture model
│   └── nmf_pca/           # NMF methods
├── data/                  # Input data files
├── output/                # Generated output files
│   ├── evals/            # Evaluation metrics
│   └── plots/            # Visualization outputs
├── counts/               # Peak count results
│   ├── bayesian/        # Bayesian method results
│   ├── em/              # EM method results
│   └── nmf/             # NMF method results
├── tools/               # Utility scripts
│   ├── demos/          # Demo scripts
│   └── slurm/          # SLURM job scripts
├── evaluation/          # Evaluation metrics
├── tests/              # Testing framework
└── environment.yml     # Conda environment
```

## Performance

### Computational Requirements

- **Preprocessing**: ~1-5 ms per spectrum
- **Bayesian Peak Detection**: ~10-60 seconds per spectrum (CPU)
- **EM Peak Detection**: ~1-5 seconds per spectrum
- **NMF Peak Detection**: ~0.1-1 seconds per spectrum (after training)

### Memory Usage

- **Single spectrum**: ~8 KB (1024 float64 values)
- **Full timepoint**: ~7 MB (900 × 1024 values)
- **Complete dataset**: ~800 MB (114 timepoints)
- **Bayesian MCMC**: ~50-100 MB per spectrum (MCMC chains)

## Parallelization

The suite supports SLURM array jobs for parallel processing:

```bash
# Example: Parallel reconstruction error calculation
sbatch tools/slurm/calculate_reconstruction_nmse_array.sh
sbatch tools/slurm/aggregate_nmse_recon.sh
```

## Acknowledgements

The author would like to acknowledge Cursor for programming and code development support. 
