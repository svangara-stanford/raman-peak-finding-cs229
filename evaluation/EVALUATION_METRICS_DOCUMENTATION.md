# Evaluation Metrics Documentation

This document describes how all evaluation metrics in `output/evals/` are calculated. These metrics assess the quality and consistency of peak detection results across three methods (Bayesian, EM mixture model, and NMF) and two spectral regions (a1g: 200-800 cm⁻¹, carbon: 800-2000 cm⁻¹).

---

## Table of Contents

1. [Spatial and Temporal Smoothness](#1-spatial-and-temporal-smoothness)
2. [NMSE with Respect to Literature Peak Priors](#2-nmse-with-respect-to-literature-peak-priors)
3. [Reconstruction NMSE (Detected Peaks)](#3-reconstruction-nmse-detected-peaks)
4. [Reconstruction NMSE (Fixed Windows)](#4-reconstruction-nmse-fixed-windows)

---

## 1. Spatial and Temporal Smoothness

**Script**: `evaluation/spatial_temporal_smoothness.py`  
**Output Directory**: `output/evals/smoothness/`  
**Output Files**: 
- `spatial_temporal_smoothness.csv` (aggregated across all peaks)
- `spatial_temporal_smoothness_{region}.csv` (per region)
- `spatial_temporal_smoothness_by-peaks_{parameter}_{region}.csv` (per peak, per parameter)

### Overview

Spatial and temporal smoothness metrics evaluate the consistency of peak parameters across spatial locations (x, y) and temporal evolution (timesteps). These metrics are important because physical processes should produce smooth variations in peak parameters, not abrupt jumps.

### Methodology

#### 1.1 Data Loading

For each method (`bayesian`, `em`, `nmf`) and region (`a1g`, `carbon`):
- Load all timestep CSV files from `counts/{method}/{region}/{timestep}.csv` (timesteps 0-113)
- Extract peak parameters: `center`, `height`, `width` for each detected peak
- Reshape data into 3D arrays: `(n_timesteps, 30, 30)` where 30×30 is the spatial grid

#### 1.2 Spatial Smoothness Calculation

**For each timestep and parameter:**

1. **Horizontal Gradients (Δx)**:
   - For each row `y` and column `x` (where `x < 29`):
     - If both `(x, y)` and `(x+1, y)` have valid (non-zero, non-NaN) values:
       - Calculate: `|param[x+1, y] - param[x, y]|`
   - Collect all horizontal gradients across all timesteps, peaks, and parameters

2. **Vertical Gradients (Δy)**:
   - For each row `y` (where `y < 29`) and column `x`:
     - If both `(x, y)` and `(x, y+1)` have valid values:
       - Calculate: `|param[x, y+1] - param[x, y]|`
   - Collect all vertical gradients across all timesteps, peaks, and parameters

3. **Spatial Smoothness Metric**:
   ```
   mean_spatial_delta = (mean(Δx) + mean(Δy)) / 2
   ```
   - Lower values indicate smoother spatial variation (better)
   - Higher values indicate more abrupt spatial changes (worse)

#### 1.3 Temporal Smoothness Calculation

**For each spatial location (x, y) and parameter:**

1. **Temporal Gradients (Δt)**:
   - For each timestep `t` (where `t < 113`):
     - If both timestep `t` and `t+1` have valid values at location `(x, y)`:
       - Calculate: `|param[t+1, x, y] - param[t, x, y]|`
   - Collect all temporal gradients across all spatial locations, peaks, and parameters

2. **Temporal Smoothness Metric**:
   ```
   mean_temporal_delta = mean(Δt)
   ```
   - Lower values indicate smoother temporal evolution (better)
   - Higher values indicate more abrupt temporal changes (worse)

#### 1.4 Aggregation Options

The script supports two aggregation modes:

1. **Aggregated Mode** (default):
   - Computes single smoothness values averaged across all peaks and parameters
   - Output: `spatial_temporal_smoothness.csv`

2. **By-Peaks Mode** (`--by-peaks` flag):
   - Computes separate smoothness values for each peak
   - Output: `spatial_temporal_smoothness_by-peaks_{parameter}_{region}.csv`
   - Peak names are normalized (e.g., `a1g_c` → `a1g_charged`) for consistency across methods

#### 1.5 Parameter Selection

The script can evaluate smoothness for specific parameters:
- `--parameter height`: Only height parameter
- `--parameter width`: Only width parameter  
- `--parameter center`: Only center parameter
- `--parameter all` (default): All parameters combined

### Output Format

**Aggregated CSV** (`spatial_temporal_smoothness.csv`):
```csv
method,region,spatial_smoothness,temporal_smoothness
bayesian,a1g,2.345,1.234
bayesian,carbon,3.456,2.345
...
```

**By-Peaks CSV** (`spatial_temporal_smoothness_by-peaks_height_a1g.csv`):
```csv
method,spatial_smoothness_a1g_charged,temporal_smoothness_a1g_charged,spatial_smoothness_a1g_discharged,temporal_smoothness_a1g_discharged,spatial_smoothness_eg,temporal_smoothness_eg
bayesian,1.234,0.567,2.345,1.234,3.456,2.345
...
```

---

## 2. NMSE with Respect to Literature Peak Priors

**Script**: `evaluation/literature_fit_eval.py`  
**Output Directory**: `output/evals/nmse_peaks/`  
**Output Files**:
- `nmse_by_peak.csv` (per-peak NMSE for height and width)
- `nmse_by_region.csv` (region-averaged NMSE)

### Overview

This metric evaluates how well detected peak parameters (center, height, width) match literature-defined expected ranges. The NMSE is calculated by comparing detected values against prior ranges from `data/end_members_{region}.csv`.

### Methodology

#### 2.1 Prior Loading

For each region (`a1g`, `carbon`):
- Load peak priors from `data/end_members_{region}.csv`
- Extract for each peak:
  - `x (center)`: Expected center position
  - `x (lower limit)`: Lower bound for center
  - `x (upper limit)`: Upper bound for center
  - `FWHM (lower limit)`: Lower bound for FWHM
  - `FWHM (upper limit)`: Upper bound for FWHM

**Peak Mappings**:
- A1g region: `A1g (charged)`, `A1g (discharged)`, `Eg`
- Carbon region: `D`, `G`, `U1`, `U2`, `U3`

#### 2.2 Center Error Calculation

For each detected peak:

```python
if height == 0:
    center_error = 0.0  # Peak not detected
elif x_lower <= center <= x_upper:
    center_error = 0.0  # Within expected range
elif center < x_lower:
    center_error = x_lower - center  # Below range
else:  # center > x_upper
    center_error = center - x_upper  # Above range
```

#### 2.3 Width Error Calculation

For each detected peak:

```python
if height == 0:
    width_error = 0.0  # Peak not detected
elif fwhm_lower <= width <= fwhm_upper:
    width_error = 0.0  # Within expected range
elif width < fwhm_lower:
    width_error = fwhm_lower - width  # Below range
else:  # width > fwhm_upper
    width_error = width - fwhm_upper  # Above range
```

#### 2.4 NMSE Calculation

**For Height NMSE**:
1. Calculate center error for each spectrum (all x, y, timesteps)
2. Normalize by height value: `normalized_error = center_error / height` (if height > 0)
3. Compute NMSE: `NMSE_height = mean(normalized_error²)`

**For Width NMSE**:
1. Calculate width error for each spectrum (all x, y, timesteps)
2. Normalize by width value: `normalized_error = width_error / width` (if width > 0)
3. Compute NMSE: `NMSE_width = mean(normalized_error²)`

**Note**: The "height" NMSE actually uses center error normalized by height, while "width" NMSE uses width error normalized by width.

#### 2.5 Aggregation

- **Per-Peak**: NMSE calculated separately for each peak
- **Per-Region**: Average NMSE across all peaks in the region

### Output Format

**Per-Peak CSV** (`nmse_by_peak.csv`):
```csv
method,region,peak,original_peak_name,nmse_height,nmse_width
bayesian,a1g,a1g_c,A1g (charged),0.0123,0.0456
bayesian,a1g,a1g_d,A1g (discharged),0.0234,0.0567
...
```

**Per-Region CSV** (`nmse_by_region.csv`):
```csv
method,region,avg_nmse_height,avg_nmse_width
bayesian,a1g,0.0178,0.0512
bayesian,carbon,0.0234,0.0678
...
```

---

## 3. Reconstruction NMSE (Detected Peaks)

**Script**: `tools/calculate_reconstruction_nmse.py`  
**Output Directory**: `output/evals/nmse_recon/`  
**Output Files**:
- `nmse_by_region.csv` (6 rows: 3 methods × 2 regions)
- `nmse_by_peak.csv` (24 rows: 8 peaks × 3 methods)
- `nmse_by_method.csv` (3 rows: one per method, averaged across regions)

### Overview

This metric evaluates reconstruction quality by comparing preprocessed observed spectra against model-fitted spectra reconstructed from detected peak parameters. NMSE is calculated only within windows defined by detected peak positions and widths.

### Methodology

#### 3.1 Preprocessing

For each spectrum (method, timestep, x, y):
1. Load raw spectrum from `data/{timestep}.txt`
2. Apply standard preprocessing (same as `generate_counts*.py`):
   - Despiking (median filtering)
   - Smoothing (Savitzky-Golay)
   - Baseline correction (Asymmetric Least Squares)
   - Clipping to region window:
     - A1g: 200-800 cm⁻¹
     - Carbon: 800-2000 cm⁻¹

#### 3.2 Spectrum Reconstruction

For each spectrum:
1. Load peak parameters from `counts/{method}/{region}/{timestep}.csv` for coordinates (x, y)
2. For each detected peak (center, height, width from counts CSV):
   - If peak is detected (center ≠ 0, height ≠ 0, width ≠ 0):
     - Calculate Lorentzian peak:
       ```
       L(x) = H / (1 + 4 * ((x - center) / width)²)
       ```
       where `H` is height, `center` is center position, `width` is FWHM
   - Sum all Lorentzian peaks to create reconstructed spectrum

#### 3.3 NMSE Calculation in Peak Windows

**Window Definition**:
- For each detected peak, create window: `[center - FWHM, center + FWHM]`
- Only calculate NMSE within these windows (not across entire spectrum)

**Per-Peak NMSE**:
For each detected peak:
1. Extract observed and reconstructed values in window: `[center - FWHM, center + FWHM]`
2. Calculate:
   ```
   MSE = mean((observed - reconstructed)²)
   mean_sq_obs = mean(observed²)
   NMSE_peak = MSE / mean_sq_obs
   ```

**Overall NMSE**:
1. Combine all peak windows (remove duplicates)
2. Extract observed and reconstructed values in all windows
3. Calculate:
   ```
   MSE = mean((observed - reconstructed)²)
   mean_sq_obs = mean(observed²)
   NMSE_overall = MSE / mean_sq_obs
   ```

#### 3.4 Aggregation

- **Per-Region**: Average NMSE across all spectra in the region
- **Per-Peak**: Average NMSE for each peak across all spectra where that peak was detected
- **Per-Method**: Average NMSE across both regions

**Note**: Spectra where no peaks are detected (reconstruction is empty) are excluded from the calculation (return `np.nan`).

### Output Format

**Per-Region CSV** (`nmse_by_region.csv`):
```csv
method,region,nmse,nmse_std,n_spectra,total_spectra
bayesian,a1g,0.210046,0.170752,102586,102600
bayesian,carbon,0.133520,0.051906,102600,102600
...
```

**Per-Peak CSV** (`nmse_by_peak.csv`):
```csv
method,peak,nmse,nmse_std,n_spectra
bayesian,a1g_c,0.234567,0.123456,102586
bayesian,a1g_d,0.345678,0.234567,102586
...
```

**Per-Method CSV** (`nmse_by_method.csv`):
```csv
method,nmse,nmse_std,n_spectra
bayesian,0.171780,0.131865,205186
em,0.118041,0.092046,157484
nmf,0.314880,0.232756,205185
```

### Parallelization

The script supports SLURM array job parallelization:
- **Array Job**: `tools/slurm/calculate_reconstruction_nmse_array.sh`
  - Processes one timestep per array task (114 tasks)
  - Saves intermediate results to `output/evals/nmse_recon/intermediate/`
- **Aggregation**: `tools/slurm/aggregate_nmse_recon.sh`
  - Combines intermediate results into final CSVs

---

## 4. Reconstruction NMSE (Fixed Windows)

**Script**: `tools/reconstruction_error_fixed_range.py`  
**Output Directory**: `output/evals/nmse_fixed_range/`  
**Output Files**:
- `nmse_by_region.csv` (6 rows: 3 methods × 2 regions)
- `nmse_by_peak.csv` (24 rows: 8 peaks × 3 methods)
- `nmse_by_method.csv` (3 rows: one per method, averaged across regions)

### Overview

This metric is similar to Section 3, but uses **fixed windows** based on literature peak centers rather than detected peak positions. This allows comparison across methods even when peaks are not detected or are detected at different positions.

### Methodology

#### 4.1 Preprocessing

Same as Section 3.1:
- Load raw spectrum and apply standard preprocessing
- Clip to region window (a1g: 200-800 cm⁻¹, carbon: 800-2000 cm⁻¹)

#### 4.2 Spectrum Reconstruction

Same as Section 3.2:
- Load peak parameters from counts CSV
- Reconstruct spectrum using Lorentzians from detected peaks

#### 4.3 Peak Center Loading

Load peak centers from literature priors:
- **A1g region** (`data/end_members_a1g.csv`):
  - A1g (charged): 595.49 cm⁻¹
  - A1g (discharged): 534.54 cm⁻¹
  - Eg: 476.03 cm⁻¹

- **Carbon region** (`data/end_members_carbon.csv`):
  - D: 1330.55 cm⁻¹
  - G: 1596.78 cm⁻¹
  - U1: 1173.32 cm⁻¹
  - U2: 1508.07 cm⁻¹
  - U3: 1563.96 cm⁻¹

#### 4.4 NMSE Calculation in Fixed Windows

**Window Definition**:
- For each peak from literature priors, create **fixed window**: `[center - 30, center + 30]` cm⁻¹
- Window size is constant (±30 cm⁻¹) regardless of detected peak width
- Windows are based on literature centers, not detected centers

**Per-Peak NMSE**:
For each literature peak:
1. Extract observed and reconstructed values in fixed window: `[literature_center - 30, literature_center + 30]`
2. Calculate:
   ```
   MSE = mean((observed - reconstructed)²)
   mean_sq_obs = mean(observed²)
   NMSE_peak = MSE / mean_sq_obs
   ```

**Overall NMSE**:
1. Combine all fixed windows (remove duplicates)
2. Extract observed and reconstructed values in all windows
3. Calculate overall NMSE as above

#### 4.5 Key Differences from Section 3

| Aspect | Detected Peaks (Section 3) | Fixed Windows (Section 4) |
|--------|---------------------------|---------------------------|
| Window Definition | `[detected_center - FWHM, detected_center + FWHM]` | `[literature_center - 30, literature_center + 30]` |
| Window Size | Variable (depends on detected FWHM) | Fixed (±30 cm⁻¹) |
| Window Position | Based on detected center | Based on literature center |
| Requires Detection | Yes (excludes spectra with no peaks) | No (always evaluates fixed windows) |
| Method Comparison | May be biased if detection rates differ | Fair comparison across methods |

#### 4.6 Aggregation

Same as Section 3.4:
- **Per-Region**: Average NMSE across all spectra
- **Per-Peak**: Average NMSE for each literature peak
- **Per-Method**: Average NMSE across both regions

### Output Format

Same format as Section 3, but peak names use literature labels:
- `A1g (charged)`, `A1g (discharged)`, `Eg` (for a1g region)
- `D`, `G`, `U1`, `U2`, `U3` (for carbon region)

### Parallelization

The script supports SLURM array job parallelization:
- **Array Job**: `tools/slurm/reconstruction_error_fixed_range_array.sh`
  - Processes one timestep per array task (114 tasks)
  - Saves intermediate results to `output/evals/nmse_fixed_range/intermediate/`
- **Aggregation**: `tools/slurm/aggregate_nmse_fixed_range.sh`
  - Combines intermediate results into final CSVs

---

## Summary of Evaluation Metrics

| Metric | Purpose | Window Definition | Output Location |
|--------|---------|-------------------|-----------------|
| **Spatial/Temporal Smoothness** | Assess consistency across space and time | N/A (gradient-based) | `output/evals/smoothness/` |
| **NMSE vs Literature Priors** | Assess agreement with expected ranges | N/A (error-based) | `output/evals/nmse_peaks/` |
| **Reconstruction NMSE (Detected)** | Assess reconstruction quality | `[detected_center ± FWHM]` | `output/evals/nmse_recon/` |
| **Reconstruction NMSE (Fixed)** | Assess reconstruction quality (fair comparison) | `[literature_center ± 30]` | `output/evals/nmse_fixed_range/` |

---

## Common Preprocessing Pipeline

All reconstruction-based metrics use the same preprocessing pipeline (from `src/preprocessing.py`):

1. **Despiking**: Median filtering with kernel size 3, threshold 3.0×MAD
2. **Smoothing**: Savitzky-Golay filter (window_length=31, polyorder=2)
3. **Baseline Correction**: Asymmetric Least Squares (λ=1e5, p=0.01, iterations=10)
4. **Clipping**: 
   - A1g: 200-800 cm⁻¹
   - Carbon: 800-2000 cm⁻¹

This ensures consistent comparison across all evaluation metrics.

---

## Lorentzian Peak Model

All reconstruction metrics use the same Lorentzian peak model:

```
L(x) = H / (1 + 4 * ((x - μ) / FWHM)²)
```

where:
- `H` = peak height (from counts CSV)
- `μ` = peak center (from counts CSV)
- `FWHM` = full width at half maximum (from counts CSV, labeled as "width")

The reconstructed spectrum is the sum of all detected Lorentzian peaks.

---

## Notes on Method Differences

### Peak Naming Conventions

Different methods use different peak name formats in counts CSVs:
- **Bayesian**: `a1g_c`, `a1g_d`, `eg`
- **EM/NMF**: `a1g_charged`, `a1g_discharged`, `eg`
- **Carbon** (all methods): `d`, `g`, `u1`, `u2`, `u3`

Evaluation scripts handle these naming differences through mapping functions.

### Detection Rates

- **Bayesian**: Detects at least one peak in nearly all spectra
- **EM**: More conservative, fails to detect peaks in ~27% of spectra (a1g region)
- **NMF**: Similar detection rate to Bayesian

This difference affects the number of valid spectra included in reconstruction NMSE calculations (Section 3), but not in fixed-window calculations (Section 4).

---

## Running Evaluations

### Spatial/Temporal Smoothness

```bash
# Aggregated across all peaks
python evaluation/spatial_temporal_smoothness.py

# By individual peaks
python evaluation/spatial_temporal_smoothness.py --by-peaks

# For specific parameter
python evaluation/spatial_temporal_smoothness.py --parameter height
```

### NMSE vs Literature Priors

```bash
python evaluation/literature_fit_eval.py
```

### Reconstruction NMSE (Detected Peaks)

```bash
# Sequential (slow)
python tools/calculate_reconstruction_nmse.py

# Parallelized on Sherlock
sbatch tools/slurm/calculate_reconstruction_nmse_array.sh
sbatch tools/slurm/aggregate_nmse_recon.sh
```

### Reconstruction NMSE (Fixed Windows)

```bash
# Sequential (slow)
python tools/reconstruction_error_fixed_range.py

# Parallelized on Sherlock
sbatch tools/slurm/reconstruction_error_fixed_range_array.sh
sbatch tools/slurm/aggregate_nmse_fixed_range.sh
```

---

## References

- Preprocessing: `src/preprocessing.py`
- Peak Detection: `src/peak_detection_bayes.py`, `src/em_mixture_model/`, `src/nmf_pca/`
- Lorentzian Model: `src/bayes_peak/lineshapes.py`
- Prior Definitions: `data/end_members_a1g.csv`, `data/end_members_carbon.csv`



