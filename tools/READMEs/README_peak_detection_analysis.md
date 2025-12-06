# Peak Detection Analysis Tools

This directory contains tools for performing Bayesian peak detection on preprocessed Raman spectroscopy data, specifically targeting the three key peaks: A1g (charged), A1g (discharged), and Eg.

## Files Created

### 1. `create_peak_detection_plots.py`
- **Purpose**: Creates peak detection plots with Bayesian analysis
- **Features**:
  - Randomly selects 5 spectra from the `data/` folder
  - Applies full preprocessing pipeline (despiking, baseline removal, smoothing)
  - Uses Bayesian peak detection to identify the three target peaks
  - Creates PNG plots showing processed data with color-coded peaks
  - Includes confidence bar charts for each detected peak
  - **NEW**: X-axis clipped to 200-800 cm⁻¹ for better visualization
  - **NEW**: Full Lorentzian peak shapes drawn for each detected peak

### 2. `summarize_peak_detection_results.py`
- **Purpose**: Analyzes peak detection performance across multiple spectra
- **Features**:
  - Samples 20 random spectra for comprehensive analysis
  - Calculates statistics for each peak type (center, height, width, confidence)
  - Provides performance metrics and success rates

## Target Peaks

The Bayesian peak detection is configured to identify three specific peaks:

1. **A1g (charged)**: ~595 cm⁻¹ (expected range: 590-610 cm⁻¹)
2. **A1g (discharged)**: ~535 cm⁻¹ (expected range: 530-550 cm⁻¹)  
3. **Eg**: ~476 cm⁻¹ (expected range: 470-490 cm⁻¹)

## Peak Detection Results

Based on analysis of 20 randomly selected spectra:

### A1g (charged) Peak
- **Average center**: 597.9 ± 2.9 cm⁻¹
- **Average height**: 12.67 ± 16.83
- **Average width**: 64.3 ± 7.4 cm⁻¹
- **Average confidence**: 0.860 ± 0.199
- **High confidence detections (>0.8)**: 15/20 (75.0%)

### A1g (discharged) Peak
- **Average center**: 535.9 ± 1.8 cm⁻¹
- **Average height**: 4.88 ± 3.76
- **Average width**: 57.8 ± 3.8 cm⁻¹
- **Average confidence**: 0.668 ± 0.226
- **High confidence detections (>0.8)**: 7/20 (35.0%)

### Eg Peak
- **Average center**: 476.4 ± 2.2 cm⁻¹
- **Average height**: 5.74 ± 4.81
- **Average width**: 47.4 ± 5.0 cm⁻¹
- **Average confidence**: 0.737 ± 0.231
- **High confidence detections (>0.8)**: 9/20 (45.0%)

## Visualization Features

### Individual Peak Detection Plots
- **Top panel**: Processed spectrum (black line) with detected peaks
- **Peak markers**: Vertical dashed lines at peak centers
- **Lorentzian shapes**: Full peak shapes drawn in color-coded lines
- **X-axis range**: Clipped to 200-800 cm⁻¹ for focused view
- **Color coding**: 
  - Red: A1g (charged)
  - Blue: A1g (discharged)
  - Green: Eg

### Confidence Bar Charts
- **Bottom panel**: Bar charts showing detection confidence for each peak
- **Color-coded bars**: Matching the peak colors from the top panel
- **Confidence values**: Displayed on top of each bar
- **Range**: 0-1 (probability of peak existence)

### Summary Plots
- **Confidence distributions**: Box plots showing confidence spread across spectra
- **Average confidence**: Bar charts comparing average confidence by peak type

## Technical Implementation

### Bayesian Peak Detection
- **Model**: Lorentzian line shapes with truncated normal priors
- **Sampling**: MH-within-Gibbs with collapsed updates
- **Iterations**: 6000 MCMC iterations (3000 burn-in, thinning factor 5)
- **Priors**: Based on end_members.csv with configurable parameters

### Preprocessing Pipeline
1. **Despiking**: Median-based spike removal (3×3 kernel, 3×MAD threshold)
2. **Smoothing**: Savitzky-Golay filter (31-point window, 2nd order polynomial)
3. **Baseline Removal**: Asymmetric Least Squares (ALS) correction

## Output Files

### Plots
- `peak_detection_*.png`: Individual spectrum peak detection plots
- `peak_detection_confidence_summary.png`: Summary confidence statistics

### Data
- `peak_detection_analysis_results.csv`: Detailed metrics for each spectrum

## Usage

```bash
# Create peak detection plots for random spectra
python tools/create_peak_detection_plots.py

# Analyze peak detection performance
python tools/summarize_peak_detection_results.py
```

## Key Findings

1. **A1g (charged)**: Most reliably detected peak (75% high confidence)
2. **A1g (discharged)**: Moderate detection reliability (35% high confidence)
3. **Eg**: Good detection reliability (45% high confidence)
4. **Peak centers**: Consistently detected near expected wavenumbers
5. **Confidence variation**: Reflects spectral quality and peak prominence

## Dependencies

- numpy
- matplotlib
- pandas
- scipy (for signal processing)
- pathlib (for file operations)
- Custom Bayesian peak detection modules

## Notes

- All scripts use reproducible random seeds (42) for consistent results
- Plots are saved in high resolution (300 DPI) for publication quality
- The Bayesian model provides uncertainty quantification for each peak
- Preprocessing ensures data quality before peak detection
- Lorentzian peak shapes help visualize the fitted peak models
