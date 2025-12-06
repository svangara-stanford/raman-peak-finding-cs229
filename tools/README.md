# Tools Directory

This directory contains utility scripts for processing Raman spectroscopy data.

## generate_counts.py

A script that processes Raman mapping timestep files and generates CSV files with integrated peak areas for each spectrum.

### Features

- **Bayesian Peak Fitting**: Uses the existing Bayesian peak detection system to fit three target peaks:
  - A1g (charged): ~595 cm⁻¹
  - A1g (discharged): ~535 cm⁻¹  
  - Eg: ~476 cm⁻¹
- **Grid Mapping**: Automatically maps spectrum line indices to 2D grid coordinates (x, y)
- **Peak Area Integration**: Calculates integrated areas of fitted peak components using numerical integration
- **Robust Parsing**: Handles both space- and comma-separated data files
- **Progress Tracking**: Shows progress bars for long processing runs
- **Error Handling**: Continues processing even if individual spectra fail

### Usage

#### Basic Usage

```bash
# Process all files in data/ and save to counts/
python tools/generate_counts.py

# Specify custom directories
python tools/generate_counts.py --data-dir /path/to/data --counts-dir /path/to/output
```

#### Testing and Development

```bash
# Dry run - check everything without writing files
python tools/generate_counts.py --dry-run

# Process only first 5 files for testing
python tools/generate_counts.py --max-files 5

# Use fast mode for quicker processing (less accurate but faster)
python tools/generate_counts.py --fast-mode

# Verbose logging
python tools/generate_counts.py --log-level DEBUG
```

#### Command Line Options

- `--data-dir`: Input directory containing mapping files (default: `data/`)
- `--counts-dir`: Output directory for CSV files (default: `counts/`)
- `--dry-run`: Perform all checks/fits but don't write CSV files
- `--max-files`: Maximum number of files to process (useful for testing)
- `--fast-mode`: Use reduced MCMC parameters for faster processing
- `--log-level`: Logging level (DEBUG, INFO, WARNING, ERROR)

### Input Data Format

- **Wavenumbers**: `data/x-scale.txt` - 1024 wavenumber values
- **Mapping Files**: `data/{t}.txt` - Each file contains N lines, one per spectrum
- **Grid Structure**: Assumes square grid with `side = sqrt(N)` points
- **Coordinate Mapping**: 
  - `x = i % side` (0-based)
  - `y = i // side` (0-based)

### Output Format

Each output CSV file contains:
- **Header**: `x,y,a1g_c,a1g_d,eg`
- **Rows**: One per spectrum with:
  - `x, y`: Integer grid coordinates
  - `a1g_c`: Integrated area of A1g (charged) peak
  - `a1g_d`: Integrated area of A1g (discharged) peak  
  - `eg`: Integrated area of Eg peak

### Performance Notes

- **Standard Mode**: Full MCMC sampling (6000 iterations, 3000 burn-in)
- **Fast Mode**: Reduced sampling (1000 iterations, 500 burn-in)
- **Processing Time**: ~5 minutes per file (900 spectra) in fast mode
- **Memory Usage**: Moderate - loads one file at a time

### Dependencies

- `numpy`: Numerical operations and array handling
- `pandas`: Data manipulation and CSV output
- `scipy`: Numerical integration (`np.trapz`)
- `tqdm`: Progress bars (optional, falls back gracefully)
- Custom modules: `src.peak_detection_bayes`, `src.bayes_peak.lineshapes`

### Example Output

```csv
x,y,a1g_c,a1g_d,eg
0,0,534.33,672.53,696.56
1,0,539.11,697.90,700.20
2,0,608.92,548.04,698.97
...
29,29,1249.68,1494.75,867.90
```

### Error Handling

- **Failed Fits**: Sets peak areas to 0.0 and continues
- **Invalid Spectra**: Logs warnings and skips problematic lines
- **File Errors**: Logs errors and continues with next file
- **Grid Mismatches**: Warns if spectrum count isn't a perfect square

### Testing

Run the unit tests to verify functionality:

```bash
python tests/test_generate_counts.py
```

Tests cover:
- Spectrum line parsing
- Peak area calculation
- Grid coordinate mapping
- CSV output format
