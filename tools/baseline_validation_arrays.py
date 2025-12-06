#!/usr/bin/env python3
"""
Array-parallel baseline validation for a single timestep.

This script processes a single timestep (one data .txt file and its corresponding CSVs)
and calculates reconstruction error for Bayesian peak detection results.

Designed for use with SLURM array jobs where each task processes one timestep.
"""

import sys
import os
import argparse
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional

# Add parent directory to path to import from src/
sys.path.append(str(Path(__file__).parent.parent))

from src.preprocessing import preprocess_spectrum


def setup_logging():
    """Set up logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)


def load_wavenumbers(data_dir: Path) -> np.ndarray:
    """
    Load wavenumber axis from x-scale.txt.
    
    Parameters:
    -----------
    data_dir : Path
        Directory containing x-scale.txt
        
    Returns:
    --------
    np.ndarray
        Wavenumber values
    """
    x_scale_path = data_dir / "x-scale.txt"
    if not x_scale_path.exists():
        raise FileNotFoundError(f"x-scale.txt not found in {data_dir}")
    
    wavenumbers = np.loadtxt(x_scale_path)
    logging.info(f"Loaded wavenumber axis: {len(wavenumbers)} points, "
                f"range {wavenumbers.min():.1f} - {wavenumbers.max():.1f} cm⁻¹")
    return wavenumbers


def parse_spectrum_line(line: str) -> np.ndarray:
    """
    Parse a line from a data file into a spectrum array.
    
    Parameters:
    -----------
    line : str
        Line from data file containing spectrum data
        
    Returns:
    --------
    np.ndarray
        Spectrum intensity values
    """
    # Remove any leading/trailing whitespace and split
    line = line.strip()
    
    # Handle different delimiter formats
    if ',' in line:
        values = [float(x.strip()) for x in line.split(',') if x.strip()]
    else:
        values = [float(x) for x in line.split() if x.strip()]
    
    return np.array(values)


def calculate_grid_coordinates(line_index: int, grid_size: int = 30) -> Tuple[int, int]:
    """
    Calculate x, y coordinates from line index in a 2D grid.
    
    Parameters:
    -----------
    line_index : int
        Line index (0-based)
    grid_size : int
        Size of the grid (default: 30 for 30x30)
        
    Returns:
    --------
    Tuple[int, int]
        (x, y) coordinates
    """
    x = line_index % grid_size
    y = line_index // grid_size
    return x, y


def lorentzian(nu: np.ndarray, mu: float, gamma: float) -> np.ndarray:
    """
    Calculate Lorentzian peak shape.
    
    Parameters:
    -----------
    nu : np.ndarray
        Wavenumber values
    mu : float
        Peak center
    gamma : float
        Half-width at half maximum (HWHM)
        
    Returns:
    --------
    np.ndarray
        Lorentzian values
    """
    return 1.0 / (1.0 + ((nu - mu) / gamma)**2)


def reconstruct_from_peaks(nu: np.ndarray, peaks: List[Dict], baseline: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Reconstruct spectrum from peak characteristics using Lorentzians.
    
    Parameters:
    -----------
    nu : np.ndarray
        1D array of wavenumbers
    peaks : List[Dict]
        List of peak dictionaries with keys: 'mu', 'gamma', 'A'
        e.g. [{'mu': 546.2, 'gamma': 30.0, 'A': 4.2}, ...]
    baseline : Optional[np.ndarray]
        1D array same shape as nu, or None if already baseline-subtracted
        
    Returns:
    --------
    np.ndarray
        Reconstructed spectrum
    """
    y_hat = np.zeros_like(nu, dtype=float)
    for p in peaks:
        mu = p["mu"]
        gamma = p["gamma"]
        A = p["A"]
        y_hat += A * lorentzian(nu, mu, gamma)
    
    if baseline is not None:
        y_hat += baseline
    
    return y_hat


def reconstruction_mse(y: np.ndarray, nu: np.ndarray, peaks: List[Dict], 
                        baseline: Optional[np.ndarray] = None) -> float:
    """
    Calculate MSE between actual and reconstructed spectrum.
    
    Parameters:
    -----------
    y : np.ndarray
        Actual preprocessed spectrum
    nu : np.ndarray
        Wavenumber values
    peaks : List[Dict]
        List of peak dictionaries with keys: 'mu', 'gamma', 'A'
    baseline : Optional[np.ndarray]
        Baseline array or None
        
    Returns:
    --------
    float
        Mean squared error
    """
    y_hat = reconstruct_from_peaks(nu, peaks, baseline=baseline)
    return np.mean((y - y_hat)**2)


def extract_peaks_from_csv_row(row: pd.Series, peak_names: List[str]) -> List[Dict]:
    """
    Extract peak characteristics from a CSV row.
    
    Parameters:
    -----------
    row : pd.Series
        CSV row with peak information
    peak_names : List[str]
        List of peak names (e.g., ['a1g_c', 'a1g_d', 'eg'] or ['d', 'g', 'u1', 'u2', 'u3'])
        
    Returns:
    --------
    List[Dict]
        List of peak dictionaries with 'mu', 'gamma', 'A' keys
    """
    peaks = []
    for peak_name in peak_names:
        # Column names have spaces: "{peak_name} center", "{peak_name} height", etc.
        center_col = f"{peak_name} center"
        height_col = f"{peak_name} height"
        width_col = f"{peak_name} width"
        confidence_col = f"{peak_name} confidence"
        
        # Get values from row (default to 0.0 if column doesn't exist)
        try:
            if center_col not in row.index:
                continue
            mu = float(row[center_col])
            A = float(row[height_col])
            fwhm = float(row[width_col])
            confidence = float(row[confidence_col])
        except (KeyError, ValueError):
            # Skip this peak if columns are missing or values can't be converted
            continue
        
        # Only include peaks with non-zero values and reasonable confidence
        if mu > 0 and A > 0 and fwhm > 0 and confidence > 0.1:
            # Convert FWHM to gamma (half-width at half maximum)
            # For Lorentzian: FWHM = 2 * gamma, so gamma = FWHM / 2
            gamma = fwhm / 2.0
            peaks.append({
                "mu": float(mu),
                "gamma": float(gamma),
                "A": float(A)
            })
    
    return peaks


def process_window_for_file(
    window_name: str,
    clip_lower: float,
    clip_upper: float,
    data_file: Path,
    counts_csv: Path,
    wavenumbers: np.ndarray,
    logger: logging.Logger,
) -> List[float]:
    """
    Process all spectra for a given window and single timestep file, and return MSE values.
    
    Parameters:
    -----------
    window_name : str
        Window name ('a1g' or 'carbon')
    clip_lower : float
        Lower bound for clipping window
    clip_upper : float
        Upper bound for clipping window
    data_file : Path
        Path to single data file (.txt)
    counts_csv : Path
        Path to corresponding CSV file with peak counts
    wavenumbers : np.ndarray
        Full wavenumber axis
    logger : logging.Logger
        Logger instance
        
    Returns:
    --------
    List[float]
        List of MSE values for all processed spectra in this file
    """
    mse_values = []
    
    # Determine peak names based on window
    if window_name == "a1g":
        peak_names = ["a1g_c", "a1g_d", "eg"]
    elif window_name == "carbon":
        peak_names = ["d", "g", "u1", "u2", "u3"]
    else:
        raise ValueError(f"Unknown window name: {window_name}")
    
    # Load CSV file
    try:
        df = pd.read_csv(counts_csv)
    except Exception as e:
        logger.error(f"Error reading CSV {counts_csv}: {e}")
        return mse_values
    
    # Read data file
    try:
        with open(data_file, 'r') as f:
            lines = f.readlines()
    except Exception as e:
        logger.error(f"Error reading data file {data_file}: {e}")
        return mse_values
    
    logger.info(f"Processing {window_name} window ({clip_lower}-{clip_upper} cm⁻¹) for {data_file.name}")
    logger.info(f"Found {len(lines)} spectra in data file")
    
    # Process each spectrum
    for line_index, line in enumerate(lines):
        try:
            # Parse spectrum
            raw_spectrum = parse_spectrum_line(line)
            
            # Ensure spectrum matches wavenumber axis length
            if len(raw_spectrum) < len(wavenumbers):
                raw_spectrum_padded = np.zeros(len(wavenumbers))
                raw_spectrum_padded[:len(raw_spectrum)] = raw_spectrum
            elif len(raw_spectrum) > len(wavenumbers):
                raw_spectrum_padded = raw_spectrum[:len(wavenumbers)]
            else:
                raw_spectrum_padded = raw_spectrum
            
            # Preprocess spectrum
            processed_spectrum = preprocess_spectrum(
                wavenumbers, raw_spectrum_padded,
                clip_lower=clip_lower, clip_upper=clip_upper
            )
            
            # Get clipped wavenumber range
            mask = (wavenumbers >= clip_lower) & (wavenumbers <= clip_upper)
            clipped_wavenumbers = wavenumbers[mask]
            
            # Ensure lengths match
            if len(processed_spectrum) != len(clipped_wavenumbers):
                min_len = min(len(processed_spectrum), len(clipped_wavenumbers))
                processed_spectrum = processed_spectrum[:min_len]
                clipped_wavenumbers = clipped_wavenumbers[:min_len]
            
            # Calculate grid coordinates
            x, y = calculate_grid_coordinates(line_index)
            
            # Find corresponding row in CSV
            row_match = df[(df['x'] == x) & (df['y'] == y)]
            if row_match.empty:
                logger.warning(f"No matching row found for x={x}, y={y} in {counts_csv}")
                continue
            
            row = row_match.iloc[0]
            
            # Extract peaks from CSV row
            peaks = extract_peaks_from_csv_row(row, peak_names)
            
            if not peaks:
                # Skip if no valid peaks found
                continue
            
            # Calculate MSE
            mse = reconstruction_mse(processed_spectrum, clipped_wavenumbers, peaks)
            mse_values.append(mse)
            
        except Exception as e:
            logger.warning(f"Error processing line {line_index} in {data_file.name}: {e}")
            continue
    
    return mse_values


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Array-parallel baseline validation for a single timestep."
    )
    parser.add_argument(
        "--timestep",
        type=str,
        default=None,
        help="Timestep/file stem to process (e.g., '0' for 0.txt and 0.csv). "
             "If not provided, falls back to SLURM_ARRAY_TASK_ID."
    )
    return parser.parse_args()


def main():
    """Main function."""
    logger = setup_logging()
    
    # Parse arguments
    args = parse_args()
    
    # Determine timestep
    timestep = args.timestep
    if timestep is None:
        timestep = os.environ.get("SLURM_ARRAY_TASK_ID")
    
    if timestep is None:
        logger.error("No timestep provided. Use --timestep or set SLURM_ARRAY_TASK_ID environment variable.")
        return 1
    
    logger.info("="*60)
    logger.info(f"Processing timestep: {timestep}")
    logger.info("="*60)
    
    # Define paths
    data_dir = Path("data")
    counts_a1g_dir = Path("counts/bayesian/a1g")
    counts_carbon_dir = Path("counts/bayesian/carbon")
    
    # Define file paths for this timestep
    data_file = data_dir / f"{timestep}.txt"
    csv_a1g = counts_a1g_dir / f"{timestep}.csv"
    csv_carbon = counts_carbon_dir / f"{timestep}.csv"
    
    # Check if files exist
    if not data_file.exists():
        logger.error(f"Data file not found: {data_file}")
        return 1
    
    if not csv_a1g.exists():
        logger.error(f"A1g CSV file not found: {csv_a1g}")
        return 1
    
    if not csv_carbon.exists():
        logger.error(f"Carbon CSV file not found: {csv_carbon}")
        return 1
    
    # Load wavenumber axis
    try:
        wavenumbers = load_wavenumbers(data_dir)
    except Exception as e:
        logger.error(f"Failed to load wavenumber axis: {e}")
        return 1
    
    # Process A1g window (200-800)
    logger.info("\nProcessing A1g window (200-800 cm⁻¹)")
    mse_a1g = process_window_for_file(
        "a1g", 200.0, 800.0,
        data_file, csv_a1g,
        wavenumbers, logger
    )
    
    # Process Carbon window (800-2000)
    logger.info("\nProcessing Carbon window (800-2000 cm⁻¹)")
    mse_carbon = process_window_for_file(
        "carbon", 800.0, 2000.0,
        data_file, csv_carbon,
        wavenumbers, logger
    )
    
    # Calculate statistics
    mean_a1g = np.mean(mse_a1g) if mse_a1g else None
    std_a1g = np.std(mse_a1g) if mse_a1g else None
    
    mean_carbon = np.mean(mse_carbon) if mse_carbon else None
    std_carbon = np.std(mse_carbon) if mse_carbon else None
    
    mse_combined = mse_a1g + mse_carbon
    mean_combined = np.mean(mse_combined) if mse_combined else None
    std_combined = np.std(mse_combined) if mse_combined else None
    
    # Log summary
    logger.info("\n" + "="*60)
    logger.info("RESULTS")
    logger.info("="*60)
    
    if mse_a1g:
        logger.info(f"\nA1g Window (200-800 cm⁻¹):")
        logger.info(f"  Number of spectra: {len(mse_a1g)}")
        logger.info(f"  Mean MSE: {mean_a1g:.6f}")
        logger.info(f"  Std Dev: {std_a1g:.6f}")
    else:
        logger.warning("No A1g spectra processed")
    
    if mse_carbon:
        logger.info(f"\nCarbon Window (800-2000 cm⁻¹):")
        logger.info(f"  Number of spectra: {len(mse_carbon)}")
        logger.info(f"  Mean MSE: {mean_carbon:.6f}")
        logger.info(f"  Std Dev: {std_carbon:.6f}")
    else:
        logger.warning("No Carbon spectra processed")
    
    if mse_combined:
        logger.info(f"\nCombined (A1g + Carbon):")
        logger.info(f"  Number of spectra: {len(mse_combined)}")
        logger.info(f"  Mean MSE: {mean_combined:.6f}")
        logger.info(f"  Std Dev: {std_combined:.6f}")
    else:
        logger.warning("No spectra processed")
    
    # Write per-timestep CSV output
    output_dir = Path("validation_outputs/baseline")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = output_dir / f"baseline_mse_{timestep}.csv"
    
    rows = []
    
    if mse_a1g:
        rows.append({
            "timestep": timestep,
            "window": "a1g",
            "num_spectra": len(mse_a1g),
            "mean_mse": mean_a1g,
            "std_mse": std_a1g,
        })
    
    if mse_carbon:
        rows.append({
            "timestep": timestep,
            "window": "carbon",
            "num_spectra": len(mse_carbon),
            "mean_mse": mean_carbon,
            "std_mse": std_carbon,
        })
    
    if mse_combined:
        rows.append({
            "timestep": timestep,
            "window": "combined",
            "num_spectra": len(mse_combined),
            "mean_mse": mean_combined,
            "std_mse": std_combined,
        })
    
    if rows:
        df_out = pd.DataFrame(rows)
        df_out.to_csv(output_path, index=False)
        logger.info(f"\nWrote per-timestep stats to {output_path}")
    else:
        logger.warning("No spectra processed for this timestep; no CSV written.")
    
    logger.info("\n" + "="*60)
    logger.info("Validation complete")
    logger.info("="*60)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

