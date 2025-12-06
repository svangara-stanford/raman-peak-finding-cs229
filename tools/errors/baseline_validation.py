#!/usr/bin/env python3
"""
Calculate reconstruction error for Bayesian peak detection results.

This script:
1. Reads Raman mapping files and preprocesses them
2. Clips/crops to appropriate windows (400-700 for a1g, 1200-1700 for carbon)
3. Matches each spectrum to its corresponding row in counts/bayesian CSV files
4. Reconstructs spectra using Lorentzian peaks from CSV data
5. Calculates NMSE (Normalized Mean Squared Error) between reconstructed and actual preprocessed spectra
6. Outputs statistics for a1g, carbon, and combined windows
7. Processes 5 equally spaced timesteps (0, 28, 57, 85, 113)
"""

import sys
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt

# Add parent directory to path to import from src/
sys.path.append(str(Path(__file__).parent.parent.parent))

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


def reconstruction_nmse(y: np.ndarray, nu: np.ndarray, peaks: List[Dict], 
                          baseline: Optional[np.ndarray] = None) -> float:
    """
    Calculate NMSE (Normalized Mean Squared Error) between actual and reconstructed spectrum.
    
    NMSE = sum((y_i - y_hat_i)^2) / sum(y_i^2)
    
    IMPORTANT: NMSE is NOT a percentage - it's a ratio that can be > 1.
    - NMSE < 1: Error is smaller than signal magnitude (good reconstruction)
    - NMSE = 1: Error equals signal magnitude
    - NMSE > 1: Error exceeds signal magnitude (poor reconstruction)
    
    For baseline-subtracted spectra, many values are near zero, making sum(y^2) small.
    This can lead to higher NMSE values even for reasonable reconstructions.
    
    Parameters:
    -----------
    y : np.ndarray
        Actual preprocessed spectrum (baseline-subtracted)
    nu : np.ndarray
        Wavenumber values
    peaks : List[Dict]
        List of peak dictionaries with keys: 'mu', 'gamma', 'A'
    baseline : Optional[np.ndarray]
        Baseline array or None (not used since y is already baseline-subtracted)
        
    Returns:
    --------
    float
        Normalized mean squared error (can be > 1)
    """
    y_hat = reconstruct_from_peaks(nu, peaks, baseline=baseline)
    numerator = np.sum((y - y_hat)**2)
    denominator = np.sum(y**2)
    
    if denominator == 0:
        return np.nan
    
    return numerator / denominator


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


def get_data_files(data_dir: Path) -> List[Path]:
    """
    Get list of .txt files to process.
    
    Parameters:
    -----------
    data_dir : Path
        Directory containing data files
        
    Returns:
    --------
    List[Path]
        List of file paths to process
    """
    exclude_files = ["x-scale.txt", "end members.xlsx"]
    files = [f for f in data_dir.glob("*.txt") 
            if f.name not in exclude_files and not f.name.startswith("end_members")]
    return sorted(files)


def plot_spectrum_comparison(processed_spectrum: np.ndarray, reconstructed_spectrum: np.ndarray,
                            wavenumbers: np.ndarray, window_name: str, timestep: str,
                            x: int, y: int, nmse: float, output_dir: Path, spectrum_idx: int,
                            raw_spectrum: Optional[np.ndarray] = None):
    """
    Plot comparison of preprocessed vs reconstructed spectrum.
    
    Parameters:
    -----------
    processed_spectrum : np.ndarray
        Preprocessed (baseline-subtracted) spectrum
    reconstructed_spectrum : np.ndarray
        Reconstructed spectrum from peaks
    wavenumbers : np.ndarray
        Wavenumber values
    window_name : str
        Window name ('a1g' or 'carbon')
    timestep : str
        Timestep identifier
    x : int
        X coordinate
    y : int
        Y coordinate
    nmse : float
        NMSE value for this spectrum
    output_dir : Path
        Directory to save plot
    spectrum_idx : int
        Index of spectrum (for filename)
    raw_spectrum : Optional[np.ndarray]
        Raw spectrum before preprocessing (for diagnostic comparison)
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Plot raw spectrum if provided (for diagnostic)
    if raw_spectrum is not None and len(raw_spectrum) == len(wavenumbers):
        ax.plot(wavenumbers, raw_spectrum, 'g-', label='Raw (before preprocessing)', 
               linewidth=1.0, alpha=0.5, linestyle=':')
    
    ax.plot(wavenumbers, processed_spectrum, 'b-', label='Preprocessed (ground truth)', 
           linewidth=1.5, alpha=0.7)
    ax.plot(wavenumbers, reconstructed_spectrum, 'r--', label='Reconstructed (from peaks)', 
           linewidth=1.5, alpha=0.7)
    
    ax.set_xlabel('Wavenumber (cm⁻¹)', fontsize=12)
    ax.set_ylabel('Intensity', fontsize=12)
    ax.set_title(f'{window_name.upper()} Window - Timestep {timestep}, Position ({x},{y})\nNMSE = {nmse:.4f}', 
                fontsize=13, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Add text box with diagnostic info
    if raw_spectrum is not None and len(raw_spectrum) == len(wavenumbers):
        raw_max = np.max(raw_spectrum)
        proc_max = np.max(processed_spectrum)
        info_text = f"Raw max: {raw_max:.1f}\nProcessed max: {proc_max:.1f}\nReduction: {((raw_max-proc_max)/raw_max*100):.1f}%"
        ax.text(0.02, 0.98, info_text, transform=ax.transAxes, 
               verticalalignment='top', fontsize=9,
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Save plot
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{window_name}_t{timestep}_x{x}_y{y}_idx{spectrum_idx}_nmse{nmse:.2f}.png"
    output_path = output_dir / filename
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return output_path


def process_window(window_name: str, clip_lower: float, clip_upper: float,
                   data_dir: Path, counts_dir: Path, wavenumbers: np.ndarray,
                   logger: logging.Logger, selected_timesteps: List[int], 
                   plot_output_dir: Optional[Path] = None, max_plots: int = 10) -> List[float]:
    """
    Process all spectra for a given window and return NMSE values.
    
    Parameters:
    -----------
    window_name : str
        Window name ('a1g' or 'carbon')
    clip_lower : float
        Lower bound for clipping window
    clip_upper : float
        Upper bound for clipping window
    data_dir : Path
        Directory containing data files
    counts_dir : Path
        Directory containing CSV count files
    wavenumbers : np.ndarray
        Full wavenumber axis
    logger : logging.Logger
        Logger instance
    selected_timesteps : List[int]
        List of timestep numbers to process
    plot_output_dir : Optional[Path]
        Directory to save plots (if None, no plots are saved)
    max_plots : int
        Maximum number of plots to generate (default: 10)
        
    Returns:
    --------
    List[float]
        List of NMSE values for all processed spectra
    """
    nmse_values = []
    plot_count = 0
    data_files = get_data_files(data_dir)
    
    # Determine peak names based on window
    if window_name == "a1g":
        peak_names = ["a1g_c", "a1g_d", "eg"]
    elif window_name == "carbon":
        peak_names = ["d", "g", "u1", "u2", "u3"]
    else:
        raise ValueError(f"Unknown window name: {window_name}")
    
    logger.info(f"Processing {window_name} window ({clip_lower}-{clip_upper} cm⁻¹)")
    logger.info(f"Processing {len(selected_timesteps)} selected timesteps: {selected_timesteps}")
    
    for file_idx, file_path in enumerate(data_files):
        timestep_str = file_path.stem  # e.g., "0" from "0.txt"
        try:
            timestep = int(timestep_str)
        except ValueError:
            logger.warning(f"Could not parse timestep from filename: {file_path.name}")
            continue
        
        # Only process selected timesteps
        if timestep not in selected_timesteps:
            continue
        
        csv_path = counts_dir / f"{timestep_str}.csv"
        
        if not csv_path.exists():
            logger.warning(f"CSV file not found: {csv_path}, skipping timestep {timestep_str}")
            continue
        
        # Load CSV file
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            logger.error(f"Error reading CSV {csv_path}: {e}")
            continue
        
        # Read data file
        try:
            with open(file_path, 'r') as f:
                lines = f.readlines()
        except Exception as e:
            logger.error(f"Error reading data file {file_path}: {e}")
            continue
        
        logger.info(f"Processing timestep {timestep} ({file_idx+1}/{len(data_files)})")
        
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
                
                # Preprocess spectrum using the same logic as peak_detection_demo.py
                # This matches exactly how the peaks in the CSV were generated
                processed_spectrum = preprocess_spectrum(
                    wavenumbers, raw_spectrum_padded,
                    clip_lower=clip_lower, clip_upper=clip_upper
                )
                
                # Get the clipped wavenumber range that matches the processed spectrum
                # (same logic as peak_detection_demo.py line 512-521)
                mask = (wavenumbers >= clip_lower) & (wavenumbers <= clip_upper)
                clipped_wavenumbers = wavenumbers[mask]
                
                # Ensure the processed spectrum and clipped wavenumbers have the same length
                if len(processed_spectrum) != len(clipped_wavenumbers):
                    # Use the shorter length (same as peak_detection_demo.py)
                    min_len = min(len(processed_spectrum), len(clipped_wavenumbers))
                    processed_spectrum = processed_spectrum[:min_len]
                    clipped_wavenumbers = clipped_wavenumbers[:min_len]
                
                # Diagnostic check: verify preprocessing is working
                # Get raw values in the clipped region for comparison
                if len(raw_spectrum_padded) >= len(mask):
                    raw_clipped = raw_spectrum_padded[mask]
                else:
                    # If mask is longer, we need to handle this differently
                    raw_clipped = raw_spectrum_padded[:len(processed_spectrum)] if len(raw_spectrum_padded) >= len(processed_spectrum) else raw_spectrum_padded
                
                raw_max = np.max(raw_clipped) if len(raw_clipped) > 0 else np.max(raw_spectrum_padded)
                raw_mean = np.mean(raw_clipped) if len(raw_clipped) > 0 else np.mean(raw_spectrum_padded)
                processed_max = np.max(processed_spectrum)
                processed_mean = np.mean(processed_spectrum)
                processed_sum_sq = np.sum(processed_spectrum**2)
                
                # Calculate grid coordinates
                x, y = calculate_grid_coordinates(line_index)
                
                # Find corresponding row in CSV
                row_match = df[(df['x'] == x) & (df['y'] == y)]
                if row_match.empty:
                    logger.warning(f"No matching row found for x={x}, y={y} in {csv_path}")
                    continue
                
                row = row_match.iloc[0]
                
                # Extract peaks from CSV row
                peaks = extract_peaks_from_csv_row(row, peak_names)
                
                if not peaks:
                    # Skip if no valid peaks found
                    continue
                
                # Calculate NMSE
                nmse = reconstruction_nmse(processed_spectrum, clipped_wavenumbers, peaks)
                if not np.isnan(nmse):
                    nmse_values.append(nmse)
                    
                    # Reconstruct to see what we're comparing
                    y_hat = reconstruct_from_peaks(clipped_wavenumbers, peaks)
                    
                    # Log diagnostic info for first few spectra to verify preprocessing
                    if len(nmse_values) <= 5:
                        y_hat_max = np.max(y_hat)
                        y_hat_mean = np.mean(y_hat)
                        error_sum_sq = np.sum((processed_spectrum - y_hat)**2)
                        
                        logger.info(f"Diagnostic - Spectrum {len(nmse_values)}:")
                        logger.info(f"  Raw (clipped region) - max: {raw_max:.2f}, mean: {raw_mean:.2f}")
                        logger.info(f"  Processed - max: {processed_max:.2f}, mean: {processed_mean:.2f}")
                        logger.info(f"  Preprocessing reduction: {((raw_max - processed_max) / raw_max * 100):.1f}% (max), {((raw_mean - processed_mean) / raw_mean * 100):.1f}% (mean)")
                        logger.info(f"  Processed sum(y^2): {processed_sum_sq:.2f}")
                        logger.info(f"  Reconstructed max: {y_hat_max:.2f}, mean: {y_hat_mean:.2f}")
                        logger.info(f"  Error sum((y-y_hat)^2): {error_sum_sq:.2f}")
                        logger.info(f"  NMSE: {nmse:.6f}")
                        logger.info(f"  Num peaks: {len(peaks)}")
                        if len(peaks) > 0:
                            peak_centers = [f"{p['mu']:.1f}" for p in peaks]
                            logger.info(f"  Peak centers: {peak_centers}")
                        logger.info("")
                    
                    # Create plots for first few spectra
                    if plot_output_dir is not None and plot_count < max_plots:
                        # Get raw spectrum in clipped region for plotting
                        raw_for_plot = raw_clipped if len(raw_clipped) == len(clipped_wavenumbers) else None
                        plot_path = plot_spectrum_comparison(
                            processed_spectrum, y_hat, clipped_wavenumbers,
                            window_name, timestep_str, x, y, nmse,
                            plot_output_dir, len(nmse_values),
                            raw_spectrum=raw_for_plot
                        )
                        plot_count += 1
                        if plot_count == 1:
                            logger.info(f"  Saving plots to {plot_output_dir}")
                        logger.info(f"  Saved plot: {plot_path.name}")
                
            except Exception as e:
                logger.warning(f"Error processing line {line_index} in {file_path.name}: {e}")
                continue
    
    return nmse_values


def main():
    """Main function."""
    logger = setup_logging()
    
    # Define paths
    data_dir = Path("data")
    counts_a1g_dir = Path("counts/bayesian/a1g")
    counts_carbon_dir = Path("counts/bayesian/carbon")
    
    # Check if directories exist
    if not data_dir.exists():
        logger.error(f"Data directory {data_dir} not found")
        return 1
    
    if not counts_a1g_dir.exists():
        logger.error(f"A1g counts directory {counts_a1g_dir} not found")
        return 1
    
    if not counts_carbon_dir.exists():
        logger.error(f"Carbon counts directory {counts_carbon_dir} not found")
        return 1
    
    # Load wavenumber axis
    try:
        wavenumbers = load_wavenumbers(data_dir)
    except Exception as e:
        logger.error(f"Failed to load wavenumber axis: {e}")
        return 1
    
    logger.info("="*60)
    logger.info("Starting baseline validation")
    logger.info("="*60)
    
    # Select 5 equally spaced timesteps from 0-113
    # 113/4 = 28.25, so we'll use: 0, 28, 57, 85, 113
    selected_timesteps = [0, 28, 57, 85, 113]
    logger.info(f"Selected timesteps: {selected_timesteps}")
    
    # Create output directory for plots
    plot_output_dir = Path("tools/errors/validation_plots")
    plot_output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Plot output directory: {plot_output_dir.absolute()}")
    
    # Process A1g window (400-700)
    logger.info("\n" + "="*60)
    logger.info("Processing A1g window (400-700 cm⁻¹)")
    logger.info("="*60)
    nmse_a1g = process_window("a1g", 400.0, 700.0, data_dir, counts_a1g_dir, 
                             wavenumbers, logger, selected_timesteps,
                             plot_output_dir=plot_output_dir, max_plots=10)
    
    # Process Carbon window (1200-1700)
    logger.info("\n" + "="*60)
    logger.info("Processing Carbon window (1200-1700 cm⁻¹)")
    logger.info("="*60)
    nmse_carbon = process_window("carbon", 1200.0, 1700.0, data_dir, counts_carbon_dir,
                                wavenumbers, logger, selected_timesteps,
                                plot_output_dir=plot_output_dir, max_plots=10)
    
    # Calculate statistics
    logger.info("\n" + "="*60)
    logger.info("RESULTS")
    logger.info("="*60)
    
    if nmse_a1g:
        mean_nmse_a1g = np.mean(nmse_a1g)
        std_nmse_a1g = np.std(nmse_a1g)
        logger.info(f"\nA1g Window (400-700 cm⁻¹):")
        logger.info(f"  Number of spectra: {len(nmse_a1g)}")
        logger.info(f"  Mean NMSE: {mean_nmse_a1g:.6f}")
        logger.info(f"  Std Dev NMSE: {std_nmse_a1g:.6f}")
    else:
        logger.warning("No A1g spectra processed")
        mean_nmse_a1g = None
        std_nmse_a1g = None
    
    if nmse_carbon:
        mean_nmse_carbon = np.mean(nmse_carbon)
        std_nmse_carbon = np.std(nmse_carbon)
        logger.info(f"\nCarbon Window (1200-1700 cm⁻¹):")
        logger.info(f"  Number of spectra: {len(nmse_carbon)}")
        logger.info(f"  Mean NMSE: {mean_nmse_carbon:.6f}")
        logger.info(f"  Std Dev NMSE: {std_nmse_carbon:.6f}")
    else:
        logger.warning("No Carbon spectra processed")
        mean_nmse_carbon = None
        std_nmse_carbon = None
    
    # Combined statistics
    nmse_combined = nmse_a1g + nmse_carbon
    if nmse_combined:
        mean_nmse_combined = np.mean(nmse_combined)
        std_nmse_combined = np.std(nmse_combined)
        logger.info(f"\nCombined (A1g + Carbon):")
        logger.info(f"  Number of spectra: {len(nmse_combined)}")
        logger.info(f"  Mean NMSE: {mean_nmse_combined:.6f}")
        logger.info(f"  Std Dev NMSE: {std_nmse_combined:.6f}")
    else:
        logger.warning("No spectra processed")
    
    logger.info("\n" + "="*60)
    logger.info("Validation complete")
    logger.info("="*60)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

