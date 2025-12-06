#!/usr/bin/env python3
"""
Generate counts from Raman spectroscopy data files.

This script processes .txt files from the data/ directory, runs them through
the preprocessing and Bayesian peak detection pipeline, and generates CSV files
with peak information in the counts/ directory.

Usage:
    python tools/generate_counts.py [file1.txt] [file2.txt] ...
    
If no files are specified, processes all .txt files in the data/ directory.
"""

import sys
import argparse
import time
import logging
import json
from pathlib import Path
import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple

# Add parent directory to path to import from src/
sys.path.append(str(Path(__file__).parent.parent))

from src.preprocessing import preprocess_spectrum
from src.peak_detection_bayes import detect_peaks
from src.bayes_peak.structs import Peak
from src.cli_args import add_priors_arg, add_clip_args, resolve_priors_path, parse_clip_window
from src.priors_io import load_end_members_csv, priors_rows_to_windows


def setup_logging():
    """Set up logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('counts_processing.log'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)


def get_data_files(data_dir: Path, specific_files: Optional[List[str]] = None) -> List[Path]:
    """
    Get list of .txt files to process.
    
    Parameters:
    -----------
    data_dir : Path
        Directory containing data files
    specific_files : List[str], optional
        List of specific filenames to process. If None, process all .txt files.
        
    Returns:
    --------
    List[Path]
        List of file paths to process
    """
    if specific_files:
        # Process only specified files
        files = []
        for filename in specific_files:
            file_path = data_dir / filename
            if file_path.exists():
                files.append(file_path)
            else:
                logging.warning(f"File {filename} not found in {data_dir}")
        return files
    else:
        # Process all .txt files, excluding x-scale.txt and other non-data files
        exclude_files = ["x-scale.txt", "end members.xlsx"]
        # Also exclude any end_members CSV files
        files = [f for f in data_dir.glob("*.txt") 
                if f.name not in exclude_files and not f.name.startswith("end_members")]
        return sorted(files)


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


def match_peaks_to_targets(peaks: List[Peak], windows_dict: Dict) -> Dict[str, Optional[Peak]]:
    """
    Match detected peaks to target peaks based on their positions.
    
    Now supports N peaks dynamically from priors configuration.
    
    Parameters:
    -----------
    peaks : List[Peak]
        List of detected peaks
    windows_dict : Dict
        Dictionary mapping peak names to their PeakWindow objects
        
    Returns:
    --------
    Dict[str, Optional[Peak]]
        Dictionary with matched peaks for each target
    """
    # Build expected windows from the windows_dict
    peak_windows = {}
    for peak_name, window in windows_dict.items():
        peak_windows[peak_name] = (window.mu_min, window.mu_max)
    
    # Initialize matched peaks
    matched_peaks = {name: None for name in peak_windows.keys()}
    
    # Keep track of which peak indices have been assigned
    assigned_peak_indices = set()
    
    # First pass: assign peaks that fall within their expected windows
    for peak_name, (window_min, window_max) in peak_windows.items():
        best_peak = None
        best_peak_index = None
        
        for i, peak in enumerate(peaks):
            # Check if peak exists with sufficient confidence and hasn't been assigned yet
            if peak.confidence > 0.1 and i not in assigned_peak_indices:
                # Check if this peak falls within the expected window for this peak type
                if window_min <= peak.center <= window_max:
                    # This peak is in the right window - assign it
                    best_peak = peak
                    best_peak_index = i
                    break
        
        # Assign the peak if found
        if best_peak is not None:
            matched_peaks[peak_name] = best_peak
            assigned_peak_indices.add(best_peak_index)
    
    # Second pass: assign any remaining unassigned peaks to the closest available window
    for i, peak in enumerate(peaks):
        if i not in assigned_peak_indices and peak.confidence > 0.1:
            # Find the closest window for this peak
            closest_peak_name = None
            min_distance = float('inf')
            
            for peak_name, (window_min, window_max) in peak_windows.items():
                if matched_peaks[peak_name] is None:  # Only consider unassigned windows
                    # Calculate distance to window center
                    window_center = (window_min + window_max) / 2
                    distance = abs(peak.center - window_center)
                    if distance < min_distance:
                        min_distance = distance
                        closest_peak_name = peak_name
            
            # Assign to the closest available window
            if closest_peak_name is not None:
                matched_peaks[closest_peak_name] = peak
                assigned_peak_indices.add(i)
    
    return matched_peaks


def process_spectrum(wavenumbers: np.ndarray, raw_spectrum: np.ndarray, 
                    logger: logging.Logger, clip_lower: float, clip_upper: float,
                    windows_dict: Dict, use_two_stage: bool = False,
                    fast_screening_thresholds: dict = None) -> Tuple[Dict[str, Optional[Peak]], bool]:
    """
    Process a single spectrum through preprocessing and peak detection.
    
    Parameters:
    -----------
    wavenumbers : np.ndarray
        Wavenumber axis
    raw_spectrum : np.ndarray
        Raw intensity values
    logger : logging.Logger
        Logger instance for error reporting
    clip_lower : float
        Lower bound for clipping window
    clip_upper : float
        Upper bound for clipping window
    windows_dict : Dict
        Dictionary mapping peak names to PeakWindow objects
    use_two_stage : bool
        Whether to use two-stage detection for speedup
    fast_screening_thresholds : dict
        Custom thresholds for fast screening
        
    Returns:
    --------
    Tuple[Dict[str, Optional[Peak]], bool]
        Matched peaks and success flag
    """
    try:
        # Step 1: Apply preprocessing with configurable clipping
        processed_spectrum = preprocess_spectrum(wavenumbers, raw_spectrum,
                                                clip_lower=clip_lower, clip_upper=clip_upper)
        
        # Get the clipped wavenumber range that matches the processed spectrum
        mask = (wavenumbers >= clip_lower) & (wavenumbers <= clip_upper)
        clipped_wavenumbers = wavenumbers[mask]
        
        # Ensure the processed spectrum and clipped wavenumbers have the same length
        if len(processed_spectrum) != len(clipped_wavenumbers):
            logger.warning(f"Length mismatch - processed: {len(processed_spectrum)}, "
                         f"clipped wavenumbers: {len(clipped_wavenumbers)}")
            # Use the shorter length
            min_len = min(len(processed_spectrum), len(clipped_wavenumbers))
            processed_spectrum = processed_spectrum[:min_len]
            clipped_wavenumbers = clipped_wavenumbers[:min_len]
        
        # Step 2: Run Bayesian peak detection
        # Using fast_mode=True with optimized MCMC parameters:
        # - n_iter: 500 (reduced from 1000 for 2x speedup)
        # - burn_in: 200 (reduced from 500 for 2x speedup)
        # - thin: 5 (unchanged)
        # - Early stopping: Enabled for additional 1.5-2x speedup on convergence
        # - Two-stage detection: Optional for additional 3-5x speedup
        detection_kwargs = {
            'fast_mode': True,
            'return_model_fit': True,
            'use_two_stage': use_two_stage
        }
        
        if fast_screening_thresholds:
            detection_kwargs['fast_screening_thresholds'] = fast_screening_thresholds
        
        # Pass windows to detect_peaks
        detection_kwargs['windows'] = windows_dict
        
        peaks, model_fit, individual_peaks = detect_peaks(
            clipped_wavenumbers, processed_spectrum, **detection_kwargs
        )
        
        # Step 3: Match peaks to targets
        matched_peaks = match_peaks_to_targets(peaks, windows_dict)
        
        return matched_peaks, True
        
    except Exception as e:
        logger.error(f"Error processing spectrum: {e}")
        # Return empty dict for all peaks in windows_dict
        return {name: None for name in windows_dict.keys()}, False


def create_csv_row(x: int, y: int, matched_peaks: Dict[str, Optional[Peak]], peak_names: List[str]) -> List:
    """
    Create a CSV row with peak information.
    
    Now supports N peaks dynamically.
    
    Parameters:
    -----------
    x : int
        X coordinate
    y : int
        Y coordinate
    matched_peaks : Dict[str, Optional[Peak]]
        Dictionary of matched peaks
    peak_names : List[str]
        Ordered list of peak names
        
    Returns:
    --------
    List
        CSV row with peak information
    """
    row = [x, y]
    
    # Add peak information for each target in order
    for peak_name in peak_names:
        peak = matched_peaks.get(peak_name)
        if peak is not None:
            row.extend([peak.center, peak.height, peak.width, peak.confidence])
        else:
            # Fill with zeros if peak not detected
            row.extend([0.0, 0.0, 0.0, 0.0])
    
    return row


def process_data_file(file_path: Path, wavenumbers: np.ndarray, 
                     output_dir: Path, logger: logging.Logger,
                     clip_lower: float, clip_upper: float, windows_dict: Dict,
                     peak_names: List[str], write_interval: Optional[int] = None,
                     args: argparse.Namespace = None,
                     fast_screening_thresholds: dict = None) -> bool:
    """
    Process a single data file and generate corresponding CSV.
    
    Parameters:
    -----------
    file_path : Path
        Path to the data file
    wavenumbers : np.ndarray
        Wavenumber axis
    output_dir : Path
        Output directory for CSV files
    logger : logging.Logger
        Logger instance
    write_interval : Optional[int]
        Write partial results every N lines (None = write only at end)
        
    Returns:
    --------
    bool
        True if successful, False otherwise
    """
    start_time = time.time()
    logger.info(f"Starting analysis of {file_path.name}")
    
    # Create output CSV file
    csv_filename = file_path.stem + ".csv"
    csv_path = output_dir / csv_filename
    
    # Prepare CSV headers dynamically for N peaks
    headers = ['x', 'y']
    for peak_name in peak_names:
        headers.extend([
            f'{peak_name} center',
            f'{peak_name} height',
            f'{peak_name} width',
            f'{peak_name} confidence'
        ])
    
    # Read and process the data file
    try:
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        total_lines = len(lines)
        logger.info(f"File has {total_lines} lines (expecting 900 for 30x30 grid)")
        
        if total_lines != 900:
            logger.warning(f"Expected 900 lines for 30x30 grid, got {total_lines}")
        
        # Process each line
        rows = []
        successful_spectra = 0
        failed_spectra = 0
        
        for line_index, line in enumerate(lines):
            # Progress reporting every 100 lines
            if (line_index + 1) % 100 == 0:
                elapsed = time.time() - start_time
                logger.info(f"Processed {line_index + 1}/{total_lines} lines "
                          f"({elapsed:.1f}s elapsed)")
            
            try:
                # Parse the spectrum line
                raw_spectrum = parse_spectrum_line(line)
                
                # Ensure spectrum matches the wavenumber axis length
                if len(raw_spectrum) < len(wavenumbers):
                    # Pad with zeros if too short
                    raw_spectrum_padded = np.zeros(len(wavenumbers))
                    raw_spectrum_padded[:len(raw_spectrum)] = raw_spectrum
                elif len(raw_spectrum) > len(wavenumbers):
                    # Truncate if too long
                    raw_spectrum_padded = raw_spectrum[:len(wavenumbers)]
                else:
                    raw_spectrum_padded = raw_spectrum
                
                # Process the spectrum
                matched_peaks, success = process_spectrum(
                    wavenumbers, raw_spectrum_padded, logger,
                    clip_lower, clip_upper, windows_dict,
                    use_two_stage=args.two_stage,
                    fast_screening_thresholds=fast_screening_thresholds
                )
                
                if success:
                    successful_spectra += 1
                else:
                    failed_spectra += 1
                
                # Calculate grid coordinates
                x, y = calculate_grid_coordinates(line_index)
                
                # Create CSV row
                row = create_csv_row(x, y, matched_peaks, peak_names)
                rows.append(row)
                
            except Exception as e:
                logger.error(f"Error processing line {line_index}: {e}")
                failed_spectra += 1
                
                # Create a row with zeros for failed spectra
                x, y = calculate_grid_coordinates(line_index)
                row = create_csv_row(x, y, {name: None for name in peak_names}, peak_names)
                rows.append(row)
            
            # Write partial results every N lines for progress monitoring (if enabled)
            if write_interval and (line_index + 1) % write_interval == 0:
                partial_df = pd.DataFrame(rows, columns=headers)
                partial_df.to_csv(csv_path, index=False)
                logger.info(f"  Wrote partial results to {csv_path} ({len(rows)} rows)")
        
        # Write final CSV file (in case the last batch wasn't exactly N lines)
        df = pd.DataFrame(rows, columns=headers)
        df.to_csv(csv_path, index=False)
        
        # Calculate timing statistics
        total_time = time.time() - start_time
        avg_time_per_line = total_time / total_lines if total_lines > 0 else 0
        
        logger.info(f"Completed analysis of {file_path.name}")
        logger.info(f"  Total time: {total_time:.2f}s")
        logger.info(f"  Average time per line: {avg_time_per_line:.4f}s")
        logger.info(f"  Successful spectra: {successful_spectra}")
        logger.info(f"  Failed spectra: {failed_spectra}")
        logger.info(f"  CSV saved to: {csv_path}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error processing file {file_path}: {e}")
        return False


def main():
    """
    Main function.
    
    MCMC Optimization: The Bayesian peak detection now uses fast_mode by default
    with reduced MCMC iterations (500 instead of 1000) and burn-in (200 instead of 500)
    for approximately 2x speedup while maintaining accuracy.
    
    Early Stopping: Additional convergence-based early stopping provides 1.5-2x speedup
    when parameters stabilize, resulting in 3-4x total speedup for most spectra.
    """
    parser = argparse.ArgumentParser(
        description="Generate counts from Raman spectroscopy data files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all .txt files in data/
  python tools/generate_counts.py
  
  # Process specific files
  python tools/generate_counts.py 0.txt 50.txt 100.txt
  
  # Process files with wildcards (bash)
  python tools/generate_counts.py data/*.txt
  
  # Write partial results every 100 lines
  python tools/generate_counts.py 50.txt --write-interval 100
  
  # Write partial results every 50 lines for more frequent updates
  python tools/generate_counts.py 50.txt --write-interval 50
  
  # Enable two-stage detection for 3-5x additional speedup
  python tools/generate_counts.py 50.txt --two-stage
  
  # Use custom fast screening thresholds
  python tools/generate_counts.py 50.txt --two-stage --fast-screening-thresholds '{"height_threshold": 0.5}'
        """
    )
    
    parser.add_argument('files', nargs='*', 
                       help='Specific .txt files to process (if none given, process all)')
    parser.add_argument('--write-interval', type=int, default=None,
                       help='Write partial results every N lines (default: write only at end)')
    parser.add_argument('--two-stage', action='store_true',
                       help='Enable two-stage detection for 3-5x additional speedup')
    parser.add_argument('--fast-screening-thresholds', type=str, default=None,
                       help='Custom fast screening thresholds as JSON (e.g., \'{"height_threshold": 0.5}\')')
    
    # Add priors and clipping arguments
    add_priors_arg(parser)
    add_clip_args(parser)
    
    args = parser.parse_args()
    
    # Resolve priors file and load
    priors_path = resolve_priors_path(args.priors_file)
    priors_rows = load_end_members_csv(priors_path)
    windows_dict = priors_rows_to_windows(priors_rows)
    peak_names = list(windows_dict.keys())
    
    # Parse clip window
    clip = parse_clip_window(args)
    
    # Setup logging
    logger = setup_logging()
    
    # Define paths
    data_dir = Path("data")
    
    # Set output directory based on priors file name
    if args.priors_file == "default":
        output_dir = Path("counts/default")
    else:
        output_dir = Path(f"counts/{args.priors_file}")
    
    # Ensure output directory exists
    output_dir.mkdir(exist_ok=True)
    
    logger.info("Starting Raman spectroscopy data processing")
    logger.info(f"Data directory: {data_dir.absolute()}")
    logger.info(f"Output directory: {output_dir.absolute()}")
    logger.info(f"Priors file: {priors_path}")
    logger.info(f"Number of peaks: {len(peak_names)} ({', '.join(peak_names)})")
    logger.info(f"Clipping window: {clip.lower} - {clip.upper} cm⁻¹")
    logger.info("MCMC optimization: Using fast_mode with 500 iterations, 200 burn-in (2x speedup)")
    logger.info("Early stopping: Enabled for convergence-based early termination (additional 1.5-2x speedup)")
    
    if args.two_stage:
        logger.info("Two-stage detection: ENABLED for 3-5x additional speedup (fast screening + targeted Bayesian)")
    else:
        logger.info("Two-stage detection: DISABLED (using traditional single-stage Bayesian analysis)")
    
    # Check if data directory exists
    if not data_dir.exists():
        logger.error(f"Data directory {data_dir} not found")
        return 1
    
    # Load wavenumber axis
    try:
        wavenumbers = load_wavenumbers(data_dir)
    except Exception as e:
        logger.error(f"Failed to load wavenumber axis: {e}")
        return 1
    
    # Get list of files to process
    data_files = get_data_files(data_dir, args.files)
    
    if not data_files:
        logger.error("No data files found to process")
        return 1
    
    logger.info(f"Found {len(data_files)} files to process")
    
    # Process each file
    successful_files = 0
    failed_files = 0
    
    for i, file_path in enumerate(data_files):
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing file {i+1}/{len(data_files)}: {file_path.name}")
        logger.info('='*60)
        
        # Parse fast screening thresholds if provided
        fast_screening_thresholds = None
        if args.fast_screening_thresholds:
            try:
                fast_screening_thresholds = json.loads(args.fast_screening_thresholds)
                logger.info(f"Using custom fast screening thresholds: {fast_screening_thresholds}")
            except json.JSONDecodeError:
                logger.error(f"Invalid JSON for fast screening thresholds: {args.fast_screening_thresholds}")
                return 1
        
        success = process_data_file(file_path, wavenumbers, output_dir, logger,
                                   clip.lower, clip.upper, windows_dict, peak_names,
                                   args.write_interval, args, fast_screening_thresholds)
        
        if success:
            successful_files += 1
        else:
            failed_files += 1
    
    # Summary
    logger.info(f"\n{'='*60}")
    logger.info("PROCESSING COMPLETE")
    logger.info('='*60)
    logger.info(f"Total files processed: {len(data_files)}")
    logger.info(f"Successful: {successful_files}")
    logger.info(f"Failed: {failed_files}")
    logger.info(f"CSV files saved to: {output_dir.absolute()}")
    
    if failed_files > 0:
        logger.warning(f"{failed_files} files failed to process. Check the log for details.")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
