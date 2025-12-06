#!/usr/bin/env python3
"""
Generate counts from Raman spectroscopy data files using NMF/PCA peak detection.

This script processes .txt files from the data/ directory, runs them through
the preprocessing and NMF/PCA peak detection pipeline, and generates CSV files
with peak information in the counts/nmf/ directory.

Usage:
    python tools/generate_counts_nmf.py --region {a1g,carbon} [file1.txt] [file2.txt] ...
    
If no files are specified, processes all .txt files in the data/ directory.
"""

import sys
import argparse
import time
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple

# Add parent directory to path to import from src/
sys.path.append(str(Path(__file__).parent.parent))

from src.preprocessing import preprocess_spectrum
from src.nmf_pca import detect_peaks
from src.priors_io import load_priors
from src.types import PeakResult


def setup_logging():
    """Set up logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('counts_nmf_processing.log'),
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
        files = []
        for filename in specific_files:
            file_path = data_dir / filename
            if file_path.exists():
                files.append(file_path)
            else:
                logging.warning(f"File {filename} not found in {data_dir}")
        return files
    else:
        exclude_files = ["x-scale.txt", "end members.xlsx"]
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
    line = line.strip()
    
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


def prepare_nmf_config(region: str, method: str = "nmf", model_path: Optional[Path] = None, 
                      mapping_path: Optional[Path] = None) -> Dict:
    """
    Prepare configuration dictionary for NMF/PCA detection.
    
    Parameters:
    -----------
    region : str
        Region name ("a1g" or "carbon")
    method : str
        Method name ("nmf" or "pca")
    model_path : Path, optional
        Override path to model NPZ file
    mapping_path : Path, optional
        Override path to mapping JSON file
        
    Returns:
    --------
    dict
        Configuration dictionary for detect_peaks
    """
    base_model_dir = Path("models") / "nmf_pca" / region / method
    resolved_model = model_path or (base_model_dir / f"{method}_{region}.npz")
    resolved_mapping = mapping_path or (base_model_dir / f"mapping_{method}_{region}.json")
    
    return {
        "nmf_pca": {
            "method": method,
            "model_path": str(resolved_model),
            "mapping_path": str(resolved_mapping),
            "height_rescale": True,
        },
    }


def process_spectrum(wavenumbers: np.ndarray, raw_spectrum: np.ndarray, 
                    logger: logging.Logger, clip_lower: float, clip_upper: float,
                    priors: List, region: str, method: str = "nmf") -> Tuple[List[PeakResult], bool]:
    """
    Process a single spectrum through preprocessing and NMF peak detection.
    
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
    priors : List[PeakPrior]
        List of peak priors for the region
    region : str
        Region name ("a1g" or "carbon")
    method : str
        Method name ("nmf" or "pca")
        
    Returns:
    --------
    Tuple[List[PeakResult], bool]
        Peak results and success flag
    """
    try:
        # Prepare preprocessing config
        preprocessing_cfg = {
            "lower_clip": clip_lower,
            "upper_clip": clip_upper,
        }
        
        # Prepare NMF config
        nmf_config = prepare_nmf_config(region, method=method)
        config = {
            "preprocessing": preprocessing_cfg,
            **nmf_config,
        }
        
        # Run NMF peak detection
        peak_results = detect_peaks(wavenumbers, raw_spectrum, priors, config)
        
        return peak_results, True
        
    except Exception as e:
        logger.error(f"Error processing spectrum: {e}")
        # Return empty results for all priors
        empty_results = [
            PeakResult(
                name=prior.name,
                present=False,
                center=0.0,
                height=0.0,
                fwhm=0.0,
                confidence=0.0,
            )
            for prior in priors
        ]
        return empty_results, False


def create_csv_row(x: int, y: int, peak_results: List[PeakResult], peak_names: List[str]) -> List:
    """
    Create a CSV row with peak information.
    
    Parameters:
    -----------
    x : int
        X coordinate
    y : int
        Y coordinate
    peak_results : List[PeakResult]
        List of peak results (one per prior)
    peak_names : List[str]
        Ordered list of peak names
        
    Returns:
    --------
    List
        CSV row with peak information
    """
    row = [x, y]
    
    # Create a dict for easy lookup
    results_by_name = {result.name: result for result in peak_results}
    
    # Add peak information for each target in order
    for peak_name in peak_names:
        result = results_by_name.get(peak_name)
        if result is not None and result.present:
            row.extend([result.center, result.height, result.fwhm, result.confidence])
        else:
            # Fill with zeros if peak not detected
            row.extend([0.0, 0.0, 0.0, 0.0])
    
    return row


def process_data_file(file_path: Path, wavenumbers: np.ndarray, 
                     output_dir: Path, logger: logging.Logger,
                     clip_lower: float, clip_upper: float, priors: List,
                     peak_names: List[str], region: str, method: str = "nmf",
                     write_interval: Optional[int] = None) -> bool:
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
    clip_lower : float
        Lower bound for clipping window
    clip_upper : float
        Upper bound for clipping window
    priors : List[PeakPrior]
        List of peak priors
    peak_names : List[str]
        Ordered list of peak names
    region : str
        Region name ("a1g" or "carbon")
    method : str
        Method name ("nmf" or "pca")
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
                    raw_spectrum_padded = np.zeros(len(wavenumbers))
                    raw_spectrum_padded[:len(raw_spectrum)] = raw_spectrum
                elif len(raw_spectrum) > len(wavenumbers):
                    raw_spectrum_padded = raw_spectrum[:len(wavenumbers)]
                else:
                    raw_spectrum_padded = raw_spectrum
                
                # Process the spectrum
                peak_results, success = process_spectrum(
                    wavenumbers, raw_spectrum_padded, logger,
                    clip_lower, clip_upper, priors, region, method
                )
                
                if success:
                    successful_spectra += 1
                else:
                    failed_spectra += 1
                
                # Calculate grid coordinates
                x, y = calculate_grid_coordinates(line_index)
                
                # Create CSV row
                row = create_csv_row(x, y, peak_results, peak_names)
                rows.append(row)
                
            except Exception as e:
                logger.error(f"Error processing line {line_index}: {e}")
                failed_spectra += 1
                
                # Create a row with zeros for failed spectra
                x, y = calculate_grid_coordinates(line_index)
                empty_results = [
                    PeakResult(
                        name=name,
                        present=False,
                        center=0.0,
                        height=0.0,
                        fwhm=0.0,
                        confidence=0.0,
                    )
                    for name in peak_names
                ]
                row = create_csv_row(x, y, empty_results, peak_names)
                rows.append(row)
            
            # Write partial results every N lines for progress monitoring (if enabled)
            if write_interval and (line_index + 1) % write_interval == 0:
                partial_df = pd.DataFrame(rows, columns=headers)
                partial_df.to_csv(csv_path, index=False)
                logger.info(f"  Wrote partial results to {csv_path} ({len(rows)} rows)")
        
        # Write final CSV file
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
    """Main function for NMF counts generation."""
    parser = argparse.ArgumentParser(
        description="Generate counts from Raman spectroscopy data files using NMF/PCA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all .txt files for A1g region
  python tools/generate_counts_nmf.py --region a1g
  
  # Process all .txt files for Carbon region
  python tools/generate_counts_nmf.py --region carbon
  
  # Process specific files
  python tools/generate_counts_nmf.py --region a1g 0.txt 50.txt 100.txt
  
  # Use PCA instead of NMF
  python tools/generate_counts_nmf.py --region a1g --method pca
  
  # Write partial results every 100 lines
  python tools/generate_counts_nmf.py --region a1g 50.txt --write-interval 100
        """
    )
    
    parser.add_argument('--region', type=str, required=True, choices=['a1g', 'carbon'],
                       help='Spectral region (a1g or carbon)')
    parser.add_argument('--method', type=str, default='nmf', choices=['nmf', 'pca'],
                       help='Decomposition method (nmf or pca, default: nmf)')
    parser.add_argument('files', nargs='*', 
                       help='Specific .txt files to process (if none given, process all)')
    parser.add_argument('--write-interval', type=int, default=None,
                       help='Write partial results every N lines (default: write only at end)')
    parser.add_argument('--lower-clip', '--lower_clip', type=float, default=None,
                       help='Lower bound of x-axis clipping window in cm⁻¹ (default: 200 for a1g, 800 for carbon)')
    parser.add_argument('--upper-clip', '--upper_clip', type=float, default=None,
                       help='Upper bound of x-axis clipping window in cm⁻¹ (default: 800 for a1g, 2000 for carbon)')
    
    args = parser.parse_args()
    
    # Determine clip window based on region if not provided
    if args.lower_clip is None or args.upper_clip is None:
        if args.region == 'a1g':
            clip_lower = 200.0
            clip_upper = 800.0
        elif args.region == 'carbon':
            clip_lower = 800.0
            clip_upper = 2000.0
        else:
            raise ValueError(f"Unknown region: {args.region}")
    else:
        clip_lower = args.lower_clip
        clip_upper = args.upper_clip
    
    if clip_lower >= clip_upper:
        raise ValueError(f"Invalid clip window: lower={clip_lower}, upper={clip_upper}. Require lower < upper.")
    
    # Setup logging
    logger = setup_logging()
    
    # Load priors for the region
    priors = load_priors(args.region)
    peak_names = [prior.name for prior in priors]
    
    # Define paths
    data_dir = Path("data")
    output_dir = Path(f"counts/nmf/{args.region}")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("Starting NMF/PCA Raman spectroscopy data processing")
    logger.info(f"Region: {args.region}")
    logger.info(f"Method: {args.method}")
    logger.info(f"Data directory: {data_dir.absolute()}")
    logger.info(f"Output directory: {output_dir.absolute()}")
    logger.info(f"Number of peaks: {len(peak_names)} ({', '.join(peak_names)})")
    logger.info(f"Clipping window: {clip_lower} - {clip_upper} cm⁻¹")
    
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
        
        success = process_data_file(
            file_path, wavenumbers, output_dir, logger,
            clip_lower, clip_upper, priors, peak_names,
            args.region, args.method, args.write_interval
        )
        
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

