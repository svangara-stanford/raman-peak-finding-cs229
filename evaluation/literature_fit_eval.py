"""
Evaluate peak detection results against literature priors.

This script computes Normalized Mean Squared Error (NMSE) for each peak's height
and width by comparing detected values against literature-defined ranges.

For each peak:
1. Checks if center is within literature range
2. Calculates errors for center, height, and width
3. Normalizes errors by actual values
4. Computes NMSE across all x,y locations and timesteps
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

# Add src to path to import priors_io
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.priors_io import load_end_members_csv, get_peak_label

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def normalize_peak_name_from_prior(prior_name: str) -> str:
    """
    Convert peak name from end_members CSV to counts CSV column format.
    
    Maps:
    - "A1g (charged)" -> "a1g_c"
    - "A1g (discharged)" -> "a1g_d"
    - "Eg" -> "eg"
    - "D" -> "d"
    - "G" -> "g"
    - "U1" -> "u1"
    - "U2" -> "u2"
    - "U3" -> "u3"
    
    Parameters
    ----------
    prior_name : str
        Peak name from end_members CSV
        
    Returns
    -------
    str
        Normalized peak name used in counts CSV columns
    """
    # Special mappings for a1g peaks
    name_mapping = {
        "A1g (charged)": "a1g_c",
        "A1g (discharged)": "a1g_d",
        "Eg": "eg",
        "D": "d",
        "G": "g",
        "U1": "u1",
        "U2": "u2",
        "U3": "u3",
    }
    
    # Check direct mapping first
    if prior_name in name_mapping:
        return name_mapping[prior_name]
    
    # Fallback: normalize using standard rules
    normalized = (
        prior_name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
    )
    # Remove special characters
    normalized = "".join(c if c.isalnum() or c == "_" else "_" for c in normalized)
    
    return normalized


def load_priors(region: str, base_dir: Path) -> Dict[str, Dict[str, float]]:
    """
    Load priors from end_members CSV file.
    
    Parameters
    ----------
    region : str
        Region name: 'a1g' or 'carbon'
    base_dir : Path
        Base directory containing data/ folder
        
    Returns
    -------
    Dict[str, Dict[str, float]]
        Dictionary mapping normalized peak names to their priors:
        {
            'peak_name': {
                'x_center': float,
                'x_lower': float,
                'x_upper': float,
                'fwhm_lower': float,
                'fwhm_upper': float,
                'original_name': str  # Original name from CSV
            }
        }
    """
    priors_path = base_dir / "data" / f"end_members_{region}.csv"
    
    if not priors_path.exists():
        raise FileNotFoundError(f"Priors file not found: {priors_path}")
    
    # Load rows using existing function
    rows = load_end_members_csv(priors_path)
    
    priors = {}
    
    for row in rows:
        # Get peak name using existing function
        peak_name = get_peak_label(row)
        
        if not peak_name:
            logger.warning(f"Skipping row with no peak name: {row}")
            continue
        
        # Normalize peak name
        normalized_name = normalize_peak_name_from_prior(peak_name)
        
        # Extract priors
        priors[normalized_name] = {
            'x_center': float(row["x (center)"]),
            'x_lower': float(row["x (lower limit)"]),
            'x_upper': float(row["x (upper limit)"]),
            'fwhm_lower': float(row["FWHM (lower limit)"]),
            'fwhm_upper': float(row["FWHM (upper limit)"]),
            'original_name': peak_name
        }
    
    logger.info(f"Loaded {len(priors)} priors for {region}: {list(priors.keys())}")
    return priors


def calculate_center_error(
    center: float,
    x_lower: float,
    x_upper: float,
    height: float
) -> float:
    """
    Calculate center error based on literature range.
    
    Parameters
    ----------
    center : float
        Detected center value
    x_lower : float
        Lower limit from literature
    x_upper : float
        Upper limit from literature
    height : float
        Detected height (if 0, error is 0)
        
    Returns
    -------
    float
        Center error (0 if within range or height is 0)
    """
    if height == 0:
        return 0.0
    
    if x_lower <= center <= x_upper:
        return 0.0
    elif center < x_lower:
        return x_lower - center
    else:  # center > x_upper
        return center - x_upper


def calculate_width_error(
    width: float,
    fwhm_lower: float,
    fwhm_upper: float,
    height: float
) -> float:
    """
    Calculate width error based on literature range.
    
    Parameters
    ----------
    width : float
        Detected width value
    fwhm_lower : float
        Lower limit from literature
    fwhm_upper : float
        Upper limit from literature
    height : float
        Detected height (if 0, error is 0)
        
    Returns
    -------
    float
        Width error (0 if within range or height is 0)
    """
    if height == 0:
        return 0.0
    
    if fwhm_lower <= width <= fwhm_upper:
        return 0.0
    elif width < fwhm_lower:
        return fwhm_lower - width
    else:  # width > fwhm_upper
        return width - fwhm_upper


def compute_nmse_for_peak(
    counts_data: Dict[int, pd.DataFrame],
    peak_name: str,
    priors: Dict[str, float],
    error_type: str  # 'height' or 'width'
) -> float:
    """
    Compute NMSE for a single peak's height or width across all timesteps.
    
    For height: uses center error normalized by height value
    For width: uses width error normalized by width value
    
    Parameters
    ----------
    counts_data : Dict[int, pd.DataFrame]
        Dictionary mapping timestep to DataFrame
    peak_name : str
        Normalized peak name (e.g., 'd', 'a1g_c')
    priors : Dict[str, float]
        Prior information for this peak
    error_type : str
        'height' or 'width'
        
    Returns
    -------
    float
        NMSE value
    """
    errors = []
    
    center_col = f"{peak_name} center"
    height_col = f"{peak_name} height"
    width_col = f"{peak_name} width"
    
    for timestep, df in counts_data.items():
        if center_col not in df.columns or height_col not in df.columns:
            logger.warning(f"Missing columns for peak {peak_name} in timestep {timestep}")
            continue
        
        if error_type == "width" and width_col not in df.columns:
            logger.warning(f"Missing width column for peak {peak_name} in timestep {timestep}")
            continue
        
        for _, row in df.iterrows():
            center = row[center_col]
            height = row[height_col]
            
            if error_type == "height":
                # Height error: center error normalized by height value
                center_err = calculate_center_error(
                    center,
                    priors['x_lower'],
                    priors['x_upper'],
                    height
                )
                # Normalize by height value
                if height > 0:
                    normalized_error = center_err / height
                else:
                    normalized_error = 0.0
            else:  # width
                width = row[width_col]
                width_err = calculate_width_error(
                    width,
                    priors['fwhm_lower'],
                    priors['fwhm_upper'],
                    height
                )
                # Normalize by width value
                if width > 0:
                    normalized_error = width_err / width
                else:
                    normalized_error = 0.0
            
            errors.append(normalized_error)
    
    if len(errors) == 0:
        logger.warning(f"No errors computed for {peak_name} {error_type}")
        return np.nan
    
    # Calculate NMSE: mean of squared normalized errors
    squared_errors = [e ** 2 for e in errors]
    nmse = np.mean(squared_errors)
    
    return nmse


def load_counts_data(method: str, region: str, base_dir: Path) -> Dict[int, pd.DataFrame]:
    """
    Load all CSV files for a given method and region.
    
    Parameters
    ----------
    method : str
        Method name: 'bayesian', 'em', or 'nmf'
    region : str
        Region name: 'a1g' or 'carbon'
    base_dir : Path
        Base directory containing counts/ folder
        
    Returns
    -------
    Dict[int, pd.DataFrame]
        Dictionary mapping timestep (0-113) to DataFrame with peak parameters
    """
    counts_dir = base_dir / "counts" / method / region
    data = {}
    
    if not counts_dir.exists():
        logger.warning(f"Directory not found: {counts_dir}")
        return data
    
    # Find all CSV files
    for csv_path in sorted(counts_dir.glob("*.csv")):
        try:
            timestep = int(csv_path.stem)
            df = pd.read_csv(csv_path)
            data[timestep] = df
        except (ValueError, pd.errors.EmptyDataError) as e:
            logger.warning(f"Could not load {csv_path}: {e}")
            continue
    
    logger.info(f"Loaded {len(data)} timesteps for {method}/{region}")
    return data


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate peak detection results against literature priors"
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("."),
        help="Base directory of the project (default: current directory)"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for results (default: output/evals/nmse_peaks/)"
    )
    
    args = parser.parse_args()
    
    base_dir = args.base_dir.resolve()
    if args.output_dir is None:
        output_dir = base_dir / "output" / "evals" / "nmse_peaks"
    else:
        output_dir = args.output_dir.resolve()
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Methods and regions
    methods = ["bayesian", "em", "nmf"]
    regions = ["carbon", "a1g"]
    
    # Load priors for each region
    region_priors = {}
    for region in regions:
        try:
            region_priors[region] = load_priors(region, base_dir)
        except FileNotFoundError as e:
            logger.error(f"Could not load priors for {region}: {e}")
            continue
    
    # Store results
    peak_results = []  # List of dicts for individual peak NMSE
    region_results = []  # List of dicts for region average NMSE
    
    # Process each method and region
    for method in methods:
        for region in regions:
            if region not in region_priors:
                continue
            
            priors = region_priors[region]
            counts_data = load_counts_data(method, region, base_dir)
            
            if len(counts_data) == 0:
                logger.warning(f"No counts data found for {method}/{region}")
                continue
            
            # Process each peak in this region
            region_height_errors = []
            region_width_errors = []
            
            for peak_name, peak_prior in priors.items():
                # Check if this peak exists in the counts data
                first_df = next(iter(counts_data.values()))
                center_col = f"{peak_name} center"
                if center_col not in first_df.columns:
                    logger.warning(f"Peak {peak_name} not found in counts for {method}/{region}")
                    continue
                
                # Calculate NMSE for height
                nmse_height = compute_nmse_for_peak(
                    counts_data, peak_name, peak_prior, "height"
                )
                
                # Calculate NMSE for width
                nmse_width = compute_nmse_for_peak(
                    counts_data, peak_name, peak_prior, "width"
                )
                
                # Store individual peak results
                peak_results.append({
                    'method': method,
                    'region': region,
                    'peak': peak_name,
                    'original_peak_name': peak_prior['original_name'],
                    'nmse_height': nmse_height,
                    'nmse_width': nmse_width
                })
                
                # Collect for region average
                if not np.isnan(nmse_height):
                    region_height_errors.append(nmse_height)
                if not np.isnan(nmse_width):
                    region_width_errors.append(nmse_width)
            
            # Calculate region averages
            if len(region_height_errors) > 0:
                avg_height_nmse = np.mean(region_height_errors)
            else:
                avg_height_nmse = np.nan
            
            if len(region_width_errors) > 0:
                avg_width_nmse = np.mean(region_width_errors)
            else:
                avg_width_nmse = np.nan
            
            region_results.append({
                'method': method,
                'region': region,
                'avg_nmse_height': avg_height_nmse,
                'avg_nmse_width': avg_width_nmse
            })
    
    # Save individual peak results
    peak_df = pd.DataFrame(peak_results)
    peak_output_path = output_dir / "nmse_by_peak.csv"
    peak_df.to_csv(peak_output_path, index=False)
    logger.info(f"Saved peak-level NMSE to {peak_output_path}")
    
    # Save region average results
    region_df = pd.DataFrame(region_results)
    region_output_path = output_dir / "nmse_by_region.csv"
    region_df.to_csv(region_output_path, index=False)
    logger.info(f"Saved region-level NMSE to {region_output_path}")
    
    # Print summary
    print("\n=== NMSE Summary ===")
    print("\nBy Peak:")
    print(peak_df.to_string(index=False))
    print("\nBy Region:")
    print(region_df.to_string(index=False))


if __name__ == "__main__":
    main()

