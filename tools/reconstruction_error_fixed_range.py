#!/usr/bin/env python3
"""
Calculate reconstruction NMSE using fixed-range windows (peak center +/- 30 cm⁻¹).

For each method, timestep, and x,y spectrum:
1. Run standard preprocessing
2. Recreate model-fitted spectra using Lorentzians from counts.csv
3. Calculate NMSE in fixed windows: peak center from end_members CSV +/- 30 cm⁻¹
4. Average over all x,y and timesteps
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

# Add parent directory to path to import from src/
sys.path.append(str(Path(__file__).parent.parent))

from src.preprocessing import preprocess_spectrum
from src.bayes_peak.lineshapes import lorentz_height


# Region configurations
REGION_CONFIGS = {
    'a1g': {
        'clip_lower': 200.0,
        'clip_upper': 800.0,
        'peak_names': {
            'bayesian': ['a1g_c', 'a1g_d', 'eg'],
            'em': ['a1g_charged', 'a1g_discharged', 'eg'],
            'nmf': ['a1g_charged', 'a1g_discharged', 'eg'],
        }
    },
    'carbon': {
        'clip_lower': 800.0,
        'clip_upper': 2000.0,
        'peak_names': {
            'bayesian': ['d', 'g', 'u1', 'u2', 'u3'],
            'em': ['d', 'g', 'u1', 'u2', 'u3'],
            'nmf': ['d', 'g', 'u1', 'u2', 'u3'],
        }
    }
}

METHODS = ['bayesian', 'em', 'nmf']

# Fixed window size
WINDOW_SIZE = 30.0  # cm⁻¹


def load_wavenumbers(data_dir: Path) -> np.ndarray:
    """Load wavenumber axis from x-scale.txt."""
    x_scale_path = data_dir / "x-scale.txt"
    if not x_scale_path.exists():
        raise FileNotFoundError(f"x-scale.txt not found in {data_dir}")
    return np.loadtxt(x_scale_path)


def load_end_members(data_dir: Path, region: str) -> Dict[str, float]:
    """
    Load peak centers from end_members CSV file.
    
    Returns:
    --------
    Dict[str, float]
        Dictionary mapping peak labels to center positions
    """
    if region == 'a1g':
        csv_path = data_dir / "end_members_a1g.csv"
    elif region == 'carbon':
        csv_path = data_dir / "end_members_carbon.csv"
    else:
        raise ValueError(f"Unknown region: {region}")
    
    if not csv_path.exists():
        raise FileNotFoundError(f"End members file not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    
    # Map peak labels to centers
    peak_centers = {}
    for _, row in df.iterrows():
        peak_label = row.iloc[0]  # First column is the peak name
        center = row['x (center)']
        peak_centers[peak_label] = float(center)
    
    return peak_centers


def get_peak_label_mapping(region: str) -> Dict[str, str]:
    """
    Map peak labels from end_members CSV to counts CSV column names.
    
    Returns:
    --------
    Dict[str, Dict[str, str]]
        Mapping: {method: {end_members_label: counts_column_name}}
    """
    if region == 'a1g':
        return {
            'bayesian': {
                'A1g (charged)': 'a1g_c',
                'A1g (discharged)': 'a1g_d',
                'Eg': 'eg'
            },
            'em': {
                'A1g (charged)': 'a1g_charged',
                'A1g (discharged)': 'a1g_discharged',
                'Eg': 'eg'
            },
            'nmf': {
                'A1g (charged)': 'a1g_charged',
                'A1g (discharged)': 'a1g_discharged',
                'Eg': 'eg'
            }
        }
    elif region == 'carbon':
        return {
            'bayesian': {
                'D': 'd',
                'G': 'g',
                'U1': 'u1',
                'U2': 'u2',
                'U3': 'u3'
            },
            'em': {
                'D': 'd',
                'G': 'g',
                'U1': 'u1',
                'U2': 'u2',
                'U3': 'u3'
            },
            'nmf': {
                'D': 'd',
                'G': 'g',
                'U1': 'u1',
                'U2': 'u2',
                'U3': 'u3'
            }
        }
    else:
        raise ValueError(f"Unknown region: {region}")


def parse_spectrum_line(line: str) -> np.ndarray:
    """Parse a single spectrum line from data file."""
    line = line.strip()
    if ',' in line:
        return np.array([float(x.strip()) for x in line.split(',') if x.strip()])
    else:
        return np.array([float(x) for x in line.split() if x.strip()])


def load_spectrum_from_file(data_dir: Path, timestep: int, x: int, y: int) -> np.ndarray:
    """Load a single spectrum from data file at given timestep and coordinates."""
    file_path = data_dir / f"{timestep}.txt"
    if not file_path.exists():
        raise FileNotFoundError(f"File {file_path} not found")
    
    # Calculate line index from x, y coordinates (assuming square grid)
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    # Infer grid size from number of lines
    n_spectra = len(lines)
    grid_size = int(np.sqrt(n_spectra))
    
    # Calculate line index: y * grid_size + x
    line_idx = y * grid_size + x
    
    if line_idx >= len(lines):
        raise ValueError(f"Coordinates ({x}, {y}) out of range for grid size {grid_size}")
    
    line = lines[line_idx]
    return parse_spectrum_line(line)


def reconstruct_spectrum_from_counts(
    wavenumbers: np.ndarray,
    counts_row: pd.Series,
    peak_names: List[str]
) -> np.ndarray:
    """
    Reconstruct spectrum using Lorentzians from counts row.
    
    Parameters:
    -----------
    wavenumbers : np.ndarray
        Wavenumber axis
    counts_row : pd.Series
        Row from counts CSV with peak parameters
    peak_names : List[str]
        List of peak names to use
        
    Returns:
    --------
    np.ndarray
        Reconstructed spectrum
    """
    reconstructed = np.zeros_like(wavenumbers)
    
    for peak_name in peak_names:
        center_col = f"{peak_name} center"
        height_col = f"{peak_name} height"
        width_col = f"{peak_name} width"
        
        # Check if columns exist
        if center_col not in counts_row.index:
            continue
        
        center = counts_row[center_col]
        height = counts_row[height_col]
        width = counts_row[width_col]
        
        # Skip if peak is not detected (center/height/width are 0 or NaN)
        if pd.isna(center) or pd.isna(height) or pd.isna(width) or center == 0.0 or height == 0.0 or width == 0.0:
            continue
        
        # Add Lorentzian peak
        peak = lorentz_height(wavenumbers, center, width, height)
        reconstructed += peak
    
    return reconstructed


def calculate_nmse_in_fixed_windows(
    wavenumbers: np.ndarray,
    observed: np.ndarray,
    reconstructed: np.ndarray,
    peak_centers: Dict[str, float],
    peak_label_mapping: Dict[str, str],
    method: str
) -> Tuple[float, Dict[str, float]]:
    """
    Calculate NMSE in fixed windows: peak center +/- 30 cm⁻¹.
    
    Uses peak centers from end_members CSV, not from counts CSV.
    
    Parameters:
    -----------
    wavenumbers : np.ndarray
        Wavenumber axis
    observed : np.ndarray
        Observed (preprocessed) spectrum
    reconstructed : np.ndarray
        Reconstructed spectrum
    peak_centers : Dict[str, float]
        Peak centers from end_members CSV (key: end_members label)
    peak_label_mapping : Dict[str, str]
        Mapping from end_members labels to counts column names
    method : str
        Method name (bayesian, em, nmf)
        
    Returns:
    --------
    Tuple[float, Dict[str, float]]
        Overall NMSE value and dictionary of per-peak NMSE values
        (key: end_members label, e.g., "A1g (charged)", "D", etc.)
    """
    all_indices = []
    peak_nmse_dict = {}
    
    # Get mapping for this method
    method_mapping = peak_label_mapping[method]
    
    for end_members_label, center in peak_centers.items():
        # Create fixed window: center +/- 30
        window_lower = center - WINDOW_SIZE
        window_upper = center + WINDOW_SIZE
        
        # Find indices in this window
        mask = (wavenumbers >= window_lower) & (wavenumbers <= window_upper)
        indices = np.where(mask)[0]
        all_indices.extend(indices)
        
        # Calculate NMSE for this peak window
        if len(indices) > 0:
            obs_vals = observed[indices]
            recon_vals = reconstructed[indices]
            mse = np.mean((obs_vals - recon_vals) ** 2)
            mean_sq_obs = np.mean(obs_vals ** 2)
            if mean_sq_obs > 0:
                peak_nmse = mse / mean_sq_obs
            else:
                peak_nmse = np.nan
        else:
            peak_nmse = np.nan
        
        # Use end_members label as key for consistency
        peak_nmse_dict[end_members_label] = peak_nmse
    
    # Remove duplicates and sort
    all_indices = np.unique(all_indices)
    
    if len(all_indices) == 0:
        # No valid windows found, return NaN
        return np.nan, peak_nmse_dict
    
    # Extract values in all windows
    obs_vals = observed[all_indices]
    recon_vals = reconstructed[all_indices]
    
    # Calculate overall NMSE: mean((observed - reconstructed)^2) / mean(observed^2)
    mse = np.mean((obs_vals - recon_vals) ** 2)
    mean_sq_obs = np.mean(obs_vals ** 2)
    
    if mean_sq_obs == 0:
        return np.nan, peak_nmse_dict
    
    nmse = mse / mean_sq_obs
    return nmse, peak_nmse_dict


def process_spectrum_nmse(
    data_dir: Path,
    counts_dir: Path,
    method: str,
    region: str,
    timestep: int,
    x: int,
    y: int,
    wavenumbers: np.ndarray,
    peak_centers: Dict[str, float],
    peak_label_mapping: Dict[str, str]
) -> Tuple[float, Dict[str, float]]:
    """
    Process a single spectrum and calculate NMSE using fixed windows.
    
    Returns:
    --------
    Tuple[float, Dict[str, float]]
        Overall NMSE value and dictionary of per-peak NMSE values
        (or np.nan, {} if processing fails)
    """
    try:
        # Load raw spectrum
        raw_spectrum = load_spectrum_from_file(data_dir, timestep, x, y)
        
        # Get region config
        config = REGION_CONFIGS[region]
        clip_lower = config['clip_lower']
        clip_upper = config['clip_upper']
        peak_names = config['peak_names'][method]
        
        # Preprocess spectrum
        processed_spectrum = preprocess_spectrum(
            wavenumbers, raw_spectrum,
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
        
        # Load counts CSV
        counts_path = counts_dir / method / region / f"{timestep}.csv"
        if not counts_path.exists():
            return np.nan, {}
        
        counts_df = pd.read_csv(counts_path)
        
        # Find row matching x, y coordinates
        matching_rows = counts_df[(counts_df['x'] == x) & (counts_df['y'] == y)]
        if len(matching_rows) == 0:
            return np.nan, {}
        
        counts_row = matching_rows.iloc[0]
        
        # Reconstruct spectrum
        reconstructed = reconstruct_spectrum_from_counts(
            clipped_wavenumbers, counts_row, peak_names
        )
        
        # Calculate NMSE in fixed windows
        nmse, peak_nmse_dict = calculate_nmse_in_fixed_windows(
            clipped_wavenumbers, processed_spectrum, reconstructed,
            peak_centers, peak_label_mapping, method
        )
        
        return nmse, peak_nmse_dict
        
    except Exception as e:
        print(f"Error processing ({method}, {region}, {timestep}, {x}, {y}): {e}")
        return np.nan, {}


def get_timesteps_and_grid_size(data_dir: Path) -> Tuple[List[int], int]:
    """Get list of available timesteps and grid size."""
    txt_files = sorted(data_dir.glob("*.txt"))
    timesteps = []
    grid_size = None
    
    for txt_file in txt_files:
        # Skip x-scale.txt
        if txt_file.name == "x-scale.txt":
            continue
        
        try:
            timestep = int(txt_file.stem)
            timesteps.append(timestep)
            
            # Infer grid size from first file
            if grid_size is None:
                with open(txt_file, 'r') as f:
                    n_lines = len(f.readlines())
                grid_size = int(np.sqrt(n_lines))
        except ValueError:
            continue
    
    return sorted(timesteps), grid_size


def process_single_timestep(
    timestep: int,
    data_dir: Path,
    counts_dir: Path,
    wavenumbers: np.ndarray,
    grid_size: int,
    intermediate_dir: Path,
    a1g_peak_centers: Dict[str, float],
    carbon_peak_centers: Dict[str, float],
    a1g_mapping: Dict[str, Dict[str, str]],
    carbon_mapping: Dict[str, Dict[str, str]]
):
    """Process a single timestep and save intermediate results."""
    print(f"Processing timestep {timestep}...")
    
    # Track all NMSE data for this timestep
    all_nmse_data = []  # List of dicts with method, region, x, y, nmse, peak_nmse_dict
    
    for method in METHODS:
        for region in REGION_CONFIGS.keys():
            # Get peak centers and mapping for this region
            if region == 'a1g':
                peak_centers = a1g_peak_centers
                peak_label_mapping = a1g_mapping
            else:
                peak_centers = carbon_peak_centers
                peak_label_mapping = carbon_mapping
            
            for x in range(grid_size):
                for y in range(grid_size):
                    nmse, peak_nmse_dict = process_spectrum_nmse(
                        data_dir, counts_dir, method, region,
                        timestep, x, y, wavenumbers,
                        peak_centers, peak_label_mapping
                    )
                    
                    if not np.isnan(nmse):
                        all_nmse_data.append({
                            'method': method,
                            'region': region,
                            'timestep': timestep,
                            'x': x,
                            'y': y,
                            'nmse': nmse,
                            'peak_nmse': peak_nmse_dict
                        })
    
    # Save intermediate results
    intermediate_file = intermediate_dir / f"timestep_{timestep}.npz"
    # Convert to format that can be saved
    methods_list = [d['method'] for d in all_nmse_data]
    regions_list = [d['region'] for d in all_nmse_data]
    timesteps_list = [d['timestep'] for d in all_nmse_data]
    x_list = [d['x'] for d in all_nmse_data]
    y_list = [d['y'] for d in all_nmse_data]
    nmse_list = [d['nmse'] for d in all_nmse_data]
    
    # Save peak NMSE as a list of dicts (use object array for dicts)
    peak_nmse_list = np.array([d['peak_nmse'] for d in all_nmse_data], dtype=object)
    
    np.savez_compressed(
        intermediate_file,
        methods=np.array(methods_list, dtype=object),
        regions=np.array(regions_list, dtype=object),
        timesteps=np.array(timesteps_list),
        x=np.array(x_list),
        y=np.array(y_list),
        nmse=np.array(nmse_list),
        peak_nmse=peak_nmse_list
    )
    
    print(f"Saved intermediate results to {intermediate_file}")
    print(f"  Processed {len(all_nmse_data)} successful spectra")


def aggregate_results(intermediate_dir: Path, output_dir: Path, data_dir: Path):
    """Aggregate intermediate results from all timesteps."""
    print("Aggregating results from intermediate files...")
    
    # Find all intermediate files
    intermediate_files = sorted(intermediate_dir.glob("timestep_*.npz"))
    
    if len(intermediate_files) == 0:
        print("Error: No intermediate files found!")
        return
    
    print(f"Found {len(intermediate_files)} intermediate files")
    
    # Load peak centers for peak label reference
    a1g_peak_centers = load_end_members(data_dir, 'a1g')
    carbon_peak_centers = load_end_members(data_dir, 'carbon')
    
    # Load all data
    all_nmse_data = []
    peak_nmse_tracker = {}
    method_nmse_tracker = {}
    
    for method in METHODS:
        peak_nmse_tracker[method] = {}
        method_nmse_tracker[method] = []
        # Initialize with all peaks from both regions
        for label in list(a1g_peak_centers.keys()) + list(carbon_peak_centers.keys()):
            peak_nmse_tracker[method][label] = []
    
    for intermediate_file in intermediate_files:
        data = np.load(intermediate_file, allow_pickle=True)
        
        methods = data['methods']
        regions = data['regions']
        nmse_values = data['nmse']
        peak_nmse_list = data['peak_nmse']
        
        for i in range(len(methods)):
            method = str(methods[i])
            region = str(regions[i])
            nmse = float(nmse_values[i])
            # Handle dict extraction from numpy object array
            peak_nmse_dict = peak_nmse_list[i]
            if isinstance(peak_nmse_dict, np.ndarray):
                peak_nmse_dict = peak_nmse_dict.item()
            if not isinstance(peak_nmse_dict, dict):
                peak_nmse_dict = {}
            
            all_nmse_data.append({
                'method': method,
                'region': region,
                'nmse': nmse
            })
            
            method_nmse_tracker[method].append(nmse)
            
            # Track per-peak NMSE (use end_members labels)
            for peak_label, peak_nmse in peak_nmse_dict.items():
                if not np.isnan(peak_nmse):
                    if peak_label in peak_nmse_tracker[method]:
                        peak_nmse_tracker[method][peak_label].append(peak_nmse)
    
    # Calculate region-level results
    region_results = []
    for method in METHODS:
        for region in REGION_CONFIGS.keys():
            region_data = [d for d in all_nmse_data if d['method'] == method and d['region'] == region]
            nmse_values = [d['nmse'] for d in region_data]
            
            if len(nmse_values) > 0:
                avg_nmse = np.mean(nmse_values)
                std_nmse = np.std(nmse_values)
            else:
                avg_nmse = np.nan
                std_nmse = np.nan
            
            region_results.append({
                'method': method,
                'region': region,
                'nmse': avg_nmse,
                'nmse_std': std_nmse,
                'n_spectra': len(nmse_values)
            })
    
    # Calculate per-peak averages (using end_members labels)
    peak_results = []
    for method in METHODS:
        for peak_label, nmse_values in peak_nmse_tracker[method].items():
            if len(nmse_values) > 0:
                avg_nmse = np.mean(nmse_values)
                std_nmse = np.std(nmse_values)
            else:
                avg_nmse = np.nan
                std_nmse = np.nan
            
            peak_results.append({
                'method': method,
                'peak': peak_label,
                'nmse': avg_nmse,
                'nmse_std': std_nmse,
                'n_spectra': len(nmse_values)
            })
    
    # Calculate per-method averages
    method_results = []
    for method in METHODS:
        nmse_values = method_nmse_tracker[method]
        
        if len(nmse_values) > 0:
            avg_nmse = np.mean(nmse_values)
            std_nmse = np.std(nmse_values)
        else:
            avg_nmse = np.nan
            std_nmse = np.nan
        
        method_results.append({
            'method': method,
            'nmse': avg_nmse,
            'nmse_std': std_nmse,
            'n_spectra': len(nmse_values)
        })
    
    # Save results
    region_df = pd.DataFrame(region_results)
    region_df.to_csv(output_dir / "nmse_by_region.csv", index=False)
    
    peak_df = pd.DataFrame(peak_results)
    peak_df.to_csv(output_dir / "nmse_by_peak.csv", index=False)
    
    method_df = pd.DataFrame(method_results)
    method_df.to_csv(output_dir / "nmse_by_method.csv", index=False)
    
    print(f"\nResults saved to {output_dir}/")
    print("\nRegion-level summary:")
    print(region_df.to_string(index=False))
    print("\nPeak-level summary:")
    print(peak_df.to_string(index=False))
    print("\nMethod-level summary:")
    print(method_df.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(
        description="Calculate reconstruction NMSE using fixed-range windows"
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data',
        help='Directory containing data files (default: data)'
    )
    parser.add_argument(
        '--counts-dir',
        type=str,
        default='counts',
        help='Directory containing counts files (default: counts)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='output/evals/nmse_fixed_range',
        help='Output directory for CSV files (default: output/evals/nmse_fixed_range)'
    )
    parser.add_argument(
        '--max-timesteps',
        type=int,
        default=None,
        help='Maximum number of timesteps to process (for testing)'
    )
    parser.add_argument(
        '--timestep',
        type=int,
        default=None,
        help='Process only a single timestep (for array job parallelization)'
    )
    parser.add_argument(
        '--intermediate-dir',
        type=str,
        default='output/evals/nmse_fixed_range/intermediate',
        help='Directory for intermediate results (for array jobs)'
    )
    parser.add_argument(
        '--aggregate-only',
        action='store_true',
        help='Only aggregate intermediate results (do not process)'
    )
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    counts_dir = Path(args.counts_dir)
    output_dir = Path(args.output_dir)
    intermediate_dir = Path(args.intermediate_dir)
    
    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)
    intermediate_dir.mkdir(parents=True, exist_ok=True)
    
    # Define output file paths
    region_output_path = output_dir / "nmse_by_region.csv"
    peak_output_path = output_dir / "nmse_by_peak.csv"
    method_output_path = output_dir / "nmse_by_method.csv"
    
    # If aggregate-only mode, just aggregate and exit
    if args.aggregate_only:
        aggregate_results(intermediate_dir, output_dir, data_dir)
        return
    
    # Load wavenumbers
    print("Loading wavenumber axis...")
    wavenumbers = load_wavenumbers(data_dir)
    
    # Load peak centers from end_members files
    print("Loading peak centers from end_members files...")
    a1g_peak_centers = load_end_members(data_dir, 'a1g')
    carbon_peak_centers = load_end_members(data_dir, 'carbon')
    
    print(f"A1g peaks: {list(a1g_peak_centers.keys())}")
    print(f"Carbon peaks: {list(carbon_peak_centers.keys())}")
    
    # Get peak label mappings
    a1g_mapping = get_peak_label_mapping('a1g')
    carbon_mapping = get_peak_label_mapping('carbon')
    
    # Get timesteps and grid size
    print("Discovering timesteps and grid size...")
    timesteps, grid_size = get_timesteps_and_grid_size(data_dir)
    
    if args.max_timesteps:
        timesteps = timesteps[:args.max_timesteps]
    
    # If single timestep mode, process only that timestep and save intermediate results
    if args.timestep is not None:
        if args.timestep not in timesteps:
            print(f"Error: Timestep {args.timestep} not found in available timesteps")
            return
        process_single_timestep(
            args.timestep, data_dir, counts_dir, wavenumbers, grid_size,
            intermediate_dir, a1g_peak_centers, carbon_peak_centers,
            a1g_mapping, carbon_mapping
        )
        return
    
    print(f"Found {len(timesteps)} timesteps, grid size: {grid_size}x{grid_size}")
    
    # Calculate NMSE for each method and region
    region_results = []
    peak_results = []
    
    # Track per-peak NMSE values
    # Use end_members labels as keys for consistency
    peak_nmse_tracker = {}  # {method: {end_members_label: [nmse_values]}}
    # Track all NMSE values per method (across both regions)
    method_nmse_tracker = {}  # {method: [nmse_values]}
    
    for method in METHODS:
        peak_nmse_tracker[method] = {}
        method_nmse_tracker[method] = []
        # Initialize with all peaks from both regions
        for label in list(a1g_peak_centers.keys()) + list(carbon_peak_centers.keys()):
            peak_nmse_tracker[method][label] = []
    
    for method in METHODS:
        for region in REGION_CONFIGS.keys():
            print(f"\nProcessing {method} / {region}...")
            
            nmse_values = []
            total_spectra = 0
            successful_spectra = 0
            
            # Get peak centers and mapping for this region
            if region == 'a1g':
                peak_centers = a1g_peak_centers
                peak_label_mapping = a1g_mapping
            else:
                peak_centers = carbon_peak_centers
                peak_label_mapping = carbon_mapping
            
            for timestep in timesteps:
                for x in range(grid_size):
                    for y in range(grid_size):
                        total_spectra += 1
                        nmse, peak_nmse_dict = process_spectrum_nmse(
                            data_dir, counts_dir, method, region,
                            timestep, x, y, wavenumbers,
                            peak_centers, peak_label_mapping
                        )
                        
                        if not np.isnan(nmse):
                            nmse_values.append(nmse)
                            method_nmse_tracker[method].append(nmse)
                            successful_spectra += 1
                            
                            # Track per-peak NMSE (use end_members labels)
                            for peak_label, peak_nmse in peak_nmse_dict.items():
                                if not np.isnan(peak_nmse):
                                    peak_nmse_tracker[method][peak_label].append(peak_nmse)
                
                if (timestep + 1) % 10 == 0:
                    print(f"  Processed timestep {timestep + 1}/{len(timesteps)}, "
                          f"successful: {successful_spectra}/{total_spectra}")
            
            # Calculate average NMSE for region
            if len(nmse_values) > 0:
                avg_nmse = np.mean(nmse_values)
                std_nmse = np.std(nmse_values)
                print(f"  Average NMSE: {avg_nmse:.6f} ± {std_nmse:.6f}")
                print(f"  Successful spectra: {successful_spectra}/{total_spectra}")
            else:
                avg_nmse = np.nan
                std_nmse = np.nan
                print(f"  No successful spectra!")
            
            region_results.append({
                'method': method,
                'region': region,
                'nmse': avg_nmse,
                'nmse_std': std_nmse,
                'n_spectra': successful_spectra,
                'total_spectra': total_spectra
            })
    
    # Calculate per-peak averages (using end_members labels)
    for method in METHODS:
        for peak_label, nmse_values in peak_nmse_tracker[method].items():
            if len(nmse_values) > 0:
                avg_nmse = np.mean(nmse_values)
                std_nmse = np.std(nmse_values)
            else:
                avg_nmse = np.nan
                std_nmse = np.nan
            
            peak_results.append({
                'method': method,
                'peak': peak_label,
                'nmse': avg_nmse,
                'nmse_std': std_nmse,
                'n_spectra': len(nmse_values)
            })
    
    # Calculate per-method averages (across both regions)
    method_results = []
    for method in METHODS:
        nmse_values = method_nmse_tracker[method]
        
        if len(nmse_values) > 0:
            avg_nmse = np.mean(nmse_values)
            std_nmse = np.std(nmse_values)
        else:
            avg_nmse = np.nan
            std_nmse = np.nan
        
        method_results.append({
            'method': method,
            'nmse': avg_nmse,
            'nmse_std': std_nmse,
            'n_spectra': len(nmse_values)
        })
    
    # Save results
    region_df = pd.DataFrame(region_results)
    region_df.to_csv(region_output_path, index=False)
    
    peak_df = pd.DataFrame(peak_results)
    peak_df.to_csv(peak_output_path, index=False)
    
    method_df = pd.DataFrame(method_results)
    method_df.to_csv(method_output_path, index=False)
    
    print(f"\nResults saved to {output_dir}/")
    print("\nRegion-level summary:")
    print(region_df.to_string(index=False))
    print("\nPeak-level summary:")
    print(peak_df.to_string(index=False))
    print("\nMethod-level summary (across both regions):")
    print(method_df.to_string(index=False))


if __name__ == '__main__':
    main()

