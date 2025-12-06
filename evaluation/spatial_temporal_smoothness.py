"""
Evaluate spatial and temporal smoothness of peak parameters.

This script computes:
1. Spatial smoothness: Mean absolute gradients in x and y directions (Δx, Δy)
2. Temporal smoothness: Mean absolute gradients across time (Δt)

For each method (Bayesian, EM, NMF) and region (a1g, carbon).
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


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
    
    for timestep in range(114):
        csv_path = counts_dir / f"{timestep}.csv"
        if not csv_path.exists():
            logger.warning(f"Missing file: {csv_path}")
            continue
            
        df = pd.read_csv(csv_path)
        data[timestep] = df
    
    logger.info(f"Loaded {len(data)} timesteps for {method}/{region}")
    return data


def normalize_peak_name(peak_name: str) -> str:
    """
    Normalize peak names to a canonical form.
    
    Maps:
    - a1g_c -> a1g_charged
    - a1g_d -> a1g_discharged
    - Everything else stays the same
    
    Parameters
    ----------
    peak_name : str
        Original peak name
        
    Returns
    -------
    str
        Normalized peak name
    """
    normalization_map = {
        'a1g_c': 'a1g_charged',
        'a1g_d': 'a1g_discharged',
    }
    return normalization_map.get(peak_name, peak_name)


def extract_peak_names(df: pd.DataFrame) -> List[str]:
    """
    Extract peak names from DataFrame columns.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns like 'x', 'y', '{peak_name} center', etc.
        
    Returns
    -------
    List[str]
        List of unique peak names (e.g., ['a1g_c', 'a1g_d', 'eg'])
    """
    peak_names = set()
    for col in df.columns:
        if col in ['x', 'y']:
            continue
        # Column format: '{peak_name} {parameter}'
        parts = col.split()
        if len(parts) >= 2:
            # Handle cases like 'a1g_c center' or 'a1g_charged center'
            peak_name = ' '.join(parts[:-1])
            peak_names.add(peak_name)
    
    return sorted(list(peak_names))


def compute_spatial_gradients(
    param_map: np.ndarray, 
    mask: np.ndarray
) -> Tuple[float, float]:
    """
    Compute mean absolute spatial gradients in x and y directions.
    
    Parameters
    ----------
    param_map : np.ndarray
        2D array of shape (30, 30) with parameter values
    mask : np.ndarray
        2D boolean array indicating valid (non-zero) values
        
    Returns
    -------
    Tuple[float, float]
        (mean_delta_x, mean_delta_y) - mean absolute gradients
    """
    h, w = param_map.shape
    deltas_x = []
    deltas_y = []
    
    # Compute gradients in x direction (horizontal neighbors)
    for y in range(h):
        for x in range(w - 1):
            if mask[y, x] and mask[y, x + 1]:
                delta = abs(param_map[y, x + 1] - param_map[y, x])
                deltas_x.append(delta)
    
    # Compute gradients in y direction (vertical neighbors)
    for y in range(h - 1):
        for x in range(w):
            if mask[y, x] and mask[y + 1, x]:
                delta = abs(param_map[y + 1, x] - param_map[y, x])
                deltas_y.append(delta)
    
    mean_delta_x = np.mean(deltas_x) if deltas_x else np.nan
    mean_delta_y = np.mean(deltas_y) if deltas_y else np.nan
    
    return mean_delta_x, mean_delta_y


def compute_temporal_gradients(
    param_series: np.ndarray,
    mask_series: np.ndarray
) -> float:
    """
    Compute mean absolute temporal gradient across time.
    
    Parameters
    ----------
    param_series : np.ndarray
        1D array of shape (114,) with parameter values over time
    mask_series : np.ndarray
        1D boolean array indicating valid (non-zero) values
        
    Returns
    -------
    float
        Mean absolute temporal gradient
    """
    deltas_t = []
    
    for t in range(len(param_series) - 1):
        if mask_series[t] and mask_series[t + 1]:
            delta = abs(param_series[t + 1] - param_series[t])
            deltas_t.append(delta)
    
    return np.mean(deltas_t) if deltas_t else np.nan


def compute_smoothness_metrics_by_peak(
    data: Dict[int, pd.DataFrame],
    peak_names: List[str],
    parameters: List[str]
) -> Dict[str, Dict[str, float]]:
    """
    Compute spatial and temporal smoothness metrics for each peak separately.
    
    Parameters
    ----------
    data : Dict[int, pd.DataFrame]
        Dictionary mapping timestep to DataFrame
    peak_names : List[str]
        List of peak names
    parameters : List[str]
        List of parameter names: ['center', 'height', 'width']
        
    Returns
    -------
    Dict[str, Dict[str, float]]
        Dictionary mapping peak_name to metrics:
        {
            'peak_name': {
                'spatial': {'mean_delta': float},
                'temporal': {'mean_delta_t': float}
            }
        }
    """
    n_timesteps = len(data)
    peak_metrics = {}
    
    # Process each peak separately
    for peak_name in peak_names:
        # Storage for spatial gradients (per timestep)
        spatial_deltas_x = []
        spatial_deltas_y = []
        
        # Storage for temporal gradients (per spatial location)
        temporal_deltas = []
        
        for param in parameters:
            col_name = f"{peak_name} {param}"
            
            # Check if column exists
            if col_name not in data[0].columns:
                logger.debug(f"Column {col_name} not found, skipping")
                continue
            
            # Extract parameter values across all timesteps
            # Shape: (n_timesteps, 30, 30)
            param_cube = np.zeros((n_timesteps, 30, 30))
            mask_cube = np.zeros((n_timesteps, 30, 30), dtype=bool)
            
            for t, df in data.items():
                # Reshape to 30x30 grid
                values = df[col_name].values
                mask = (values != 0.0) & ~np.isnan(values)
                
                param_cube[t] = values.reshape(30, 30)
                mask_cube[t] = mask.reshape(30, 30)
            
            # Compute spatial gradients for each timestep
            for t in range(n_timesteps):
                delta_x, delta_y = compute_spatial_gradients(
                    param_cube[t], mask_cube[t]
                )
                if not np.isnan(delta_x):
                    spatial_deltas_x.append(delta_x)
                if not np.isnan(delta_y):
                    spatial_deltas_y.append(delta_y)
            
            # Compute temporal gradients for each spatial location
            for y in range(30):
                for x in range(30):
                    param_series = param_cube[:, y, x]
                    mask_series = mask_cube[:, y, x]
                    
                    delta_t = compute_temporal_gradients(param_series, mask_series)
                    if not np.isnan(delta_t):
                        temporal_deltas.append(delta_t)
        
        # Average across all parameters for this peak
        mean_spatial_delta_x = np.mean(spatial_deltas_x) if spatial_deltas_x else np.nan
        mean_spatial_delta_y = np.mean(spatial_deltas_y) if spatial_deltas_y else np.nan
        mean_spatial_delta = (mean_spatial_delta_x + mean_spatial_delta_y) / 2
        
        mean_temporal_delta = np.mean(temporal_deltas) if temporal_deltas else np.nan
        
        peak_metrics[peak_name] = {
            'spatial': {
                'mean_delta': mean_spatial_delta
            },
            'temporal': {
                'mean_delta_t': mean_temporal_delta
            }
        }
    
    return peak_metrics


def compute_smoothness_metrics(
    data: Dict[int, pd.DataFrame],
    peak_names: List[str],
    parameters: List[str]
) -> Dict[str, Dict[str, float]]:
    """
    Compute spatial and temporal smoothness metrics for all peaks and parameters.
    
    Parameters
    ----------
    data : Dict[int, pd.DataFrame]
        Dictionary mapping timestep to DataFrame
    peak_names : List[str]
        List of peak names
    parameters : List[str]
        List of parameter names: ['center', 'height', 'width']
        
    Returns
    -------
    Dict[str, Dict[str, float]]
        Nested dictionary with metrics:
        {
            'spatial': {'mean_delta_x': float, 'mean_delta_y': float},
            'temporal': {'mean_delta_t': float}
        }
        Values are averaged across all peaks and parameters
    """
    n_timesteps = len(data)
    n_spatial = 30 * 30
    
    # Storage for spatial gradients (per timestep)
    spatial_deltas_x = []
    spatial_deltas_y = []
    
    # Storage for temporal gradients (per spatial location)
    temporal_deltas = []
    
    # Process each peak and parameter
    for peak_name in peak_names:
        for param in parameters:
            col_name = f"{peak_name} {param}"
            
            # Check if column exists
            if col_name not in data[0].columns:
                logger.debug(f"Column {col_name} not found, skipping")
                continue
            
            # Extract parameter values across all timesteps
            # Shape: (n_timesteps, 30, 30)
            param_cube = np.zeros((n_timesteps, 30, 30))
            mask_cube = np.zeros((n_timesteps, 30, 30), dtype=bool)
            
            for t, df in data.items():
                # Reshape to 30x30 grid
                values = df[col_name].values
                mask = (values != 0.0) & ~np.isnan(values)
                
                param_cube[t] = values.reshape(30, 30)
                mask_cube[t] = mask.reshape(30, 30)
            
            # Compute spatial gradients for each timestep
            for t in range(n_timesteps):
                delta_x, delta_y = compute_spatial_gradients(
                    param_cube[t], mask_cube[t]
                )
                if not np.isnan(delta_x):
                    spatial_deltas_x.append(delta_x)
                if not np.isnan(delta_y):
                    spatial_deltas_y.append(delta_y)
            
            # Compute temporal gradients for each spatial location
            for y in range(30):
                for x in range(30):
                    param_series = param_cube[:, y, x]
                    mask_series = mask_cube[:, y, x]
                    
                    delta_t = compute_temporal_gradients(param_series, mask_series)
                    if not np.isnan(delta_t):
                        temporal_deltas.append(delta_t)
    
    # Average across all peaks, parameters, timesteps, and locations
    mean_spatial_delta_x = np.mean(spatial_deltas_x) if spatial_deltas_x else np.nan
    mean_spatial_delta_y = np.mean(spatial_deltas_y) if spatial_deltas_y else np.nan
    mean_spatial_delta = (mean_spatial_delta_x + mean_spatial_delta_y) / 2
    
    mean_temporal_delta = np.mean(temporal_deltas) if temporal_deltas else np.nan
    
    return {
        'spatial': {
            'mean_delta_x': mean_spatial_delta_x,
            'mean_delta_y': mean_spatial_delta_y,
            'mean_delta': mean_spatial_delta
        },
        'temporal': {
            'mean_delta_t': mean_temporal_delta
        }
    }


def main():
    """Main function to compute smoothness metrics for all methods and regions."""
    parser = argparse.ArgumentParser(
        description="Evaluate spatial and temporal smoothness of peak parameters"
    )
    parser.add_argument(
        '--parameter',
        type=str,
        choices=['height', 'width', 'center', 'all'],
        default='all',
        help='Parameter to evaluate smoothness for: height, width, center, or all (default: all)'
    )
    parser.add_argument(
        '--by-peaks',
        action='store_true',
        help='Evaluate smoothness separately for each peak, creating separate CSV files per region'
    )
    
    args = parser.parse_args()
    
    base_dir = Path(__file__).parent.parent
    
    methods = ['bayesian', 'em', 'nmf']
    regions = ['a1g', 'carbon']
    
    # Filter parameters based on argument
    if args.parameter == 'all':
        parameters = ['center', 'height', 'width']
        output_suffix = ''
    else:
        parameters = [args.parameter]
        output_suffix = f'_{args.parameter}'
    
    # Create output directory
    output_dir = base_dir / "output" / "evals"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.by_peaks:
        # Process by peaks - create separate files for each region
        for region in regions:
            # First pass: collect all unique normalized peak names across all methods
            all_normalized_peaks = set()
            method_peak_metrics = {}  # Store metrics per method
            
            for method in methods:
                logger.info(f"Processing {method}/{region}...")
                
                # Load data
                try:
                    data = load_counts_data(method, region, base_dir)
                    if not data:
                        logger.warning(f"No data found for {method}/{region}")
                        continue
                    
                    # Extract peak names from first timestep
                    peak_names = extract_peak_names(data[0])
                    logger.info(f"Found peaks: {peak_names}")
                    
                    # Compute smoothness metrics by peak
                    peak_metrics = compute_smoothness_metrics_by_peak(data, peak_names, parameters)
                    
                    # Normalize peak names and store metrics
                    normalized_metrics = {}
                    for peak_name in peak_names:
                        normalized_name = normalize_peak_name(peak_name)
                        all_normalized_peaks.add(normalized_name)
                        
                        if peak_name in peak_metrics:
                            normalized_metrics[normalized_name] = peak_metrics[peak_name]
                            
                            logger.info(
                                f"{method}/{region}/{peak_name} (normalized: {normalized_name}): "
                                f"spatial={peak_metrics[peak_name]['spatial']['mean_delta']:.4f}, "
                                f"temporal={peak_metrics[peak_name]['temporal']['mean_delta_t']:.4f}"
                            )
                    
                    method_peak_metrics[method] = normalized_metrics
                    
                except Exception as e:
                    logger.error(f"Error processing {method}/{region}: {e}", exc_info=True)
                    continue
            
            # Second pass: build result rows using normalized peak names
            results = []
            sorted_normalized_peaks = sorted(list(all_normalized_peaks))
            
            for method in methods:
                result_row = {'method': method}
                
                if method in method_peak_metrics:
                    for normalized_peak in sorted_normalized_peaks:
                        if normalized_peak in method_peak_metrics[method]:
                            metrics = method_peak_metrics[method][normalized_peak]
                            result_row[f'spatial_smoothness_{normalized_peak}'] = metrics['spatial']['mean_delta']
                            result_row[f'temporal_smoothness_{normalized_peak}'] = metrics['temporal']['mean_delta_t']
                        else:
                            # Method doesn't have this peak
                            result_row[f'spatial_smoothness_{normalized_peak}'] = np.nan
                            result_row[f'temporal_smoothness_{normalized_peak}'] = np.nan
                
                results.append(result_row)
            
            # Create output DataFrame
            if results:
                df_results = pd.DataFrame(results)
                
                # Save to CSV with region suffix
                output_path = output_dir / f"spatial_temporal_smoothness_by-peaks{output_suffix}_{region}.csv"
                df_results.to_csv(output_path, index=False)
                
                logger.info(f"Results saved to {output_path}")
                logger.info(f"\nResults summary for {region}:")
                print(df_results.to_string(index=False))
    
    else:
        # Original behavior - aggregate across all peaks
        results = []
        results_by_region = {region: [] for region in regions}
        
        for method in methods:
            for region in regions:
                logger.info(f"Processing {method}/{region}...")
                
                # Load data
                try:
                    data = load_counts_data(method, region, base_dir)
                    if not data:
                        logger.warning(f"No data found for {method}/{region}")
                        continue
                    
                    # Extract peak names from first timestep
                    peak_names = extract_peak_names(data[0])
                    logger.info(f"Found peaks: {peak_names}")
                    
                    # Compute smoothness metrics
                    metrics = compute_smoothness_metrics(data, peak_names, parameters)
                    
                    # Store results for aggregated file
                    result_entry = {
                        'method': method,
                        'region': region,
                        'spatial_smoothness': metrics['spatial']['mean_delta'],
                        'temporal_smoothness': metrics['temporal']['mean_delta_t']
                    }
                    results.append(result_entry)
                    
                    # Store results for region-specific file (without region column)
                    results_by_region[region].append({
                        'method': method,
                        'spatial_smoothness': metrics['spatial']['mean_delta'],
                        'temporal_smoothness': metrics['temporal']['mean_delta_t']
                    })
                    
                    logger.info(
                        f"{method}/{region}: "
                        f"spatial={metrics['spatial']['mean_delta']:.4f}, "
                        f"temporal={metrics['temporal']['mean_delta_t']:.4f}"
                    )
                    
                except Exception as e:
                    logger.error(f"Error processing {method}/{region}: {e}", exc_info=True)
                    continue
        
        # Create output DataFrame for aggregated file
        df_results = pd.DataFrame(results)
        
        # Save aggregated CSV with appropriate suffix
        output_path = output_dir / f"spatial_temporal_smoothness{output_suffix}.csv"
        df_results.to_csv(output_path, index=False)
        
        logger.info(f"Results saved to {output_path}")
        logger.info("\nResults summary:")
        print(df_results.to_string(index=False))
        
        # Save separate files per region
        for region in regions:
            if results_by_region[region]:
                df_region = pd.DataFrame(results_by_region[region])
                region_output_path = output_dir / f"spatial_temporal_smoothness{output_suffix}_{region}.csv"
                df_region.to_csv(region_output_path, index=False)
                logger.info(f"Results saved to {region_output_path}")


if __name__ == "__main__":
    main()
