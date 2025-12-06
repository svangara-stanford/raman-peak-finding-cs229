#!/usr/bin/env python3
"""
Peak Detection Demo with Updated Preprocessing and NMSE Calculation
Can run on random spectra or specific file/line combinations via command line arguments.
Creates plots with processed data, three peaks overlaid, and confidence bars.
Also calculates and prints Normalized Mean Squared Error (NMSE) for each spectrum.

MCMC Optimization: This demo now uses optimized parameters (500 iterations, 200 burn-in)
for approximately 2x speedup while maintaining accuracy. Early stopping provides
additional 1.5-2x speedup on convergence for 3-4x total speedup.
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import random
import csv

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

# Import the updated preprocessing and peak detection functions
from src.preprocessing import preprocess_spectrum
from src.peak_detection_bayes import detect_peaks
from src.cli_args import add_priors_arg, add_clip_args, resolve_priors_path, parse_clip_window
from src.priors_io import load_end_members_csv, priors_rows_to_windows


def load_random_spectra(data_dir="data", num_spectra=8, exclude_files=["x-scale.txt", "end members.xlsx"]):
    """
    Load a random set of spectra from the data folder.
    
    Parameters:
    -----------
    data_dir : str
        Directory containing spectrum files
    num_spectra : int
        Number of random spectra to select
    exclude_files : list
        Files to exclude from selection
        
    Returns:
    --------
    list of dicts with spectrum information
    """
    data_path = Path(data_dir)
    
    # Get all .txt files, excluding specified files
    spectrum_files = [f for f in data_path.glob("*.txt") 
                     if f.name not in exclude_files and f.name != "x-scale.txt"]
    
    if not spectrum_files:
        raise ValueError("No spectrum files found in data directory")
    
    # Load wavenumbers once
    wavenumbers = np.loadtxt("data/x-scale.txt")
    
    selected_spectra = []
    
    for _ in range(num_spectra):
        # Randomly select a file
        file_path = random.choice(spectrum_files)
        
        # Read the file to count lines
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        # Randomly select a line (spectrum)
        line_index = random.randint(0, len(lines) - 1)
        
        # Parse the selected spectrum
        line = lines[line_index].strip()
        if ',' in line:
            raw_spec = np.array([float(x.strip()) for x in line.split(',')])
        else:
            raw_spec = np.array([float(x) for x in line.split() if x.strip()])
        
        # Ensure spectrum matches the full wavenumber axis length
        if len(raw_spec) < len(wavenumbers):
            # Pad the spectrum with zeros if it's too short
            raw_spec_padded = np.zeros(len(wavenumbers))
            raw_spec_padded[:len(raw_spec)] = raw_spec
        elif len(raw_spec) > len(wavenumbers):
            # Truncate if it's too long
            raw_spec_padded = raw_spec[:len(wavenumbers)]
        else:
            raw_spec_padded = raw_spec
        
        selected_spectra.append({
            'filename': file_path.name,
            'line_index': line_index,
            'wavenumbers': wavenumbers,  # Use full wavenumber axis
            'raw_spectrum': raw_spec_padded
        })
    
    return selected_spectra


def load_specific_spectrum(file_number, line_number):
    """
    Load a specific spectrum from a given file number and line number.
    
    Parameters:
    -----------
    file_number : int
        File number (e.g., 50 for data/50.txt)
    line_number : int
        Line number within the file
        
    Returns:
    --------
    dict
        Dictionary with spectrum information
    """
    # Construct file path
    file_path = Path(f"data/{file_number}.txt")
    
    if not file_path.exists():
        raise FileNotFoundError(f"File {file_path} not found")
    
    # Load wavenumbers
    wavenumbers = np.loadtxt("data/x-scale.txt")
    
    # Read the specific line
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    if line_number >= len(lines):
        raise ValueError(f"Line {line_number} not found in {file_path}. File has {len(lines)} lines.")
    
    # Parse the selected spectrum
    line = lines[line_number].strip()
    if ',' in line:
        raw_spec = np.array([float(x.strip()) for x in line.split(',')])
    else:
        raw_spec = np.array([float(x) for x in line.split() if x.strip()])
    
    # Ensure spectrum matches the full wavenumber axis length
    if len(raw_spec) < len(wavenumbers):
        # Pad the spectrum with zeros if it's too short
        raw_spec_padded = np.zeros(len(wavenumbers))
        raw_spec_padded[:len(raw_spec)] = raw_spec
    elif len(raw_spec) > len(wavenumbers):
        # Truncate if it's too long
        raw_spec_padded = raw_spec[:len(wavenumbers)]
    else:
        raw_spec_padded = raw_spec
    
    return {
        'filename': f"{file_number}.txt",
        'line_index': line_number,
        'wavenumbers': wavenumbers,  # Use full wavenumber axis
        'raw_spectrum': raw_spec_padded
    }


def run_peak_detection(wavenumbers, processed_spectrum, windows_dict=None, fast_mode=True, args=None):
    """
    Run Bayesian peak detection on the processed spectrum.
    
    Parameters:
    -----------
    wavenumbers : np.ndarray
        Wavenumber axis
    processed_spectrum : np.ndarray
        Preprocessed intensity values
    windows_dict : Dict, optional
        Dictionary mapping peak names to PeakWindow objects
    fast_mode : bool
        Whether to use fast MCMC parameters
    args : argparse.Namespace
        Command line arguments
        
    Returns:
    --------
    tuple
        (peaks, model_fit, individual_peaks) where:
        - peaks is a list of detected peaks
        - model_fit is the actual fitted curve
        - individual_peaks is a dict of individual peak contributions
    """
    if fast_mode:
        # Use optimized fast parameters for demo purposes (3-4x total speedup)
        # Add two-stage detection for additional 3-5x speedup if enabled
        detection_kwargs = {
            'n_iter': 500, 
            'burn_in': 200, 
            'thin': 5, 
            'seed': 123,
            'enable_early_stopping': True,
            'use_two_stage': args.two_stage if args else False,
            'return_model_fit': True
        }
        
        # Pass windows if provided
        if windows_dict:
            detection_kwargs['windows'] = windows_dict
        
        if args and args.two_stage:
            detection_kwargs['fast_screening_thresholds'] = {
                'height_threshold': None,  # Auto-calculate
                'prominence_threshold': None,  # Auto-calculate
                'distance_threshold': 10
            }
        
        result = detect_peaks(wavenumbers, processed_spectrum, **detection_kwargs)
    else:
        # Use default parameters for highest quality
        kwargs = {'return_model_fit': True}
        if windows_dict:
            kwargs['windows'] = windows_dict
        result = detect_peaks(wavenumbers, processed_spectrum, **kwargs)
    
    return result


def match_peaks_to_targets(peaks, windows_dict):
    """
    Match detected peaks to target peaks based on their actual positions.
    
    Now supports N peaks dynamically from priors configuration.
    
    Parameters:
    -----------
    peaks : list
        List of detected peaks
    windows_dict : Dict
        Dictionary mapping peak names to PeakWindow objects
        
    Returns:
    --------
    dict
        Dictionary with matched peaks for each target
    """
    # Define the expected windows from windows_dict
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
    # This handles cases where peaks might be slightly outside their expected windows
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


def compute_nmse(processed_spectrum, model_fit, wavenumbers=None, matched_peaks=None):
    """
    Compute Normalized Mean Squared Error (NMSE) between processed spectrum and model fit.
    
    NMSE = mean(((y* - y) / y)^2) where:
    - y is the preprocessed value (processed_spectrum)
    - y* is the sum of discovered peaks (model_fit)
    - Only computed for points where y >= 1
    - Points where y < 1 contribute 0 to the error
    
    Parameters:
    -----------
    processed_spectrum : np.ndarray
        Preprocessed intensity values (y)
    model_fit : np.ndarray or None
        The model fit from Bayesian engine (y*). If None, will reconstruct from matched_peaks.
    wavenumbers : np.ndarray, optional
        Wavenumber axis (needed if model_fit is None and we need to reconstruct)
    matched_peaks : dict, optional
        Dictionary with matched peaks (needed if model_fit is None)
        
    Returns:
    --------
    tuple
        (nmse, nmse_std) where:
        - nmse is the normalized mean squared error (computed only over points where y >= 1)
        - nmse_std is the standard deviation of normalized squared errors (over points where y >= 1)
    """
    # If model_fit is None, reconstruct it from matched peaks
    if model_fit is None:
        if matched_peaks is None or wavenumbers is None:
            raise ValueError("Either model_fit or (matched_peaks and wavenumbers) must be provided")
        
        # Reconstruct total fit from peaks
        model_fit = np.zeros_like(wavenumbers)
        for peak_name, peak in matched_peaks.items():
            if peak is not None:
                # Create properly scaled peak using area-parameterized values
                gamma = peak.width / 2
                # Convert area to height for proper scaling
                peak_height = peak.height / (np.pi * gamma)
                # Create the peak curve
                peak_curve = peak_height * (gamma**2) / ((wavenumbers - peak.center)**2 + gamma**2)
                model_fit += peak_curve
    
    # Ensure arrays have the same length
    min_len = min(len(processed_spectrum), len(model_fit))
    y = processed_spectrum[:min_len]
    y_star = model_fit[:min_len]
    
    # Initialize normalized errors to zero
    normalized_errors = np.zeros_like(y)
    
    # Only compute NMSE where y >= 1 and y > threshold (to avoid division by zero)
    # Points where y < 1 will have error = 0
    threshold = 1e-10
    valid_mask = (y >= 1) & (np.abs(y) > threshold)
    
    if not np.any(valid_mask):
        # If no valid points (all y < 1 or all zero), return NaN
        return np.nan, np.nan
    
    # Compute normalized squared errors only for valid points: ((y* - y) / y)^2
    # Points where y < 1 remain 0
    normalized_errors[valid_mask] = ((y_star[valid_mask] - y[valid_mask]) / y[valid_mask]) ** 2
    
    # Compute NMSE (mean of normalized squared errors over valid points only)
    nmse = np.mean(normalized_errors[valid_mask])
    
    # Compute standard deviation of normalized squared errors over valid points only
    nmse_std = np.std(normalized_errors[valid_mask])
    
    return nmse, nmse_std


def create_peak_plot(spectrum_data, processed_spectrum, matched_peaks, output_path, 
                    windows_dict=None, model_fit=None, individual_peaks=None):
    """
    Create a plot showing processed data with N peaks overlaid and confidence bars.
    
    Now supports dynamic number of peaks based on priors configuration.
    
    Parameters:
    -----------
    spectrum_data : dict
        Dictionary containing spectrum information
    processed_spectrum : np.ndarray
        Processed spectrum data
    matched_peaks : dict
        Dictionary with matched peaks for each target
    output_path : Path
        Path to save the plot
    windows_dict : dict, optional
        Dictionary mapping peak names to PeakWindow objects
    model_fit : np.ndarray, optional
        The actual model fit from the Bayesian engine
    individual_peaks : dict, optional
        Dictionary of individual peak contributions from the Bayesian engine
    """
    wavenumbers = spectrum_data['wavenumbers']
    filename = spectrum_data['filename']
    line_index = spectrum_data['line_index']
    
    # Generate dynamic colors for N peaks using more distinct colors
    # Using a carefully selected palette that's distinguishable
    color_palette = ['#e41a1c', '#4daf4a', '#ff7f00', '#377eb8', '#984ea3', 
                     '#f781bf', '#a65628', '#999999', '#66c2a5', '#fc8d62']
    # Names: red, green, orange, blue, purple, pink, brown, gray, teal, coral
    
    peak_names_list = list(matched_peaks.keys())
    colors = {name: color_palette[i % len(color_palette)] for i, name in enumerate(peak_names_list)}
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), 
                                   gridspec_kw={'height_ratios': [3, 1]})
    
    # Plot 1: Processed spectrum with fitted peaks
    
    ax1.plot(wavenumbers, processed_spectrum, 'blue', linewidth=1.5, 
             label='Processed Spectrum', alpha=0.8)
    
    # Add shaded background regions for ALL peak windows (if windows_dict provided)
    # This ensures we see N windows for N peaks in the CSV
    if windows_dict:
        for peak_name, window in windows_dict.items():
            color = colors.get(peak_name, 'gray')
            ax1.axvspan(window.mu_min, window.mu_max, alpha=0.15, color=color, 
                       label=f'{peak_name} window')
    
    # If we have the actual model fit and individual peaks, use them
    if model_fit is not None and individual_peaks is not None:
        # Plot individual peak contributions from the Bayesian engine
        for peak_name, peak in matched_peaks.items():
            if peak is not None and peak.meta.get('name') in individual_peaks:
                peak_curve = individual_peaks[peak.meta['name']]
                color = colors.get(peak_name, 'gray')
                label = f"{peak_name} (conf: {peak.confidence:.3f})"
                ax1.plot(wavenumbers, peak_curve, color=color, linewidth=2, label=label, alpha=0.7)
        
        ax1.plot(wavenumbers, model_fit, 'black', linewidth=2, linestyle='--',
                 label='Total Fit', alpha=0.8)
        
    else:
        # Fallback: manually reconstruct peaks (less accurate)
        total_fit = np.zeros_like(wavenumbers)
        
        for peak_name, peak in matched_peaks.items():
            if peak is not None:
                # Create properly scaled peak using area-parameterized values
                # The peak.height field contains the AREA, not the height
                gamma = peak.width / 2
                
                # Convert area to height for proper scaling
                # For Lorentzian: Area = π * γ * H, so H = Area / (π * γ)
                peak_height = peak.height / (np.pi * gamma)
                
                # Create the peak curve with proper height scaling
                peak_curve = peak_height * (gamma**2) / ((wavenumbers - peak.center)**2 + gamma**2)
                
                color = colors.get(peak_name, 'gray')
                label = f"{peak_name} (conf: {peak.confidence:.3f})"
                ax1.plot(wavenumbers, peak_curve, color=color, linewidth=2, label=label)
                
                total_fit += peak_curve
        
        # Plot manually reconstructed total fit
        if np.any(total_fit > 0):
            ax1.plot(wavenumbers, total_fit, 'black', linewidth=2, linestyle='--', 
                    label='Total Fit (Manual)', alpha=0.8)
    
    # Set axis properties for plot 1 (dynamic x-limits based on wavenumber range)
    wn_min, wn_max = wavenumbers.min(), wavenumbers.max()
    ax1.set_xlim(wn_min - 10, wn_max + 10)
    ax1.set_ylabel('Intensity', fontsize=12)
    ax1.set_title(f'Peak Detection Results: {filename} - Line {line_index}', 
                  fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Confidence bar chart (dynamic for N peaks)
    # Sort peaks by center position (low to high wavenumber)
    peak_data = []
    for peak_name in peak_names_list:
        peak = matched_peaks.get(peak_name)
        if peak is not None:
            center = peak.center
            confidence = peak.confidence
        else:
            # For undetected peaks, use the window center for sorting
            if windows_dict and peak_name in windows_dict:
                window = windows_dict[peak_name]
                center = (window.mu_min + window.mu_max) / 2
            else:
                center = 0  # Fallback
            confidence = 0.0
        
        peak_data.append({
            'name': peak_name,
            'center': center,
            'confidence': confidence,
            'color': colors.get(peak_name, 'gray')
        })
    
    # Sort by center position
    peak_data_sorted = sorted(peak_data, key=lambda x: x['center'])
    
    # Extract sorted data for plotting
    sorted_names = [p['name'] for p in peak_data_sorted]
    confidences = [p['confidence'] for p in peak_data_sorted]
    colors_list = [p['color'] for p in peak_data_sorted]
    
    # Create bar chart
    bars = ax2.bar(sorted_names, confidences, color=colors_list, alpha=0.7, edgecolor='black')
    
    # Customize bar chart
    ax2.set_ylabel('Confidence', fontsize=12)
    ax2.set_title('Peak Detection Confidence (ordered by position)', fontsize=12, fontweight='bold')
    ax2.set_ylim(0, 1.1)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, conf in zip(bars, confidences):
        if conf > 0:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{conf:.3f}', ha='center', va='bottom', fontsize=10)
    
    # Set x-axis labels with proper tick positioning
    ax2.set_xticks(range(len(sorted_names)))
    # Format labels with line breaks for readability
    display_labels = [name.replace('_', '\n') for name in sorted_names]
    ax2.set_xticklabels(display_labels, fontsize=10)
    
    # Add statistics text box
    n_peaks = len(peak_names_list)
    stats_text = f"Processed range: {processed_spectrum.min():.2f} to {processed_spectrum.max():.2f}\n"
    stats_text += f"Peaks detected: {sum(1 for p in matched_peaks.values() if p is not None)}/{n_peaks}"
    
    ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes, 
             verticalalignment='top', fontsize=10, 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    # Save plot
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def process_single_spectrum(spectrum_data, output_dir, clip_lower, clip_upper,
                          windows_dict, plot_index=0, args=None):
    """
    Process a single spectrum and optionally create its peak detection plot.
    Also computes NMSE values.
    
    Parameters:
    -----------
    spectrum_data : dict
        Dictionary containing spectrum information
    output_dir : Path
        Output directory for plots (if plots are enabled)
    clip_lower : float
        Lower bound for clipping window
    clip_upper : float
        Upper bound for clipping window
    windows_dict : Dict
        Dictionary mapping peak names to PeakWindow objects
    plot_index : int
        Index for naming the plot
    args : argparse.Namespace
        Command line arguments (if args.no_plots is True, plots are skipped)
        
    Returns:
    --------
    tuple
        (success, nmse, nmse_std) where:
        - success is True if successful, False otherwise
        - nmse is the normalized mean squared error
        - nmse_std is the standard deviation of normalized squared errors
    """
    wavenumbers = spectrum_data['wavenumbers']
    raw_spectrum = spectrum_data['raw_spectrum']
    
    # Step 1: Apply preprocessing with configurable clipping
    try:
        processed_spectrum = preprocess_spectrum(wavenumbers, raw_spectrum,
                                                clip_lower=clip_lower, clip_upper=clip_upper)
        
        # Get the clipped wavenumber range that matches the processed spectrum
        mask = (wavenumbers >= clip_lower) & (wavenumbers <= clip_upper)
        clipped_wavenumbers = wavenumbers[mask]
        
        # Ensure the processed spectrum and clipped wavenumbers have the same length
        if len(processed_spectrum) != len(clipped_wavenumbers):
            # Use the shorter length
            min_len = min(len(processed_spectrum), len(clipped_wavenumbers))
            processed_spectrum = processed_spectrum[:min_len]
            clipped_wavenumbers = clipped_wavenumbers[:min_len]
        
    except Exception as e:
        return False, np.nan, np.nan
    
    # Step 2: Run Bayesian peak detection
    try:
        # Pass windows_dict to peak detection
        peaks, model_fit, individual_peaks = run_peak_detection(clipped_wavenumbers, processed_spectrum,
                                                               windows_dict=windows_dict,
                                                               fast_mode=True, args=args)
    except Exception as e:
        return False, np.nan, np.nan
    
    # Step 3: Match peaks to targets
    matched_peaks = match_peaks_to_targets(peaks, windows_dict)
    
    # Step 4: Compute NMSE
    try:
        nmse, nmse_std = compute_nmse(processed_spectrum, model_fit, 
                                     wavenumbers=clipped_wavenumbers, 
                                     matched_peaks=matched_peaks)
    except Exception as e:
        nmse, nmse_std = np.nan, np.nan
    
    # Step 5: Create plot (skip if --no-plots is set)
    if args and args.no_plots:
        # Skip plot creation, just return success with NMSE values
        return True, nmse, nmse_std
    
    try:
        output_name = f"peak_detection_{plot_index:03d}_{spectrum_data['filename'].replace('.txt', '')}_line{spectrum_data['line_index']}.png"
        output_path = output_dir / output_name
        
        # Update the spectrum_data with clipped wavenumbers for plotting
        plot_spectrum_data = spectrum_data.copy()
        plot_spectrum_data['wavenumbers'] = clipped_wavenumbers
        
        create_peak_plot(plot_spectrum_data, processed_spectrum, matched_peaks, output_path, 
                        windows_dict=windows_dict, model_fit=model_fit, individual_peaks=individual_peaks)
        
        return True, nmse, nmse_std
        
    except Exception as e:
        return False, nmse, nmse_std


def main():
    """Main function for peak detection demo with NMSE calculation."""
    parser = argparse.ArgumentParser(
        description="Peak Detection Demo with Updated Preprocessing, Two-Stage Detection, and NMSE Calculation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process random spectra (default behavior)
  python tools/peak_detection_demo_withNMSE.py
  
  # Process specific file and line
  python tools/peak_detection_demo_withNMSE.py --file 50 --line 114
  
  # Process multiple specific spectra
  python tools/peak_detection_demo_withNMSE.py --file 50 --line 114 --file 101 --line 759
  
  # Process random spectra with custom count
  python tools/peak_detection_demo_withNMSE.py --random 5
  
  # Process random spectra with reproducible seed
  python tools/peak_detection_demo_withNMSE.py --random 5 --seed 123
  
  # Enable two-stage detection for 3-5x speedup
  python tools/peak_detection_demo_withNMSE.py --random 5 --two-stage
  
  # Process random spectra with true randomness (different each run)
  python tools/peak_detection_demo_withNMSE.py --random 5
  
  # Skip plot creation and only generate CSV
  python tools/peak_detection_demo_withNMSE.py --random 5 --no-plots
        """
    )
    
    parser.add_argument('--file', type=int, action='append', 
                       help='File number to process (e.g., 50 for data/50.txt)')
    parser.add_argument('--line', type=int, action='append',
                       help='Line number within the file')
    parser.add_argument('--random', type=int, default=8,
                       help='Number of random spectra to process (default: 8)')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed for reproducible results (default: None for true randomness)')
    parser.add_argument('--output-dir', type=str, default='output/plots',
                       help='Output directory for plots (default: output/plots)')
    parser.add_argument('--two-stage', action='store_true',
                       help='Enable two-stage detection for 3-5x speedup')
    parser.add_argument('--fast-mode', action='store_true', default=True,
                       help='Use fast mode for Bayesian detection (default: True)')
    parser.add_argument('--no-plots', action='store_true',
                       help='Skip plot creation and only generate CSV output')
    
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
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Store NMSE results for CSV output
    nmse_results = []
    
    if args.file and args.line:
        # Process specific file/line combinations
        if len(args.file) != len(args.line):
            return
        
        for i, (file_num, line_num) in enumerate(zip(args.file, args.line)):
            try:
                spectrum_data = load_specific_spectrum(file_num, line_num)
                success, nmse, nmse_std = process_single_spectrum(spectrum_data, output_dir,
                                                                 clip.lower, clip.upper, windows_dict, i, args)
                
                # Always add results (with N/A if failed)
                nmse_results.append({
                    'spectrum_num': i + 1,
                    'nmse': nmse,
                    'nmse_std': nmse_std
                })
                
            except Exception as e:
                # Add failed result with N/A values
                nmse_results.append({
                    'spectrum_num': i + 1,
                    'nmse': np.nan,
                    'nmse_std': np.nan
                })
                continue
        
    else:
        # Process random spectra
        # Set random seed if specified
        if args.seed is not None:
            random.seed(args.seed)
        
        # Load random spectra
        selected_spectra = load_random_spectra(num_spectra=args.random)
        
        # Process each spectrum - always add results (with N/A if failed)
        for i, spectrum_data in enumerate(selected_spectra):
            success, nmse, nmse_std = process_single_spectrum(spectrum_data, output_dir,
                                                            clip.lower, clip.upper, windows_dict, i, args)
            nmse_results.append({
                'spectrum_num': i + 1,
                'nmse': nmse,
                'nmse_std': nmse_std
            })
    
    # Write NMSE results to CSV file
    if nmse_results:
        csv_path = output_dir / "nmse_results.csv"
        with open(csv_path, 'w', newline='') as csvfile:
            fieldnames = ['spectra #', 'NMSE average', 'NMSE st dev']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for result in nmse_results:
                if not np.isnan(result['nmse']):
                    writer.writerow({
                        'spectra #': result['spectrum_num'],
                        'NMSE average': f"{result['nmse']:.6f}",
                        'NMSE st dev': f"{result['nmse_std']:.6f}"
                    })
                else:
                    writer.writerow({
                        'spectra #': result['spectrum_num'],
                        'NMSE average': 'N/A',
                        'NMSE st dev': 'N/A'
                    })


if __name__ == "__main__":
    main()

