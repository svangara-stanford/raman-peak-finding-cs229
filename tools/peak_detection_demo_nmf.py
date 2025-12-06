#!/usr/bin/env python3
"""
NMF/PCA Peak Detection Demo with NMSE Calculation

Similar to peak_detection_demo_withNMSE.py but uses the NMF/PCA baseline method
instead of Bayesian detection. Can run on random spectra or specific file/line combinations.

Creates plots with processed data, detected peaks overlaid, and confidence bars.
Also calculates and prints Normalized Mean Squared Error (NMSE) for each spectrum.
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

from src.preprocessing import preprocess_spectrum
from src.nmf_pca import detect_peaks
from src.priors_io import load_priors
from src.types import PeakResult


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
            raw_spec_padded = np.zeros(len(wavenumbers))
            raw_spec_padded[:len(raw_spec)] = raw_spec
        elif len(raw_spec) > len(wavenumbers):
            raw_spec_padded = raw_spec[:len(wavenumbers)]
        else:
            raw_spec_padded = raw_spec
        
        selected_spectra.append({
            'filename': file_path.name,
            'line_index': line_index,
            'wavenumbers': wavenumbers,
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
    file_path = Path(f"data/{file_number}.txt")
    
    if not file_path.exists():
        raise FileNotFoundError(f"File {file_path} not found")
    
    wavenumbers = np.loadtxt("data/x-scale.txt")
    
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    if line_number >= len(lines):
        raise ValueError(f"Line {line_number} not found in {file_path}. File has {len(lines)} lines.")
    
    line = lines[line_number].strip()
    if ',' in line:
        raw_spec = np.array([float(x.strip()) for x in line.split(',')])
    else:
        raw_spec = np.array([float(x) for x in line.split() if x.strip()])
    
    if len(raw_spec) < len(wavenumbers):
        raw_spec_padded = np.zeros(len(wavenumbers))
        raw_spec_padded[:len(raw_spec)] = raw_spec
    elif len(raw_spec) > len(wavenumbers):
        raw_spec_padded = raw_spec[:len(wavenumbers)]
    else:
        raw_spec_padded = raw_spec
    
    return {
        'filename': f"{file_number}.txt",
        'line_index': line_number,
        'wavenumbers': wavenumbers,
        'raw_spectrum': raw_spec_padded
    }


def prepare_nmf_config(region, method="nmf", model_path=None, mapping_path=None):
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


def reconstruct_model_fit(wavenumbers, peak_results):
    """
    Reconstruct the model fit from PeakResult objects using Lorentzian peaks.
    
    Parameters:
    -----------
    wavenumbers : np.ndarray
        Wavenumber axis
    peak_results : List[PeakResult]
        List of detected peaks
        
    Returns:
    --------
    np.ndarray
        Reconstructed model fit
    """
    model_fit = np.zeros_like(wavenumbers)
    
    for peak in peak_results:
        if peak.present and peak.height > 0 and peak.fwhm > 0:
            # Create Lorentzian peak
            gamma = peak.fwhm / 2.0
            if gamma <= 0:
                continue
            # peak.height is already the height (not area) from NMF detection
            peak_curve = peak.height * (gamma**2) / ((wavenumbers - peak.center)**2 + gamma**2)
            model_fit += peak_curve
    
    return model_fit


def compute_nmse(processed_spectrum, model_fit, wavenumbers=None):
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
    model_fit : np.ndarray
        The model fit from NMF reconstruction (y*)
    wavenumbers : np.ndarray, optional
        Wavenumber axis (for consistency, not used)
        
    Returns:
    --------
    tuple
        (nmse, nmse_std) where:
        - nmse is the normalized mean squared error (computed only over points where y >= 1)
        - nmse_std is the standard deviation of normalized squared errors (over points where y >= 1)
    """
    min_len = min(len(processed_spectrum), len(model_fit))
    y = processed_spectrum[:min_len]
    y_star = model_fit[:min_len]
    
    normalized_errors = np.zeros_like(y)
    
    threshold = 1e-10
    valid_mask = (y >= 1) & (np.abs(y) > threshold)
    
    if not np.any(valid_mask):
        return np.nan, np.nan
    
    normalized_errors[valid_mask] = ((y_star[valid_mask] - y[valid_mask]) / y[valid_mask]) ** 2
    
    nmse = np.mean(normalized_errors[valid_mask])
    nmse_std = np.std(normalized_errors[valid_mask])
    
    return nmse, nmse_std


def create_peak_plot(spectrum_data, processed_spectrum, peak_results, output_path, 
                    priors=None, model_fit=None):
    """
    Create a plot showing processed data with detected peaks overlaid and confidence bars.
    
    Parameters:
    -----------
    spectrum_data : dict
        Dictionary containing spectrum information
    processed_spectrum : np.ndarray
        Processed spectrum data
    peak_results : List[PeakResult]
        List of detected peaks
    output_path : Path
        Path to save the plot
    priors : List[PeakPrior], optional
        List of priors for window visualization
    model_fit : np.ndarray, optional
        The reconstructed model fit
    """
    wavenumbers = spectrum_data['wavenumbers']
    filename = spectrum_data['filename']
    line_index = spectrum_data['line_index']
    
    # Use same color scheme as Bayesian/EM based on expected peak order
    # Colors match: a1g_c=red, a1g_d=green, eg=blue
    color_mapping = {
        'a1g_c': '#e41a1c',
        'a1g_charged': '#e41a1c',
        'a1g_d': '#4daf4a',
        'a1g_discharged': '#4daf4a',
        'eg': '#377eb8',
    }
    # Fallback color palette if peak name doesn't match
    fallback_colors = ['#e41a1c', '#4daf4a', '#377eb8', '#ff7f00', '#984ea3', 
                       '#f781bf', '#a65628', '#999999', '#66c2a5', '#fc8d62']
    
    # Build color dict - try to match expected order first
    peak_names = [p.name for p in peak_results]
    colors = {}
    for i, name in enumerate(peak_names):
        # Try direct mapping first
        if name.lower() in color_mapping:
            colors[name] = color_mapping[name.lower()]
        # Try partial match for variants
        elif 'a1g' in name.lower() and 'charged' in name.lower():
            colors[name] = '#e41a1c'  # red for a1g_c
        elif 'a1g' in name.lower() and ('discharged' in name.lower() or 'd' in name.lower()):
            colors[name] = '#4daf4a'  # green for a1g_d
        elif 'eg' in name.lower():
            colors[name] = '#377eb8'  # blue for eg
        else:
            # Fallback to position-based assignment
            colors[name] = fallback_colors[i % len(fallback_colors)]
    
    fig, ax1 = plt.subplots(1, 1, figsize=(14, 10))
    
    # Plot processed spectrum
    ax1.plot(wavenumbers, processed_spectrum, 'black', linewidth=1.5, alpha=0.8)
    
    # Add shaded background regions for peak windows (if priors provided)
    if priors:
        # Sort priors by expected order for consistent coloring
        prior_order = ['a1g_c', 'a1g_charged', 'a1g_d', 'a1g_discharged', 'eg']
        sorted_priors = sorted(priors, key=lambda p: (
            next((i for i, name in enumerate(prior_order) if name.lower() in p.name.lower()), 999),
            p.name
        ))
        
        for prior in sorted_priors:
            # Get color based on prior name
            if prior.name.lower() in color_mapping:
                color = color_mapping[prior.name.lower()]
            elif 'a1g' in prior.name.lower() and 'charged' in prior.name.lower():
                color = '#e41a1c'  # red
            elif 'a1g' in prior.name.lower() and ('discharged' in prior.name.lower() or prior.name.lower().endswith('_d')):
                color = '#4daf4a'  # green
            elif 'eg' in prior.name.lower():
                color = '#377eb8'  # blue
            else:
                color = colors.get(prior.name, 'gray')
            
            ax1.axvspan(prior.center_min, prior.center_max, alpha=0.15, color=color)
    
    # Plot individual peaks and total fit
    if model_fit is not None:
        total_fit = model_fit
    else:
        total_fit = reconstruct_model_fit(wavenumbers, peak_results)
    
    # Plot individual peak contributions
    for peak in peak_results:
        if peak.present and peak.height > 0 and peak.fwhm > 0:
            gamma = peak.fwhm / 2.0
            if gamma <= 0:
                continue
            peak_curve = peak.height * (gamma**2) / ((wavenumbers - peak.center)**2 + gamma**2)
            color = colors.get(peak.name, 'gray')
            ax1.plot(wavenumbers, peak_curve, color=color, linewidth=2, alpha=0.7)
    
    # Plot total fit
    if np.any(total_fit > 0):
        ax1.plot(wavenumbers, total_fit, 'black', linewidth=2, linestyle='--', alpha=0.8)
    
    # Set axis properties
    wn_min, wn_max = wavenumbers.min(), wavenumbers.max()
    ax1.set_xlim(wn_min - 10, wn_max + 10)
    ax1.set_ylabel('Intensity (a.u.)', fontsize=54, fontweight='bold')
    ax1.set_xlabel('Wavenumber (cm⁻¹)', fontsize=54, fontweight='bold')
    ax1.tick_params(axis='both', which='major', labelsize=45)
    ax1.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def process_single_spectrum(spectrum_data, output_dir, clip_lower, clip_upper,
                          priors, region, method="nmf", plot_index=0, args=None):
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
    priors : List[PeakPrior]
        List of peak priors for the region
    region : str
        Region name ("a1g" or "carbon")
    method : str
        Method name ("nmf" or "pca")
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
    
    # Step 1: Prepare preprocessing config
    preprocessing_cfg = {
        "lower_clip": clip_lower,
        "upper_clip": clip_upper,
    }
    
    # Step 2: Prepare NMF config
    nmf_config = prepare_nmf_config(region, method=method)
    config = {
        "preprocessing": preprocessing_cfg,
        **nmf_config,
    }
    
    # Step 3: Run NMF peak detection
    try:
        peak_results = detect_peaks(wavenumbers, raw_spectrum, priors, config)
    except Exception as e:
        print(f"Error during detection: {e}")
        return False, np.nan, np.nan
    
    # Step 4: Get processed spectrum for NMSE calculation
    try:
        processed_result = preprocess_spectrum(wavenumbers, raw_spectrum, preprocessing_cfg)
        if isinstance(processed_result, tuple) and len(processed_result) == 2:
            clipped_w, processed_spectrum = processed_result
        else:
            mask = (wavenumbers >= clip_lower) & (wavenumbers <= clip_upper)
            clipped_w = wavenumbers[mask]
            processed_spectrum = np.asarray(processed_result, dtype=np.float32)
        
        if len(processed_spectrum) != len(clipped_w):
            min_len = min(len(processed_spectrum), len(clipped_w))
            processed_spectrum = processed_spectrum[:min_len]
            clipped_w = clipped_w[:min_len]
    except Exception as e:
        print(f"Error during preprocessing: {e}")
        return False, np.nan, np.nan
    
    # Step 5: Reconstruct model fit and compute NMSE
    try:
        model_fit = reconstruct_model_fit(clipped_w, peak_results)
        nmse, nmse_std = compute_nmse(processed_spectrum, model_fit, wavenumbers=clipped_w)
    except Exception as e:
        print(f"Error computing NMSE: {e}")
        nmse, nmse_std = np.nan, np.nan
    
    # Step 6: Create plot (skip if --no-plots is set)
    if args and args.no_plots:
        return True, nmse, nmse_std
    
    try:
        output_name = f"nmf_peak_detection_{plot_index:03d}_{spectrum_data['filename'].replace('.txt', '')}_line{spectrum_data['line_index']}.png"
        output_path = output_dir / output_name
        
        plot_spectrum_data = spectrum_data.copy()
        plot_spectrum_data['wavenumbers'] = clipped_w
        
        create_peak_plot(plot_spectrum_data, processed_spectrum, peak_results, output_path, 
                        priors=priors, model_fit=model_fit)
        
        return True, nmse, nmse_std
        
    except Exception as e:
        print(f"Error creating plot: {e}")
        return False, nmse, nmse_std


def main():
    """Main function for NMF peak detection demo with NMSE calculation."""
    parser = argparse.ArgumentParser(
        description="NMF/PCA Peak Detection Demo with NMSE Calculation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process random spectra for A1g region (default)
  python tools/peak_detection_demo_nmf.py --region a1g
  
  # Process random spectra for Carbon region
  python tools/peak_detection_demo_nmf.py --region carbon
  
  # Process specific file and line
  python tools/peak_detection_demo_nmf.py --region a1g --file 50 --line 114
  
  # Process multiple specific spectra
  python tools/peak_detection_demo_nmf.py --region a1g --file 50 --line 114 --file 101 --line 759
  
  # Process random spectra with custom count
  python tools/peak_detection_demo_nmf.py --region a1g --random 5
  
  # Use PCA instead of NMF
  python tools/peak_detection_demo_nmf.py --region a1g --method pca
  
  # Skip plot creation and only generate CSV
  python tools/peak_detection_demo_nmf.py --region a1g --random 5 --no-plots
        """
    )
    
    parser.add_argument('--region', type=str, required=True, choices=['a1g', 'carbon'],
                       help='Spectral region (a1g or carbon)')
    parser.add_argument('--method', type=str, default='nmf', choices=['nmf', 'pca'],
                       help='Decomposition method (nmf or pca, default: nmf)')
    parser.add_argument('--file', type=int, action='append', 
                       help='File number to process (e.g., 50 for data/50.txt)')
    parser.add_argument('--line', type=int, action='append',
                       help='Line number within the file')
    parser.add_argument('--random', type=int, default=8,
                       help='Number of random spectra to process (default: 8)')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed for reproducible results (default: None)')
    parser.add_argument('--output-dir', type=str, default='output/plots',
                       help='Output directory for plots (default: output/plots)')
    parser.add_argument('--no-plots', action='store_true',
                       help='Skip plot creation and only generate CSV output')
    parser.add_argument('--lower-clip', '--lower_clip', type=float, default=None,
                       help='Lower bound of x-axis clipping window in cm⁻¹ (default: 200 for a1g, 800 for carbon)')
    parser.add_argument('--upper-clip', '--upper_clip', type=float, default=None,
                       help='Upper bound of x-axis clipping window in cm⁻¹ (default: 800 for a1g, 2000 for carbon)')
    
    args = parser.parse_args()
    
    # Determine clip window based on region if not provided
    if args.lower_clip is None or args.upper_clip is None:
        # Default clip windows for regions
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
    
    # Load priors for the region
    priors = load_priors(args.region)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Create nmf_plots subdirectory for plots
    plots_dir = output_dir / "nmf_plots"
    plots_dir.mkdir(exist_ok=True, parents=True)
    
    # Store NMSE results for CSV output
    nmse_results = []
    
    if args.file and args.line:
        # Process specific file/line combinations
        if len(args.file) != len(args.line):
            print("Error: --file and --line must have the same number of arguments")
            return
        
        for i, (file_num, line_num) in enumerate(zip(args.file, args.line)):
            try:
                spectrum_data = load_specific_spectrum(file_num, line_num)
                success, nmse, nmse_std = process_single_spectrum(
                    spectrum_data, plots_dir, clip_lower, clip_upper,
                    priors, args.region, method=args.method, plot_index=i, args=args
                )
                
                nmse_results.append({
                    'spectrum_num': i + 1,
                    'nmse': nmse,
                    'nmse_std': nmse_std
                })
                
            except Exception as e:
                print(f"Error processing file {file_num}, line {line_num}: {e}")
                nmse_results.append({
                    'spectrum_num': i + 1,
                    'nmse': np.nan,
                    'nmse_std': np.nan
                })
        
    else:
        # Process random spectra
        if args.seed is not None:
            random.seed(args.seed)
        
        selected_spectra = load_random_spectra(num_spectra=args.random)
        
        for i, spectrum_data in enumerate(selected_spectra):
            success, nmse, nmse_std = process_single_spectrum(
                spectrum_data, plots_dir, clip_lower, clip_upper,
                priors, args.region, method=args.method, plot_index=i, args=args
            )
            nmse_results.append({
                'spectrum_num': i + 1,
                'nmse': nmse,
                'nmse_std': nmse_std
            })
    
    # Write NMSE results to CSV file
    if nmse_results:
        csv_path = output_dir / f"nmf_nmse_results_{args.region}.csv"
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
        
        print(f"\nNMSE results saved to {csv_path}")


if __name__ == "__main__":
    main()

