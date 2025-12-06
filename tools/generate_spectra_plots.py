#!/usr/bin/env python3
"""
Generate Spectra Plots Script

This script takes left and right wavenumber bounds as arguments, then selects 10 random 
spectra from the data/ folder and plots those spectra within the specified wavenumber 
bounds, saving each as a separate PNG file.

Similar to peak_detection_demo.py but without the peak detection part - just pure 
spectrum visualization within the specified wavenumber range.
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.signal import savgol_filter
import random

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

# Import preprocessing functions
from src.preprocessing import preprocess_spectrum


def load_specific_spectrum(filename, line_number, data_dir="data"):
    """
    Load a specific spectrum from a given filename and line number.
    
    Parameters:
    -----------
    filename : str
        Filename (e.g., "59.txt")
    line_number : int
        Line number within the file (0-indexed)
    data_dir : str
        Directory containing spectrum files
        
    Returns:
    --------
    dict
        Dictionary with spectrum information
    """
    # Construct file path
    file_path = Path(data_dir) / filename
    
    if not file_path.exists():
        raise FileNotFoundError(f"File {file_path} not found")
    
    # Load wavenumbers
    wavenumbers = np.loadtxt(Path(data_dir) / "x-scale.txt")
    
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
        'filename': filename,
        'line_index': line_number,
        'wavenumbers': wavenumbers,  # Use full wavenumber axis
        'raw_spectrum': raw_spec_padded
    }


def load_random_spectra(data_dir="data", num_spectra=10, exclude_files=["x-scale.txt", "end members.xlsx"]):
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


def calculate_global_y_limits(selected_spectra, left_bound, right_bound, enable_preprocessing=True):
    """
    Calculate global y-axis limits across all spectra for consistent scaling.
    
    Parameters:
    -----------
    selected_spectra : list
        List of spectrum data dictionaries
    left_bound : float
        Left wavenumber bound
    right_bound : float
        Right wavenumber bound
    enable_preprocessing : bool
        Whether preprocessing is enabled
        
    Returns:
    --------
    tuple
        (ymin, ymax) tuple for global y-axis limits
    """
    all_intensities = []
    
    for spectrum_data in selected_spectra:
        wavenumbers = spectrum_data['wavenumbers']
        raw_spectrum = spectrum_data['raw_spectrum']
        
        # Apply preprocessing if enabled
        if enable_preprocessing:
            try:
                processed_spectrum = preprocess_spectrum(wavenumbers, raw_spectrum,
                                                         clip_lower=left_bound, clip_upper=right_bound)
                all_intensities.extend(processed_spectrum)
            except Exception:
                # If preprocessing fails, use raw spectrum
                filtered_wavenumbers, filtered_raw_spectrum = filter_spectrum_by_wavenumber(
                    wavenumbers, raw_spectrum, left_bound, right_bound
                )
                all_intensities.extend(filtered_raw_spectrum)
        else:
            # Use raw spectrum
            filtered_wavenumbers, filtered_raw_spectrum = filter_spectrum_by_wavenumber(
                wavenumbers, raw_spectrum, left_bound, right_bound
            )
            all_intensities.extend(filtered_raw_spectrum)
    
    if not all_intensities:
        return None
    
    # Calculate global limits with some padding
    y_min = min(all_intensities)
    y_max = max(all_intensities)
    y_range = y_max - y_min
    
    # Add 5% padding on each side
    padding = y_range * 0.05
    y_min_padded = y_min - padding
    y_max_padded = y_max + padding
    
    return (y_min_padded, y_max_padded)


def filter_spectrum_by_wavenumber(wavenumbers, spectrum, left_bound, right_bound):
    """
    Filter spectrum data to only include points within the specified wavenumber bounds.
    
    Parameters:
    -----------
    wavenumbers : np.ndarray
        Full wavenumber axis
    spectrum : np.ndarray
        Full spectrum intensity data
    left_bound : float
        Left wavenumber bound
    right_bound : float
        Right wavenumber bound
        
    Returns:
    --------
    tuple
        (filtered_wavenumbers, filtered_spectrum)
    """
    # Create mask for wavenumber range
    mask = (wavenumbers >= left_bound) & (wavenumbers <= right_bound)
    
    filtered_wavenumbers = wavenumbers[mask]
    filtered_spectrum = spectrum[mask]
    
    return filtered_wavenumbers, filtered_spectrum


def create_spectrum_plot(spectrum_data, left_bound, right_bound, output_path, processed_spectrum=None, y_limits=None):
    """
    Create a plot showing the spectrum within the specified wavenumber bounds.
    
    Parameters:
    -----------
    spectrum_data : dict
        Dictionary containing spectrum information
    left_bound : float
        Left wavenumber bound
    right_bound : float
        Right wavenumber bound
    output_path : Path
        Path to save the plot
    processed_spectrum : np.ndarray, optional
        Preprocessed spectrum data to plot (if None, plots raw spectrum)
    y_limits : tuple, optional
        (ymin, ymax) tuple to set fixed y-axis limits for all plots
    """
    wavenumbers = spectrum_data['wavenumbers']
    raw_spectrum = spectrum_data['raw_spectrum']
    filename = spectrum_data['filename']
    line_index = spectrum_data['line_index']
    
    # Filter spectrum to wavenumber bounds
    filtered_wavenumbers, filtered_raw_spectrum = filter_spectrum_by_wavenumber(
        wavenumbers, raw_spectrum, left_bound, right_bound
    )
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    
    # Plot the spectrum (processed if available, otherwise raw)
    if processed_spectrum is not None:
        # The processed spectrum is already clipped to the wavenumber bounds
        ax.plot(filtered_wavenumbers, processed_spectrum, 'k-', linewidth=4.5, alpha=0.8)  # Black line, 3x thicker (was 1.5)
        spectrum_to_show = processed_spectrum
        spectrum_label = "Processed"
    else:
        # Plot raw spectrum if no preprocessing
        ax.plot(filtered_wavenumbers, filtered_raw_spectrum, 'k-', linewidth=4.5, alpha=0.8)  # Black line, 3x thicker (was 1.5)
        spectrum_to_show = filtered_raw_spectrum
        spectrum_label = "Raw"
    
    # Set axis properties
    ax.set_xlim(left_bound, right_bound)
    ax.set_xlabel('Wavenumber (cm⁻¹)', fontsize=36, fontweight='bold')  # 3x larger (was 12), bold
    ax.set_ylabel('Intensity (a.u.)', fontsize=36, fontweight='bold')  # 3x larger (was 12), bold, with units
    
    # Set y-axis limits if provided
    if y_limits is not None:
        ax.set_ylim(y_limits)
    
    # No title
    ax.grid(True, alpha=0.3)
    
    # Configure tick labels: reduce by half and make 3x larger
    # First, let matplotlib set default ticks, then reduce by half
    plt.draw()  # Force matplotlib to calculate default ticks
    x_ticks = ax.get_xticks()
    y_ticks = ax.get_yticks()
    
    # Reduce to approximately half the number of ticks using MaxNLocator
    if len(x_ticks) > 2:
        num_x_ticks = max(2, len(x_ticks) // 2)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=num_x_ticks, steps=[1, 2, 5, 10]))
    if len(y_ticks) > 2:
        num_y_ticks = max(2, len(y_ticks) // 2)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=num_y_ticks, steps=[1, 2, 5, 10]))
    
    # Set tick label font size (30% smaller than 30, so 21)
    ax.tick_params(axis='both', which='major', labelsize=21)
    
    plt.tight_layout()
    
    # Save plot
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Spectrum plot saved to: {output_path}")


def process_single_spectrum(spectrum_data, left_bound, right_bound, output_dir, plot_index=0, enable_preprocessing=True, y_limits=None):
    """
    Process a single spectrum and create its plot within the wavenumber bounds.
    
    Parameters:
    -----------
    spectrum_data : dict
        Dictionary containing spectrum information
    left_bound : float
        Left wavenumber bound
    right_bound : float
        Right wavenumber bound
    output_dir : Path
        Output directory for plots
    plot_index : int
        Index for naming the plot
    enable_preprocessing : bool
        Whether to apply preprocessing (baseline removal and smoothing)
    y_limits : tuple, optional
        (ymin, ymax) tuple to set fixed y-axis limits for all plots
        
    Returns:
    --------
    bool
        True if successful, False otherwise
    """
    print(f"\nProcessing spectrum:")
    print(f"  File: {spectrum_data['filename']}")
    print(f"  Line: {spectrum_data['line_index']}")
    
    wavenumbers = spectrum_data['wavenumbers']
    raw_spectrum = spectrum_data['raw_spectrum']
    
    print(f"  Full spectrum range: {raw_spectrum.min():.2f} to {raw_spectrum.max():.2f}")
    print(f"  Full wavenumber range: {wavenumbers.min():.1f} - {wavenumbers.max():.1f} cm⁻¹")
    
    # Apply preprocessing if enabled
    processed_spectrum = None
    if enable_preprocessing:
        print("  Applying preprocessing (baseline removal and smoothing)...")
        try:
            # Use the wavenumber bounds as clipping window for preprocessing
            processed_spectrum = preprocess_spectrum(wavenumbers, raw_spectrum,
                                                   clip_lower=left_bound, clip_upper=right_bound)
            print(f"    Preprocessing completed successfully")
            print(f"    Processed spectrum range: {processed_spectrum.min():.2f} to {processed_spectrum.max():.2f}")
            
            # Apply additional smoothing for better visualization
            print("  Applying additional smoothing for visualization...")
            # Use a very small window for minimal smoothing (approximately 1% of data points, but ensure it's odd)
            smoothing_window = len(processed_spectrum) // 100 * 2 + 1
            if smoothing_window < 5:
                smoothing_window = 5
            elif smoothing_window > len(processed_spectrum):
                smoothing_window = len(processed_spectrum) // 2 * 2 + 1
            if smoothing_window < 5:
                smoothing_window = 5
            
            processed_spectrum = savgol_filter(processed_spectrum, window_length=smoothing_window, polyorder=2)
            # Ensure no negative values after smoothing
            processed_spectrum = np.maximum(processed_spectrum, 0)
            print(f"    Additional smoothing applied (window length: {smoothing_window})")
            print(f"    Final processed spectrum range: {processed_spectrum.min():.2f} to {processed_spectrum.max():.2f}")
        except Exception as e:
            print(f"    Error in preprocessing: {e}")
            print("    Continuing with raw spectrum only...")
            processed_spectrum = None
    
    # Filter to specified wavenumber bounds
    filtered_wavenumbers, filtered_raw_spectrum = filter_spectrum_by_wavenumber(
        wavenumbers, raw_spectrum, left_bound, right_bound
    )
    
    print(f"  Filtered raw spectrum range: {filtered_raw_spectrum.min():.2f} to {filtered_raw_spectrum.max():.2f}")
    print(f"  Filtered wavenumber range: {filtered_wavenumbers.min():.1f} - {filtered_wavenumbers.max():.1f} cm⁻¹")
    print(f"  Data points in range: {len(filtered_raw_spectrum)}")
    
    # Create plot
    print("  Creating spectrum plot...")
    try:
        plot_suffix = "_processed" if processed_spectrum is not None else "_raw"
        output_name = f"spectrum_{plot_index:03d}_{spectrum_data['filename'].replace('.txt', '')}_line{spectrum_data['line_index']}_wn{left_bound:.0f}-{right_bound:.0f}{plot_suffix}.png"
        output_path = output_dir / output_name
        
        create_spectrum_plot(spectrum_data, left_bound, right_bound, output_path, processed_spectrum, y_limits)
        
        print(f"  Completed successfully!")
        return True
        
    except Exception as e:
        print(f"    Error creating plot: {e}")
        return False


def main():
    """Main function for spectrum plotting."""
    parser = argparse.ArgumentParser(
        description="Generate Spectra Plots within Wavenumber Bounds",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate 10 random spectra plots between 1000-2000 cm⁻¹ (with preprocessing)
  python tools/generate_spectra_plots.py --left 1000 --right 2000
  
  # Generate 5 random spectra plots between 500-3000 cm⁻¹
  python tools/generate_spectra_plots.py --left 500 --right 3000 --num-spectra 5
  
  # Generate plots with custom output directory
  python tools/generate_spectra_plots.py --left 1200 --right 1800 --output-dir my_plots
  
  # Generate plots with reproducible seed
  python tools/generate_spectra_plots.py --left 1000 --right 2000 --seed 123
  
  # Generate plots without preprocessing (raw spectra only)
  python tools/generate_spectra_plots.py --left 1000 --right 2000 --no-preprocessing
  
  # Generate plots with uniform y-axis scaling for easy comparison
  python tools/generate_spectra_plots.py --left 1000 --right 2000 --uniform-y-scale
        """
    )
    
    parser.add_argument('--left', type=float, default=None,
                       help='Left wavenumber bound (cm⁻¹)')
    parser.add_argument('--right', type=float, default=None,
                       help='Right wavenumber bound (cm⁻¹)')
    parser.add_argument('--num-spectra', type=int, default=10,
                       help='Number of random spectra to plot (default: 10)')
    parser.add_argument('--output-dir', type=str, default='output/spectra_plots',
                       help='Output directory for plots (default: output/spectra_plots)')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed for reproducible results (default: None for true randomness)')
    parser.add_argument('--no-preprocessing', action='store_true',
                       help='Disable preprocessing (baseline removal and smoothing) - show raw spectra only')
    parser.add_argument('--uniform-y-scale', action='store_true',
                       help='Use the same y-axis scale for all plots (based on global min/max across all spectra)')
    parser.add_argument('--file', type=str, action='append',
                       help='Specific filename to plot (e.g., 59.txt). Can be used multiple times.')
    parser.add_argument('--line', type=int, action='append',
                       help='Line number for specific file (0-indexed). Must match number of --file arguments.')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.file is not None and args.line is not None:
        if len(args.file) != len(args.line):
            print("Error: Number of --file and --line arguments must match")
            return
        if args.left is None or args.right is None:
            print("Error: --left and --right are required when using --file and --line")
            return
    elif args.left is None or args.right is None:
        print("Error: --left and --right are required")
        return
    
    if args.left >= args.right:
        print("Error: Left bound must be less than right bound")
        return
    
    if args.num_spectra <= 0:
        print("Error: Number of spectra must be positive")
        return
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Generate Spectra Plots Script")
    print("=" * 50)
    print(f"Wavenumber bounds: {args.left} - {args.right} cm⁻¹")
    print(f"Number of spectra: {args.num_spectra}")
    print(f"Output directory: {output_dir}")
    print(f"Preprocessing: {'Disabled' if args.no_preprocessing else 'Enabled (baseline removal + smoothing)'}")
    print(f"Uniform Y-scale: {'Enabled' if args.uniform_y_scale else 'Disabled'}")
    print("=" * 50)
    
    # Set random seed if specified
    if args.seed is not None:
        random.seed(args.seed)
        print(f"Using random seed: {args.seed} (reproducible results)")
    else:
        print("Using true randomness (different results each run)")
    
    # Load spectra (specific or random)
    if args.file is not None and args.line is not None:
        print("Loading specific spectra...")
        selected_spectra = []
        for filename, line_num in zip(args.file, args.line):
            try:
                spectrum_data = load_specific_spectrum(filename, line_num)
                selected_spectra.append(spectrum_data)
            except Exception as e:
                print(f"Error loading {filename} line {line_num}: {e}")
                return
        print(f"Selected {len(selected_spectra)} specific spectra:")
        for i, spec in enumerate(selected_spectra):
            print(f"  {i+1}. {spec['filename']} - Line {spec['line_index']}")
    else:
        # Load random spectra
        print("Loading random spectra...")
        try:
            selected_spectra = load_random_spectra(num_spectra=args.num_spectra)
        except Exception as e:
            print(f"Error loading spectra: {e}")
            return
        
        print(f"Selected {len(selected_spectra)} random spectra:")
        for i, spec in enumerate(selected_spectra):
            print(f"  {i+1}. {spec['filename']} - Line {spec['line_index']}")
    
    # Calculate global y-limits if uniform scaling is enabled
    y_limits = None
    enable_preprocessing = not args.no_preprocessing
    if args.uniform_y_scale:
        print("\nCalculating global y-axis limits across all spectra...")
        y_limits = calculate_global_y_limits(selected_spectra, args.left, args.right, enable_preprocessing)
        if y_limits:
            print(f"Global y-axis limits: {y_limits[0]:.2f} to {y_limits[1]:.2f}")
        else:
            print("Warning: Could not calculate global y-axis limits, using individual scaling")
    
    print("\n" + "=" * 50)
    
    # Process each spectrum
    successful_plots = 0
    for i, spectrum_data in enumerate(selected_spectra):
        success = process_single_spectrum(spectrum_data, args.left, args.right, output_dir, i, enable_preprocessing, y_limits)
        if success:
            successful_plots += 1
        else:
            print(f"Failed to process spectrum {i+1}")
    
    print(f"\n{'='*50}")
    print("Spectrum plotting complete!")
    print(f"Successfully created {successful_plots}/{args.num_spectra} plots")
    print(f"Plots saved to: {output_dir}")
    
    if successful_plots > 0:
        print("\nSummary of what was accomplished:")
        print("✅ Random spectra selected from data/ folder")
        if enable_preprocessing:
            print("✅ Preprocessing applied (baseline removal and smoothing)")
        print("✅ Spectra filtered to specified wavenumber bounds")
        print("✅ PNG plots created with spectrum visualization")
        if args.uniform_y_scale:
            print("✅ All plots use uniform y-axis scaling for easy comparison")
        if enable_preprocessing:
            print("✅ Each plot shows processed spectrum (baseline removed and smoothed)")
        else:
            print("✅ Each plot shows raw spectrum within the wavenumber range")


if __name__ == "__main__":
    main()
