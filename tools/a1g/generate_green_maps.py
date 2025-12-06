#!/usr/bin/env python3
"""
Generate green maps from counts CSV files.

This script reads all CSV files in the counts/counts_original_A1gs/ directory and creates corresponding
PNG images in maps/green_maps/ where each pixel represents an x,y coordinate
colored with shades of green based on the a1g_c width value.
"""

import os
import pandas as pd
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
import argparse


def calculate_global_statistics(csv_files, confidence_threshold, area_cutoff=180000.0, min_area_threshold=20000.0):
    """
    Calculate global min/max area values across all CSV files.
    
    Args:
        csv_files (list): List of CSV file paths
        confidence_threshold (float): Confidence threshold for filtering
        area_cutoff (float): Maximum area value cutoff (default: 180000.0)
        min_area_threshold (float): Minimum area value threshold (default: 20000.0)
        
    Returns:
        tuple: (global_min_area, global_max_area)
    """
    global_min_area = float('inf')
    global_max_area = float('-inf')
    
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            
            # Extract height, width and confidence values
            a1g_c_heights = df['a1g_c height'].values
            a1g_c_widths = df['a1g_c width'].values
            a1g_c_confidence = df['a1g_c confidence'].values
            
            # Apply confidence threshold and calculate areas
            valid_mask = (a1g_c_confidence >= confidence_threshold) & (a1g_c_heights > 0) & (a1g_c_widths > 0) & (~np.isnan(a1g_c_heights)) & (~np.isnan(a1g_c_widths))
            valid_heights = a1g_c_heights[valid_mask]
            valid_widths = a1g_c_widths[valid_mask]
            
            # Also get areas for low-confidence points (these will be 0)
            low_confidence_mask = (a1g_c_confidence < confidence_threshold) & (a1g_c_heights > 0) & (a1g_c_widths > 0) & (~np.isnan(a1g_c_heights)) & (~np.isnan(a1g_c_widths))
            low_conf_heights = a1g_c_heights[low_confidence_mask]
            low_conf_widths = a1g_c_widths[low_confidence_mask]
            
            if len(valid_heights) > 0:
                # Calculate areas = (pi/2) * height * width
                areas = (np.pi / 2) * valid_heights * valid_widths
                # Apply min area threshold: only consider areas >= min_area_threshold
                valid_areas = areas[areas >= min_area_threshold]
                
                if len(valid_areas) > 0:
                    # Apply area cutoff to individual values before calculating stats
                    capped_areas = np.minimum(valid_areas, area_cutoff)
                    file_min = capped_areas.min()
                    file_max = capped_areas.max()
                    
                    global_min_area = min(global_min_area, file_min)
                    global_max_area = max(global_max_area, file_max)
            
            # Note: We don't include 0 values in the global range anymore since min_area_threshold filters them out
                
        except Exception as e:
            print(f"Warning: Could not read {csv_file} for global statistics: {e}")
            continue
    
    # If no valid data found, return None
    if global_min_area == float('inf') or global_max_area == float('-inf'):
        return None, None
    
    return global_min_area, global_max_area


def create_green_map(csv_file_path, output_dir, scale_factor=10, blur_radius=1.0, confidence_threshold=0.9, global_min=None, global_max=None, area_cutoff=180000.0, min_area_threshold=20000.0, smoothing_method='auto'):
    """
    Create a green map from a counts CSV file.
    
    Args:
        csv_file_path (str): Path to the input CSV file
        output_dir (str): Directory to save the output PNG file
        scale_factor (int): Factor to scale up the image (default: 10)
        blur_radius (float): Radius for Gaussian blur (default: 1.0)
        confidence_threshold (float): Confidence threshold for a1g_c area values (default: 0.9)
        global_min (float): Global minimum area value for normalization (if None, use local)
        global_max (float): Global maximum area value for normalization (if None, use local)
        area_cutoff (float): Maximum area value cutoff (default: 180000.0)
        min_area_threshold (float): Minimum area value threshold - values below this become black pixels (default: 20000.0)
        smoothing_method (str): Smoothing method to use (default: 'auto')
    """
    try:
        # Read the CSV file
        df = pd.read_csv(csv_file_path)
        
        # Extract x, y coordinates, a1g_c height, width, and confidence values
        x_coords = df['x'].values
        y_coords = df['y'].values
        a1g_c_heights = df['a1g_c height'].values
        a1g_c_widths = df['a1g_c width'].values
        a1g_c_confidence = df['a1g_c confidence'].values
        
        # Find the dimensions of the map
        max_x = int(x_coords.max()) + 1
        max_y = int(y_coords.max()) + 1
        
        # Note: y-axis is flipped to reflect across y=0 for correct orientation
        
        # Create a 2D array to store the area values
        area_map = np.zeros((max_y, max_x))
        
        # Fill the area map with values, applying confidence threshold and area cutoff (but NOT min_area_threshold yet)
        for x, y, height, width, confidence in zip(x_coords, y_coords, a1g_c_heights, a1g_c_widths, a1g_c_confidence):
            if not np.isnan(height) and not np.isnan(width) and height > 0 and width > 0:
                # Calculate area = (pi/2) * height * width
                area = (np.pi / 2) * height * width
                
                # Apply confidence threshold: if confidence < threshold, set area to 0
                if confidence < confidence_threshold:
                    area = 0.0
                else:
                    # Apply area cutoff: cap values above cutoff to cutoff value
                    area = min(area, area_cutoff)
                
                # Flip the y-axis by reflecting across y=0
                flipped_y = max_y - 1 - int(y)
                area_map[flipped_y, int(x)] = area
        
        # Apply smoothing to the raw area values BEFORE coloring (preserves colors better)
        if blur_radius > 0:
            try:
                from scipy.ndimage import gaussian_filter, uniform_filter, median_filter
                
                if smoothing_method == 'gaussian':
                    # Pure Gaussian smoothing
                    smoothed_area_map = gaussian_filter(area_map, sigma=blur_radius, mode='reflect')
                elif smoothing_method == 'uniform':
                    # Uniform filter for rounder boundaries
                    kernel_size = int(blur_radius * 3) + 1
                    if kernel_size % 2 == 0:
                        kernel_size += 1
                    smoothed_area_map = uniform_filter(area_map, size=kernel_size, mode='reflect')
                elif smoothing_method == 'combined':
                    # Combined uniform + Gaussian for best of both
                    kernel_size = int(blur_radius * 2) + 1
                    if kernel_size % 2 == 0:
                        kernel_size += 1
                    # First uniform filter for roundness
                    temp_smoothed = uniform_filter(area_map, size=kernel_size, mode='reflect')
                    # Then light Gaussian for final smoothing
                    smoothed_area_map = gaussian_filter(temp_smoothed, sigma=0.3, mode='reflect')
                elif smoothing_method == 'round':
                    # Roundest boundaries - use larger uniform kernel
                    kernel_size = 7  # Fixed size for roundest boundaries
                    smoothed_area_map = uniform_filter(area_map, size=kernel_size, mode='reflect')
                elif smoothing_method == 'gradient':
                    # True gradient blending - aggressive multi-scale Gaussian
                    scales = [0.5, 1.0, 1.5, 2.0]
                    weights = [0.2, 0.3, 0.3, 0.2]
                    smoothed_area_map = np.zeros_like(area_map)
                    for scale, weight in zip(scales, weights):
                        smoothed_area_map += weight * gaussian_filter(area_map, sigma=scale, mode='reflect')
                elif smoothing_method == 'interpolation':
                    # Interpolation-based smoothing for smooth gradients
                    from scipy.ndimage import zoom
                    # Upsample, smooth heavily, downsample
                    factor = 3  # Higher upsampling for smoother results
                    upsampled = zoom(area_map, factor, order=1)
                    # Apply multiple smoothing passes
                    temp_smoothed = gaussian_filter(upsampled, sigma=1.0, mode='reflect')
                    temp_smoothed = gaussian_filter(temp_smoothed, sigma=0.5, mode='reflect')
                    smoothed_area_map = zoom(temp_smoothed, 1/factor, order=1)
                elif smoothing_method == 'smooth':
                    # Maximum blending - very aggressive smoothing
                    # Multiple passes of different smoothing
                    temp = gaussian_filter(area_map, sigma=1.5, mode='reflect')
                    temp = gaussian_filter(temp, sigma=1.0, mode='reflect')
                    temp = gaussian_filter(temp, sigma=0.8, mode='reflect')
                    smoothed_area_map = gaussian_filter(temp, sigma=0.5, mode='reflect')
                elif smoothing_method == 'ultra_smooth':
                    # Ultra-smooth blending - maximum gradient flow
                    # Very aggressive multi-pass smoothing
                    temp = gaussian_filter(area_map, sigma=2.0, mode='reflect')
                    temp = gaussian_filter(temp, sigma=1.5, mode='reflect')
                    temp = gaussian_filter(temp, sigma=1.2, mode='reflect')
                    temp = gaussian_filter(temp, sigma=1.0, mode='reflect')
                    temp = gaussian_filter(temp, sigma=0.8, mode='reflect')
                    smoothed_area_map = gaussian_filter(temp, sigma=0.6, mode='reflect')
                else:  # 'auto' - adaptive based on blur_radius
                    if blur_radius <= 0.5:
                        # Light smoothing - use Gaussian
                        smoothed_area_map = gaussian_filter(area_map, sigma=blur_radius, mode='reflect')
                    elif blur_radius <= 1.0:
                        # Medium smoothing - use uniform filter for rounder boundaries
                        kernel_size = int(blur_radius * 3) + 1
                        if kernel_size % 2 == 0:
                            kernel_size += 1
                        smoothed_area_map = uniform_filter(area_map, size=kernel_size, mode='reflect')
                    else:
                        # Heavy smoothing - combine uniform + light Gaussian
                        kernel_size = int(blur_radius * 2) + 1
                        if kernel_size % 2 == 0:
                            kernel_size += 1
                        # First uniform filter for roundness
                        temp_smoothed = uniform_filter(area_map, size=kernel_size, mode='reflect')
                        # Then light Gaussian for final smoothing
                        smoothed_area_map = gaussian_filter(temp_smoothed, sigma=0.3, mode='reflect')
            except ImportError:
                # Fallback if scipy not available
                smoothed_area_map = area_map
        else:
            smoothed_area_map = area_map
        
        # Apply min_area_threshold AFTER smoothing to filter out artificially created low values
        smoothed_area_map[smoothed_area_map < min_area_threshold] = 0.0
        
        # Normalize the smoothed area values to 0-1 range for coloring
        valid_areas = smoothed_area_map[smoothed_area_map > 0]
        if len(valid_areas) > 0:
            # Use global normalization if provided, otherwise use local
            if global_min is not None and global_max is not None:
                min_area = global_min
                max_area = global_max
            else:
                min_area = valid_areas.min()
                max_area = valid_areas.max()
            
            # Normalize to 0-1 range
            if max_area > min_area:
                normalized_map = (smoothed_area_map - min_area) / (max_area - min_area)
                # Clip values to [0, 1] range for global normalization
                normalized_map = np.clip(normalized_map, 0, 1)
            else:
                normalized_map = np.zeros_like(smoothed_area_map)
        else:
            normalized_map = np.zeros_like(smoothed_area_map)
        
        # Create an inverted green colormap: black (low) to bright green (high)
        green_cmap = mcolors.LinearSegmentedColormap.from_list(
            'inverted_green', ['#000000', '#006400', '#32CD32', '#90EE90']
        )
        
        # Get the filename without extension
        base_name = Path(csv_file_path).stem
        
        # Create matplotlib figure with colorbar
        import matplotlib.pyplot as plt
        
        # Calculate figure size based on scale factor
        base_width = normalized_map.shape[1]
        base_height = normalized_map.shape[0]
        fig_width = max(8, base_width * scale_factor / 100)  # Scale figure size appropriately
        fig_height = max(6, base_height * scale_factor / 100)
        
        # Create figure with proper dimensions for the colorbar
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        
        # Display the image
        im = ax.imshow(normalized_map, cmap=green_cmap, aspect='auto')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.1)
        cbar.set_label('a1g_c area', rotation=270, labelpad=15)
        
        # Set colorbar ticks to show actual area values
        if global_min is not None and global_max is not None:
            tick_positions = np.linspace(0, 1, 6)  # 6 ticks from 0 to 1
            tick_labels = [f"{global_min + pos * (global_max - global_min):.1f}" for pos in tick_positions]
            cbar.set_ticks(tick_positions)
            cbar.set_ticklabels(tick_labels)
        
        # Remove axes
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Adjust layout to make room for colorbar
        plt.tight_layout()
        
        # Save the figure
        output_path = os.path.join(output_dir, f"{base_name}.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
        plt.close()  # Close the figure to free memory
        
    except Exception as e:
        print(f"Error processing {csv_file_path}: {e}")


def main():
    """Main function to generate green maps from all counts CSV files."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Generate green maps from counts CSV files')
    parser.add_argument('--counts-dir', default='../../counts/counts_original_A1gs', 
                       help='Directory containing counts CSV files (default: ../../counts/counts_original_A1gs)')
    parser.add_argument('--output-dir', default='../../maps/a1g/green_maps',
                       help='Output directory for green maps (default: ../../maps/a1g/green_maps)')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')
    parser.add_argument('--scale', '-s', type=int, default=10,
                       help='Scale factor for image size (default: 10)')
    parser.add_argument('--blur', '-b', type=float, default=1.0,
                       help='Smoothing intensity for boundaries between green shades (default: 1.0)')
    parser.add_argument('--confidence-threshold', '-c', type=float, default=0.9,
                       help='Confidence threshold for a1g_c width values (default: 0.9)')
    parser.add_argument('--local-normalization', action='store_true',
                       help='Use local normalization per file instead of global (default: global)')
    parser.add_argument('--area-cutoff', type=float, default=180000.0,
                       help='Maximum area value cutoff (default: 180000.0)')
    parser.add_argument('--min-area-threshold', type=float, default=20000.0,
                       help='Minimum area value threshold - values below this become black pixels (default: 20000.0)')
    parser.add_argument('--smoothing-method', choices=['auto', 'gaussian', 'uniform', 'combined', 'round', 'gradient', 'interpolation', 'smooth', 'ultra_smooth'], default='auto',
                       help='Smoothing method: auto, gaussian, uniform, combined, round, gradient, interpolation, smooth, or ultra_smooth (maximum blending) (default: auto)')

    
    args = parser.parse_args()
    
    # Ensure the counts directory exists
    if not os.path.exists(args.counts_dir):
        print(f"Error: Counts directory '{args.counts_dir}' does not exist.")
        return
    
    # Create the output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Output directory: {args.output_dir}")
    
    # Find all CSV files in the counts directory
    csv_files = list(Path(args.counts_dir).glob('*.csv'))
    
    if not csv_files:
        print(f"No CSV files found in '{args.counts_dir}'")
        return
    
    print(f"Found {len(csv_files)} CSV files to process")
    
    # Calculate global statistics for normalization (unless local normalization is requested)
    global_min_area = None
    global_max_area = None
    
    if not args.local_normalization:
        print("Calculating global statistics for consistent colormap scaling...")
        global_min_area, global_max_area = calculate_global_statistics(csv_files, args.confidence_threshold, args.area_cutoff, args.min_area_threshold)
        
        if global_min_area is not None and global_max_area is not None:
            print(f"Global area range: {global_min_area:.2f} to {global_max_area:.2f}")
            print("All PNG files will use the same colormap scale for direct comparison")
        else:
            print("Warning: Could not calculate global statistics, falling back to local normalization")
            global_min_area = None
            global_max_area = None
    else:
        print("Using local normalization per file (not recommended for comparison)")
    
    # Process each CSV file
    for csv_file in csv_files:
        if args.verbose:
            print(f"Processing: {csv_file}")
        
        create_green_map(str(csv_file), args.output_dir, args.scale, args.blur, 
                        args.confidence_threshold, global_min_area, global_max_area, args.area_cutoff, args.min_area_threshold, args.smoothing_method)
    
    print(f"\nCompleted! Generated {len(csv_files)} green maps in '{args.output_dir}'")


if __name__ == "__main__":
    main()
