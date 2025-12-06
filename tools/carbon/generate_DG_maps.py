#!/usr/bin/env python3
"""
Generate ratio-based maps from counts CSV files showing D vs G dominance.

This script reads CSV files directly and creates visualizations where:
1) Black = Low signal (height < 25th percentile OR confidence < 0.95)
2) Green = Strong D dominance (D > 1.5× G)
3) Red = Strong G dominance (G > 1.5× D)  
4) Yellow = Mixed (heights within 50% of each other) with proportional red/green mixing

The yellow mixing shows proportional contributions: red component ∝ G height, green component ∝ D height
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
import argparse
import glob
from scipy.ndimage import gaussian_filter, sobel
from scipy.ndimage import binary_dilation, binary_erosion


def calculate_global_statistics(csv_files, confidence_threshold, max_height_cutoff):
    """
    Calculate global statistics across all CSV files for normalization.
    
    Args:
        csv_files (list): List of CSV file paths
        confidence_threshold (float): Confidence threshold for filtering
        max_height_cutoff (float): Maximum height value cutoff
        
    Returns:
        dict: Dictionary with global statistics
    """
    all_d_heights = []
    all_g_heights = []
    
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            
            # Extract values
            d_heights = df['d height'].values
            d_confidence = df['d confidence'].values
            
            g_heights = df['g height'].values
            g_confidence = df['g confidence'].values
            
            # Apply confidence threshold
            valid_mask = (
                (d_confidence >= confidence_threshold) & 
                (g_confidence >= confidence_threshold) &
                (d_heights > 0) & (g_heights > 0) &
                (~np.isnan(d_heights)) & (~np.isnan(g_heights))
            )
            
            if np.any(valid_mask):
                d_heights_valid = d_heights[valid_mask]
                g_heights_valid = g_heights[valid_mask]
                
                # Apply height cutoff
                d_heights_valid = np.minimum(d_heights_valid, max_height_cutoff)
                g_heights_valid = np.minimum(g_heights_valid, max_height_cutoff)
                
                all_d_heights.extend(d_heights_valid)
                all_g_heights.extend(g_heights_valid)
                
        except Exception as e:
            print(f"Warning: Could not read {csv_file} for global statistics: {e}")
            continue
    
    if not all_d_heights or not all_g_heights:
        return None
    
    # Calculate global statistics
    all_d_heights = np.array(all_d_heights)
    all_g_heights = np.array(all_g_heights)
    
    stats = {
        'd_min': all_d_heights.min(),
        'd_max': all_d_heights.max(),
        'g_min': all_g_heights.min(),
        'g_max': all_g_heights.max(),
        'd_25th_percentile': np.percentile(all_d_heights, 35),
        'g_25th_percentile': np.percentile(all_g_heights, 35),
        'combined_25th_percentile': np.percentile(np.concatenate([all_d_heights, all_g_heights]), 35),
        'd_75th_percentile': np.percentile(all_d_heights, 75),
        'g_75th_percentile': np.percentile(all_g_heights, 75),
    }
    
    return stats


def apply_edge_blending(rgb_image, blend_strength=0.3):
    """
    Apply targeted edge blending to smooth boundaries between different colored regions.
    
    Args:
        rgb_image (np.ndarray): RGB image array of shape (height, width, 3)
        blend_strength (float): Strength of blending (0.0 = no blending, 1.0 = maximum blending)
        
    Returns:
        np.ndarray: Blended RGB image
    """
    if blend_strength <= 0:
        return rgb_image
    
    height, width, channels = rgb_image.shape
    blended_image = rgb_image.copy()
    
    # Convert to grayscale for edge detection
    gray = np.mean(rgb_image, axis=2)
    
    # Detect edges using Sobel operator
    sobel_x = sobel(gray, axis=1)
    sobel_y = sobel(gray, axis=0)
    edge_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    
    # Normalize edge magnitude to 0-1 range
    if edge_magnitude.max() > 0:
        edge_magnitude = edge_magnitude / edge_magnitude.max()
    
    # Create edge mask - only blend where there are significant edges
    edge_threshold = 0.1  # Adjust this to control sensitivity
    edge_mask = edge_magnitude > edge_threshold
    
    # Dilate the edge mask slightly to include pixels adjacent to edges
    edge_mask = binary_dilation(edge_mask, iterations=1)
    
    # Apply blending only at edge locations
    for c in range(channels):
        channel = rgb_image[:, :, c]
        
        # Create a smoothed version using a small Gaussian filter
        smoothed = gaussian_filter(channel, sigma=0.5)
        
        # Blend original and smoothed versions only at edges
        blended_channel = np.where(edge_mask, 
                                 (1 - blend_strength) * channel + blend_strength * smoothed,
                                 channel)
        
        blended_image[:, :, c] = blended_channel
    
    return blended_image


def create_ratio_based_map(csv_file_path, output_dir, global_stats, scale_factor=10, 
                          blur_radius=1.0, confidence_threshold=0.95, 
                          max_height_cutoff=5000, edge_blend_strength=0.3,
                          no_legend=False):
    """
    Create a ratio-based map from a counts CSV file.
    
    Args:
        csv_file_path (str): Path to the input CSV file
        output_dir (str): Directory to save the output PNG file
        global_stats (dict): Global statistics for normalization
        scale_factor (int): Factor to scale up the image
        blur_radius (float): Radius for Gaussian blur (legacy parameter)
        confidence_threshold (float): Confidence threshold
        max_height_cutoff (float): Maximum height value cutoff
        edge_blend_strength (float): Strength of edge blending (0.0 = no blending, 1.0 = maximum blending)
        no_legend (bool): If True, omit colorbar, title, and explanatory text
    """
    try:
        # Read the CSV file
        df = pd.read_csv(csv_file_path)
        
        # Extract coordinates and values
        x_coords = df['x'].values
        y_coords = df['y'].values
        
        d_heights = df['d height'].values
        d_confidence = df['d confidence'].values
        
        g_heights = df['g height'].values
        g_confidence = df['g confidence'].values
        
        # Apply height cutoff
        d_heights = np.minimum(d_heights, max_height_cutoff)
        g_heights = np.minimum(g_heights, max_height_cutoff)
        
        # Create coordinate grid
        x_unique = np.unique(x_coords)
        y_unique = np.unique(y_coords)
        grid_size = len(x_unique)
        
        # Initialize RGB arrays
        red_channel = np.zeros((grid_size, grid_size))
        green_channel = np.zeros((grid_size, grid_size))
        mixed_ratio = np.zeros((grid_size, grid_size))  # For the mixed signal colorbar
        
        # Fill the grid based on ratio logic
        for i, (x, y) in enumerate(zip(x_coords, y_coords)):
            x_idx = np.where(x_unique == x)[0][0]
            y_idx = np.where(y_unique == y)[0][0]
            
            d_height = d_heights[i]
            g_height = g_heights[i]
            d_conf = d_confidence[i]
            g_conf = g_confidence[i]
            
            # Check if both heights are below threshold or low confidence
            if (d_height < global_stats['combined_25th_percentile'] or 
                g_height < global_stats['combined_25th_percentile'] or
                d_conf < confidence_threshold or 
                g_conf < confidence_threshold):
                # Black pixel - no color
                continue
            
            # Check dominance ratios
            if d_height > 1.5 * g_height:
                # Strong D dominance - green
                green_channel[y_idx, x_idx] = d_height
            elif g_height > 1.5 * d_height:
                # Strong G dominance - red
                red_channel[y_idx, x_idx] = g_height
            else:
                # Heights are similar (within 50%) - mix proportionally
                total_height = d_height + g_height
                if total_height > 0:
                    # Calculate proportional mixing
                    d_fraction = d_height / total_height
                    g_fraction = g_height / total_height
                    
                    # Mix red and green proportionally
                    red_channel[y_idx, x_idx] = g_height * g_fraction
                    green_channel[y_idx, x_idx] = d_height * d_fraction
                    
                    # Store the ratio for the mixed signal colorbar
                    mixed_ratio[y_idx, x_idx] = d_fraction  # This is D/(D + G)
        
        # Apply Gaussian blur if specified (legacy approach)
        if blur_radius > 0:
            red_channel = gaussian_filter(red_channel, sigma=blur_radius)
            green_channel = gaussian_filter(green_channel, sigma=blur_radius)
        
        # Normalize to 0-1 range using global statistics
        if global_stats['d_max'] > global_stats['d_min']:
            green_channel = (green_channel - global_stats['d_min']) / (global_stats['d_max'] - global_stats['d_min'])
        
        if global_stats['g_max'] > global_stats['g_min']:
            red_channel = (red_channel - global_stats['g_min']) / (global_stats['g_max'] - global_stats['g_min'])
        
        # Clip to valid range
        red_channel = np.clip(red_channel, 0, 1)
        green_channel = np.clip(green_channel, 0, 1)
        
        # Create RGB image
        rgb_image = np.zeros((grid_size, grid_size, 3))
        rgb_image[:, :, 0] = red_channel    # Red channel
        rgb_image[:, :, 1] = green_channel  # Green channel
        rgb_image[:, :, 2] = 0              # Blue channel (unused)
        
        # Apply targeted edge blending to smooth boundaries
        if edge_blend_strength > 0:
            rgb_image = apply_edge_blending(rgb_image, edge_blend_strength)
        
        # Reflect across y=0 (flip the y-axis)
        rgb_image = np.flipud(rgb_image)
        
        # Get the filename without extension
        base_name = Path(csv_file_path).stem
        
        # Create matplotlib figure (wider for 3 colorbars)
        fig_width = max(12, grid_size * scale_factor / 100)  # Wider for colorbars
        fig_height = max(8, grid_size * scale_factor / 100)
        
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        
        # Display the image
        im = ax.imshow(rgb_image, aspect='auto')
        
        if not no_legend:
            # Create three separate colorbars that show actual height values
            # Green colorbar (D) - goes from black to bright green
            green_cmap = mcolors.LinearSegmentedColormap.from_list('green_only', ['black', 'darkgreen', 'green', 'lime'])
            green_norm = plt.Normalize(global_stats['d_min'], global_stats['d_max'])
            green_sm = plt.cm.ScalarMappable(cmap=green_cmap, norm=green_norm)
            
            # Red colorbar (G) - goes from black to bright red
            red_cmap = mcolors.LinearSegmentedColormap.from_list('red_only', ['black', 'darkred', 'red', 'crimson'])
            red_norm = plt.Normalize(global_stats['g_min'], global_stats['g_max'])
            red_sm = plt.cm.ScalarMappable(cmap=red_cmap, norm=red_norm)
            
            # Mixed signal colorbar - shows the ratio D/(D + G) from 0 to 1
            mixed_cmap = mcolors.LinearSegmentedColormap.from_list('mixed', ['red', 'yellow', 'green'])
            mixed_norm = plt.Normalize(0, 1)  # Ratio from 0 to 1
            mixed_sm = plt.cm.ScalarMappable(cmap=mixed_cmap, norm=mixed_norm)
            
            # Position the colorbars
            # Green on the right
            cbar1 = plt.colorbar(green_sm, ax=ax, orientation='vertical', pad=0.05, location='right')
            cbar1.set_label('D Height', rotation=270, labelpad=15)
            
            # Red on the far right
            cbar2 = plt.colorbar(red_sm, ax=ax, orientation='vertical', pad=0.05, location='right')
            cbar2.set_label('G Height', rotation=270, labelpad=15)
            
            # Mixed in the middle - shows ratio D/(D + G)
            cbar3 = plt.colorbar(mixed_sm, ax=ax, orientation='vertical', pad=0.05, location='left')
            cbar3.set_label('D/(D + G) Ratio', rotation=270, labelpad=15)
            
            # Set custom ticks for the ratio colorbar
            cbar3.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
            cbar3.set_ticklabels(['0 (G)', '0.25', '0.5 (balanced)', '0.75', '1.0 (D)'])
        
        # Remove axes
        ax.set_xticks([])
        ax.set_yticks([])
        
        if not no_legend:
            # Add title explaining the color scheme
            ax.set_title(f'Ratio-Based Map {base_name}\nD (Green) vs G (Red)', 
                        fontsize=12, pad=20)
            
            # Add text box explaining the colors
            color_explanation = """Color Logic:
• Green = Strong D dominance (D > 1.5× G)
• Red = Strong G dominance (G > 1.5× D)
• Yellow = Mixed (within 50% of each other)
• Black = Low signal/confidence
• Brightness = Height intensity (normalized)"""
            
            ax.text(0.02, 0.98, color_explanation, transform=ax.transAxes, 
                    fontsize=10, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Adjust layout
        plt.tight_layout()
        
        # Save the figure
        output_path = os.path.join(output_dir, f"{base_name}.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
        plt.close()
        
        print(f"Created ratio-based map: {output_path}")
        
    except Exception as e:
        print(f"Error processing {csv_file_path}: {e}")


def main():
    """Main function to generate ratio-based maps from all counts CSV files."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Generate ratio-based maps from counts CSV files')
    parser.add_argument('--counts-dir', default='../../counts/counts_carbon', 
                       help='Directory containing counts CSV files (default: ../../counts/counts_carbon)')
    parser.add_argument('--output-dir', default='../../maps/carbon/DG',
                       help='Output directory for ratio-based maps (default: ../../maps/carbon/DG)')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')
    parser.add_argument('--scale', '-s', type=int, default=10,
                       help='Scale factor for image size (default: 10)')
    parser.add_argument('--blur', '-b', type=float, default=1.0,
                       help='Smoothing intensity for boundaries (default: 1.0)')
    parser.add_argument('--confidence-threshold', '-c', type=float, default=0.95,
                       help='Confidence threshold (default: 0.95)')
    parser.add_argument('--max-height-cutoff', type=float, default=5000,
                       help='Maximum height value cutoff (default: 5000)')
    parser.add_argument('--edge-blend', type=float, default=0.3,
                       help='Edge blending strength (0.0 = no blending, 1.0 = maximum blending, default: 0.3)')
    parser.add_argument('--no-legend', action='store_true',
                       help='Generate clean images without colorbar, title, or explanatory text')
    
    args = parser.parse_args()
    
    # Ensure the counts directory exists
    if not os.path.exists(args.counts_dir):
        print(f"Error: Counts directory '{args.counts_dir}' does not exist.")
        return
    
    # Create the output directory if it doesn't exist
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # Find all CSV files in the counts directory
    csv_files = list(Path(args.counts_dir).glob('*.csv'))
    
    if not csv_files:
        print(f"No CSV files found in '{args.counts_dir}'")
        return
    
    print(f"Found {len(csv_files)} CSV files")
    
    # Calculate global statistics for normalization
    print("Calculating global statistics...")
    global_stats = calculate_global_statistics(csv_files, args.confidence_threshold, args.max_height_cutoff)
    
    if global_stats is None:
        print("Error: Could not calculate global statistics")
        return
    
    print(f"Global statistics calculated:")
    print(f"  D range: {global_stats['d_min']:.1f} - {global_stats['d_max']:.1f}")
    print(f"  D 25th percentile: {global_stats['d_25th_percentile']:.1f}")
    print(f"  D 75th percentile: {global_stats['d_75th_percentile']:.1f}")
    print(f"  G range: {global_stats['g_min']:.1f} - {global_stats['g_max']:.1f}")
    print(f"  G 25th percentile: {global_stats['g_25th_percentile']:.1f}")
    print(f"  G 75th percentile: {global_stats['g_75th_percentile']:.1f}")
    print(f"  Combined 25th percentile: {global_stats['combined_25th_percentile']:.1f}")
    
    # Process each CSV file
    for csv_file in csv_files:
        if args.verbose:
            print(f"Processing {csv_file.name}...")
        
        create_ratio_based_map(
            csv_file, output_dir, global_stats,
            scale_factor=args.scale,
            blur_radius=args.blur,
            confidence_threshold=args.confidence_threshold,
            max_height_cutoff=args.max_height_cutoff,
            edge_blend_strength=args.edge_blend,
            no_legend=args.no_legend
        )
    
    print(f"Generated {len(csv_files)} ratio-based maps in {args.output_dir}")


if __name__ == "__main__":
    main()
