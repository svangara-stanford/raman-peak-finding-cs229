#!/usr/bin/env python3
"""
Generate U peak maps from counts CSV files showing combined U height intensity (u1 + u2 + u3).

This script reads CSV files directly and creates visualizations where:
1) Black = No U signal (confidence < 0.99 for any U peak or height below min_height)
2) Pink gradient = Combined U height intensity (from black to light pink/white)

The colorbar is standardized across all output maps using global statistics.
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


def calculate_global_u_statistics(csv_files, confidence_threshold, max_height, min_height):
    """
    Calculate global U statistics across all CSV files for normalization.
    
    Args:
        csv_files (list): List of CSV file paths
        confidence_threshold (float): Confidence threshold for filtering
        max_height (float): Maximum height value cutoff
        min_height (float): Minimum height value cutoff
        
    Returns:
        dict: Dictionary with global statistics
    """
    all_u_heights = []
    
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            
            # Extract U values
            u1_heights = df['u1 height'].values
            u1_confidence = df['u1 confidence'].values
            
            u2_heights = df['u2 height'].values
            u2_confidence = df['u2 confidence'].values
            
            u3_heights = df['u3 height'].values
            u3_confidence = df['u3 confidence'].values
            
            # Calculate combined U heights
            u_heights = u1_heights + u2_heights + u3_heights
            
            # Apply confidence threshold - require at least one U peak to have high confidence
            valid_mask = (
                ((u1_confidence >= confidence_threshold) | 
                 (u2_confidence >= confidence_threshold) | 
                 (u3_confidence >= confidence_threshold)) &
                (u_heights > 0) &
                (~np.isnan(u_heights))
            )
            
            if np.any(valid_mask):
                u_heights_valid = u_heights[valid_mask]
                
                # Apply height cutoffs
                u_heights_valid = np.maximum(u_heights_valid, min_height)
                if max_height is not None:
                    u_heights_valid = np.minimum(u_heights_valid, max_height)
                
                # Only include heights above min_height threshold
                u_heights_valid = u_heights_valid[u_heights_valid > min_height]
                
                all_u_heights.extend(u_heights_valid)
                
        except Exception as e:
            print(f"Warning: Could not read {csv_file} for global statistics: {e}")
            continue
    
    if not all_u_heights:
        return None
    
    # Calculate global statistics
    all_u_heights = np.array(all_u_heights)
    
    stats = {
        'u_min': all_u_heights.min(),
        'u_max': all_u_heights.max(),
        'u_25th_percentile': np.percentile(all_u_heights, 25),
        'u_75th_percentile': np.percentile(all_u_heights, 75),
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


def create_u_map(csv_file_path, output_dir, global_stats, scale_factor=10, 
                blur_radius=1.0, confidence_threshold=0.99, 
                max_height=None, min_height=0, edge_blend_strength=0.3,
                no_legend=False):
    """
    Create a combined U peak map from a counts CSV file.
    
    Args:
        csv_file_path (str): Path to the input CSV file
        output_dir (str): Directory to save the output PNG file
        global_stats (dict): Global statistics for normalization
        scale_factor (int): Factor to scale up the image
        blur_radius (float): Radius for Gaussian blur (legacy parameter)
        confidence_threshold (float): Confidence threshold
        max_height (float): Maximum height value cutoff
        min_height (float): Minimum height value cutoff
        edge_blend_strength (float): Strength of edge blending (0.0 = no blending, 1.0 = maximum blending)
        no_legend (bool): If True, omit colorbar, title, and explanatory text
    """
    try:
        # Read the CSV file
        df = pd.read_csv(csv_file_path)
        
        # Extract coordinates and U values
        x_coords = df['x'].values
        y_coords = df['y'].values
        
        u1_heights = df['u1 height'].values
        u1_confidence = df['u1 confidence'].values
        
        u2_heights = df['u2 height'].values
        u2_confidence = df['u2 confidence'].values
        
        u3_heights = df['u3 height'].values
        u3_confidence = df['u3 confidence'].values
        
        # Create coordinate grid
        x_unique = np.unique(x_coords)
        y_unique = np.unique(y_coords)
        grid_size = len(x_unique)
        
        # Initialize intensity array
        u_intensity = np.zeros((grid_size, grid_size))
        
        # Fill the grid based on combined U height and confidence
        for i, (x, y) in enumerate(zip(x_coords, y_coords)):
            x_idx = np.where(x_unique == x)[0][0]
            y_idx = np.where(y_unique == y)[0][0]
            
            u1_height = u1_heights[i]
            u1_conf = u1_confidence[i]
            u2_height = u2_heights[i]
            u2_conf = u2_confidence[i]
            u3_height = u3_heights[i]
            u3_conf = u3_confidence[i]
            
            # Calculate combined U height
            u_height = u1_height + u2_height + u3_height
            
            # Check confidence threshold - require at least one U peak to have high confidence
            if ((u1_conf >= confidence_threshold) or 
                (u2_conf >= confidence_threshold) or 
                (u3_conf >= confidence_threshold)) and u_height > 0 and not np.isnan(u_height):
                
                # Apply height cutoffs
                if max_height is not None:
                    u_height = min(u_height, max_height)
                u_height = max(u_height, min_height)
                
                # Only include if above min_height threshold
                if u_height > min_height:
                    u_intensity[y_idx, x_idx] = u_height
        
        # Apply Gaussian blur if specified (legacy approach)
        if blur_radius > 0:
            u_intensity = gaussian_filter(u_intensity, sigma=blur_radius)
        
        # Normalize to 0-1 range using global statistics
        if global_stats['u_max'] > global_stats['u_min']:
            u_intensity = (u_intensity - global_stats['u_min']) / (global_stats['u_max'] - global_stats['u_min'])
        
        # Clip to valid range
        u_intensity = np.clip(u_intensity, 0, 1)
        
        # Create pink colormap: black -> dark pink -> pink -> light pink -> almost white
        pink_cmap = mcolors.LinearSegmentedColormap.from_list(
            'pink_gradient', 
            ['black', 'darkmagenta', 'hotpink', 'pink', 'lightpink', 'mistyrose']
        )
        
        # Apply colormap
        rgb_image = pink_cmap(u_intensity)[:, :, :3]  # Remove alpha channel
        
        # Apply targeted edge blending to smooth boundaries
        if edge_blend_strength > 0:
            rgb_image = apply_edge_blending(rgb_image, edge_blend_strength)
        
        # Reflect across y=0 (flip the y-axis) - same transformation as a1g script
        rgb_image = np.flipud(rgb_image)
        
        # Get the filename without extension
        base_name = Path(csv_file_path).stem
        
        # Create matplotlib figure
        fig_width = max(8, grid_size * scale_factor / 100)
        fig_height = max(6, grid_size * scale_factor / 100)
        
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        
        # Display the image
        im = ax.imshow(rgb_image, aspect='auto')
        
        if not no_legend:
            # Create colorbar
            u_cmap = mcolors.LinearSegmentedColormap.from_list(
                'u_pink', 
                ['black', 'darkmagenta', 'hotpink', 'pink', 'lightpink', 'mistyrose']
            )
            u_norm = plt.Normalize(global_stats['u_min'], global_stats['u_max'])
            u_sm = plt.cm.ScalarMappable(cmap=u_cmap, norm=u_norm)
            
            # Position the colorbar
            cbar = plt.colorbar(u_sm, ax=ax, orientation='vertical', pad=0.05)
            cbar.set_label('Combined U Height (U1+U2+U3)', rotation=270, labelpad=15)
        
        # Remove axes
        ax.set_xticks([])
        ax.set_yticks([])
        
        if not no_legend:
            # Add title
            ax.set_title(f'Combined U Peak Map {base_name}', fontsize=12, pad=20)
            
            # Add text box explaining the colors
            color_explanation = f"""Combined U Peak Intensity:
• Black = No signal (confidence < {confidence_threshold} for all U peaks or height ≤ {min_height})
• Pink gradient = Combined U height intensity (U1+U2+U3)
• Range: {global_stats['u_min']:.1f} - {global_stats['u_max']:.1f}"""
            
            ax.text(0.02, 0.98, color_explanation, transform=ax.transAxes, 
                    fontsize=10, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Adjust layout
        plt.tight_layout()
        
        # Save the figure
        output_path = os.path.join(output_dir, f"{base_name}.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
        plt.close()
        
        print(f"Created combined U map: {output_path}")
        
    except Exception as e:
        print(f"Error processing {csv_file_path}: {e}")


def main():
    """Main function to generate combined U maps from all counts CSV files."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Generate combined U peak maps from counts CSV files')
    parser.add_argument('--counts-dir', default='../../counts/counts_carbon', 
                       help='Directory containing counts CSV files (default: ../../counts/counts_carbon)')
    parser.add_argument('--output-dir', default='../../maps/carbon/u',
                       help='Output directory for combined U maps (default: ../../maps/carbon/u)')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')
    parser.add_argument('--scale', '-s', type=int, default=10,
                       help='Scale factor for image size (default: 10)')
    parser.add_argument('--blur', '-b', type=float, default=1.0,
                       help='Smoothing intensity for boundaries (default: 1.0)')
    parser.add_argument('--confidence-threshold', '-c', type=float, default=0.99,
                       help='Confidence threshold (default: 0.99)')
    parser.add_argument('--max-height', type=float, default=None,
                       help='Maximum height value cutoff (default: None, uses global max)')
    parser.add_argument('--min-height', type=float, default=0,
                       help='Minimum height value cutoff (default: 0)')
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
    print("Calculating global combined U statistics...")
    global_stats = calculate_global_u_statistics(csv_files, args.confidence_threshold, 
                                               args.max_height, args.min_height)
    
    if global_stats is None:
        print("Error: Could not calculate global combined U statistics")
        return
    
    print(f"Global combined U statistics calculated:")
    print(f"  Combined U range: {global_stats['u_min']:.1f} - {global_stats['u_max']:.1f}")
    print(f"  Combined U 25th percentile: {global_stats['u_25th_percentile']:.1f}")
    print(f"  Combined U 75th percentile: {global_stats['u_75th_percentile']:.1f}")
    
    # Process each CSV file
    for csv_file in csv_files:
        if args.verbose:
            print(f"Processing {csv_file.name}...")
        
        create_u_map(
            csv_file, output_dir, global_stats,
            scale_factor=args.scale,
            blur_radius=args.blur,
            confidence_threshold=args.confidence_threshold,
            max_height=args.max_height,
            min_height=args.min_height,
            edge_blend_strength=args.edge_blend,
            no_legend=args.no_legend
        )
    
    print(f"Generated {len(csv_files)} combined U maps in {args.output_dir}")


if __name__ == "__main__":
    main()
