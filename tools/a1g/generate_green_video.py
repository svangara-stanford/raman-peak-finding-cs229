#!/usr/bin/env python3
"""
Generate a video from PNG files in maps/green_maps/.

This script reads all PNG files in maps/green_maps/ and creates an MP4 video
showing the maps in numerical order (not lexicographic order).
"""

import os
import argparse
import cv2
import numpy as np
from pathlib import Path
import re


def natural_sort_key(filename):
    """
    Sort filenames by natural number order instead of lexicographic order.
    
    Args:
        filename (str): Filename to extract sort key from
        
    Returns:
        tuple: Sort key for natural ordering
    """
    # Extract the number from filename (e.g., "83.png" -> 83)
    match = re.match(r'(\d+)\.png', filename)
    if match:
        return int(match.group(1))
    return 0


def get_sorted_png_files(green_maps_dir):
    """
    Get PNG files sorted by numerical order.
    
    Args:
        green_maps_dir (str): Path to green_maps directory
        
    Returns:
        list: Sorted list of PNG file paths
    """
    png_files = []
    for file in os.listdir(green_maps_dir):
        if file.endswith('.png'):
            png_files.append(file)
    
    # Sort by natural number order
    png_files.sort(key=natural_sort_key)
    
    # Return full paths
    return [os.path.join(green_maps_dir, file) for file in png_files]


def create_video(png_files, output_path, frame_rate=30, add_blur=False, blur_frames=3):
    """
    Create a video from PNG files.
    
    Args:
        png_files (list): List of PNG file paths
        output_path (str): Output video file path
        frame_rate (int): Frames per second for the video
        add_blur (bool): Whether to add blurring between frames
        blur_frames (int): Number of blur frames to insert between each image
    """
    if not png_files:
        print("No PNG files found!")
        return
    
    # Read first image to get dimensions
    first_img = cv2.imread(png_files[0])
    if first_img is None:
        print(f"Could not read first image: {png_files[0]}")
        return
    
    height, width, layers = first_img.shape
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, frame_rate, (width, height))
    
    print(f"Creating video with {len(png_files)} images at {frame_rate} FPS")
    print(f"Video dimensions: {width}x{height}")
    print(f"Blur effect: {'Enabled' if add_blur else 'Disabled'}")
    
    for i, png_file in enumerate(png_files):
        print(f"Processing image {i+1}/{len(png_files)}: {os.path.basename(png_file)}")
        
        # Read the current image
        img = cv2.imread(png_file)
        if img is None:
            print(f"Warning: Could not read {png_file}, skipping...")
            continue
        
        if add_blur and i > 0:
            # Read the previous image for blending
            prev_img = cv2.imread(png_files[i-1])
            if prev_img is not None:
                # Create blur frames between current and previous image
                for j in range(blur_frames):
                    # Calculate blend factor (0 = previous image, 1 = current image)
                    blend_factor = (j + 1) / (blur_frames + 1)
                    
                    # Blend images
                    blended = cv2.addWeighted(prev_img, 1 - blend_factor, img, blend_factor, 0)
                    
                    # Write the blended frame
                    video_writer.write(blended)
        
        # Write the current image frame
        video_writer.write(img)
    
    # Release resources
    video_writer.release()
    print(f"Video saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate a video from PNG files in maps/green_maps/",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python generate_green_video.py
  python generate_green_video.py --output output/videos/my_video.mp4
  python generate_green_video.py --frame-rate 15
  python generate_green_video.py --frame-rate 10 --add-blur
  python generate_green_video.py --frame-rate 5 --add-blur --blur-frames 5
        """
    )
    
    parser.add_argument(
        '--output', '-o',
        default='../../output/videos/a1g/green_maps_video.mp4',
        help='Output video file path (default: ../../output/videos/a1g/green_maps_video.mp4)'
    )
    
    parser.add_argument(
        '--frame-rate', '-f',
        type=int,
        default=30,
        help='Video frame rate in FPS (default: 30)'
    )
    
    parser.add_argument(
        '--add-blur',
        action='store_true',
        help='Add blurring/melding effect between frames'
    )
    
    parser.add_argument(
        '--blur-frames',
        type=int,
        default=3,
        help='Number of blur frames to insert between each image (default: 3)'
    )
    
    parser.add_argument(
        '--green-maps-dir',
        default='../../maps/a1g/green_maps',
        help='Path to green_maps directory (default: ../../maps/a1g/green_maps)'
    )
    
    args = parser.parse_args()
    
    # Check if green_maps directory exists
    if not os.path.exists(args.green_maps_dir):
        print(f"Error: Green maps directory '{args.green_maps_dir}' not found!")
        return
    
    # Get sorted PNG files
    png_files = get_sorted_png_files(args.green_maps_dir)
    
    if not png_files:
        print(f"No PNG files found in {args.green_maps_dir}")
        return
    
    print(f"Found {len(png_files)} PNG files")
    
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Create the video
    create_video(
        png_files=png_files,
        output_path=args.output,
        frame_rate=args.frame_rate,
        add_blur=args.add_blur,
        blur_frames=args.blur_frames
    )


if __name__ == "__main__":
    main()
