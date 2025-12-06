#!/usr/bin/env python3
"""
Generate a video from combined ratio-based maps showing time evolution.

This script reads PNG files from maps/ratio_based/ and creates an MP4 video
showing the time evolution of a1gc vs a1gd dominance across all frames.
"""

import os
import glob
import cv2
import numpy as np
from pathlib import Path
import argparse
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


def add_frame_number(img, frame_num):
    """
    Add frame number overlay to an image.
    
    Args:
        img (numpy.ndarray): Input image
        frame_num (str): Frame number to display
        
    Returns:
        numpy.ndarray: Image with frame number overlay
    """
    # Create a copy of the image
    img_with_text = img.copy()
    
    # Get image dimensions
    height, width = img.shape[:2]
    
    # Set text properties
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(1.0, width / 800)  # Scale font size based on image width
    thickness = max(2, int(width / 400))  # Scale thickness based on image width
    color = (255, 255, 255)  # White text
    
    # Create text
    text = f"Frame {frame_num}"
    
    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    
    # Position text in top-right corner with some padding
    padding = 10
    x = width - text_width - padding
    y = text_height + padding
    
    # Add semi-transparent background rectangle
    overlay = img_with_text.copy()
    cv2.rectangle(overlay, (x - padding//2, y - text_height - padding//2), 
                  (x + text_width + padding//2, y + baseline + padding//2), 
                  (0, 0, 0), -1)  # Black background
    
    # Blend the overlay with the original image
    alpha = 0.7  # Transparency factor
    cv2.addWeighted(overlay, alpha, img_with_text, 1 - alpha, 0, img_with_text)
    
    # Add the text
    cv2.putText(img_with_text, text, (x, y), font, font_scale, color, thickness)
    
    return img_with_text


def get_sorted_png_files(ratio_maps_dir):
    """
    Get PNG files sorted by numerical order.
    
    Args:
        ratio_maps_dir (str): Path to ratio_based directory
        
    Returns:
        list: Sorted list of PNG file paths
    """
    png_files = []
    for file in os.listdir(ratio_maps_dir):
        if file.endswith('.png'):
            png_files.append(file)
    
    # Sort by natural number order
    png_files.sort(key=natural_sort_key)
    
    # Return full paths
    return [os.path.join(ratio_maps_dir, file) for file in png_files]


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
        
        # Extract frame number from filename
        frame_num = os.path.basename(png_file).replace('.png', '')
        
        # Add frame number overlay
        img_with_frame = add_frame_number(img, frame_num)
        
        if add_blur and i > 0:
            # Read the previous image for blending
            prev_img = cv2.imread(png_files[i-1])
            if prev_img is not None:
                # Add frame number to previous image too
                prev_frame_num = os.path.basename(png_files[i-1]).replace('.png', '')
                prev_img_with_frame = add_frame_number(prev_img, prev_frame_num)
                
                # Create blur frames between current and previous image
                for j in range(blur_frames):
                    # Calculate blend factor (0 = previous image, 1 = current image)
                    blend_factor = (j + 1) / (blur_frames + 1)
                    
                    # Blend images
                    blended = cv2.addWeighted(prev_img_with_frame, 1 - blend_factor, img_with_frame, blend_factor, 0)
                    
                    # Write the blended frame
                    video_writer.write(blended)
        
        # Write the current image frame with frame number
        video_writer.write(img_with_frame)
    
    # Release resources
    video_writer.release()
    print(f"Video saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate a video from PNG files in maps/ratio_based/",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python generate_combined_video.py
  python generate_combined_video.py --output-dir output/videos --output-name my_video.mp4
  python generate_combined_video.py --maps-dir ../../maps/red_maps --output-name red_video.mp4
  python generate_combined_video.py --frame-rate 15
  python generate_combined_video.py --frame-rate 10 --add-blur
  python generate_combined_video.py --frame-rate 5 --add-blur --blur-frames 5
        """
    )
    
    parser.add_argument(
        '--output-dir', '-d',
        default='../../output/videos/a1g',
        help='Output directory for video file (default: ../../output/videos/a1g)'
    )
    
    parser.add_argument(
        '--output-name', '-n',
        default='combined_maps_video.mp4',
        help='Output video filename (default: combined_maps_video.mp4)'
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
        '--maps-dir', '-m',
        default='../../maps/a1g/ratio_based',
        help='Directory containing PNG map files (default: ../../maps/a1g/ratio_based)'
    )
    
    args = parser.parse_args()
    
    # Check if maps directory exists
    if not os.path.exists(args.maps_dir):
        print(f"Error: Maps directory '{args.maps_dir}' not found!")
        return
    
    # Get sorted PNG files
    png_files = get_sorted_png_files(args.maps_dir)
    
    if not png_files:
        print(f"No PNG files found in {args.maps_dir}")
        return
    
    print(f"Found {len(png_files)} PNG files")
    
    # Construct output path from output directory and filename
    output_path = os.path.join(args.output_dir, args.output_name)
    
    # Create output directory if it doesn't exist
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    
    print(f"Output video: {output_path}")
    
    # Create the video
    create_video(
        png_files=png_files,
        output_path=output_path,
        frame_rate=args.frame_rate,
        add_blur=args.add_blur,
        blur_frames=args.blur_frames
    )


if __name__ == "__main__":
    main()
