#!/usr/bin/env python3
"""
Combine multiple videos into a single grid video.

This script takes multiple video files and/or folders containing videos as input,
then creates a single video with all videos displayed in a grid layout so they
can be viewed simultaneously.

Usage:
    python combine_videos.py --inputs video1.mp4 folder1/ video2.mp4 --output combined.mp4
    python combine_videos.py --inputs *.mp4 --output grid_video.mp4 --grid-size 2x2
"""

import os
import glob
import cv2
import numpy as np
from pathlib import Path
import argparse
import math
from typing import List, Tuple, Optional


def discover_video_files(input_paths: List[str]) -> List[str]:
    """
    Discover all video files from the given input paths.
    
    Args:
        input_paths: List of file paths and/or folder paths
        
    Returns:
        List of video file paths
    """
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm', '.m4v'}
    video_files = []
    
    for path in input_paths:
        path = Path(path)
        
        if path.is_file():
            # Single file
            if path.suffix.lower() in video_extensions:
                video_files.append(str(path))
            else:
                print(f"Warning: {path} is not a recognized video file, skipping...")
                
        elif path.is_dir():
            # Directory - find all video files
            for ext in video_extensions:
                pattern = str(path / f"*{ext}")
                found_files = glob.glob(pattern)
                video_files.extend(found_files)
                
        else:
            # Try glob pattern
            found_files = glob.glob(path)
            for file_path in found_files:
                file_path = Path(file_path)
                if file_path.is_file() and file_path.suffix.lower() in video_extensions:
                    video_files.append(str(file_path))
    
    # Remove duplicates and sort
    video_files = sorted(list(set(video_files)))
    return video_files


def calculate_grid_size(num_videos: int, preferred_grid: Optional[Tuple[int, int]] = None) -> Tuple[int, int]:
    """
    Calculate optimal grid size for the given number of videos.
    
    Args:
        num_videos: Number of videos to arrange
        preferred_grid: Preferred grid size as (rows, cols), if None auto-calculate
        
    Returns:
        Tuple of (rows, cols)
    """
    if preferred_grid:
        rows, cols = preferred_grid
        if rows * cols >= num_videos:
            return rows, cols
        else:
            print(f"Warning: Preferred grid {preferred_grid} too small for {num_videos} videos, auto-calculating...")
    
    # Calculate optimal grid size (prefer square-ish layouts)
    sqrt_videos = math.sqrt(num_videos)
    rows = math.ceil(sqrt_videos)
    cols = math.ceil(num_videos / rows)
    
    return rows, cols


def resize_video_frame(frame: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """
    Resize a video frame to target size while maintaining aspect ratio.
    
    Args:
        frame: Input video frame
        target_size: Target (width, height)
        
    Returns:
        Resized frame
    """
    target_width, target_height = target_size
    frame_height, frame_width = frame.shape[:2]
    
    # Calculate scaling factor to fit within target size
    scale_w = target_width / frame_width
    scale_h = target_height / frame_height
    scale = min(scale_w, scale_h)
    
    # Calculate new dimensions
    new_width = int(frame_width * scale)
    new_height = int(frame_height * scale)
    
    # Resize frame
    resized = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
    
    # Create canvas with target size and center the resized frame
    canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    
    # Calculate position to center the frame
    start_y = (target_height - new_height) // 2
    start_x = (target_width - new_width) // 2
    
    canvas[start_y:start_y + new_height, start_x:start_x + new_width] = resized
    
    return canvas


def add_video_label(frame: np.ndarray, label: str) -> np.ndarray:
    """
    Add a label to the top of a video frame.
    
    Args:
        frame: Input video frame
        label: Label text to add
        
    Returns:
        Frame with label added
    """
    frame_with_label = frame.copy()
    height, width = frame.shape[:2]
    
    # Set text properties
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.5, width / 1000)  # Scale font size based on frame width
    thickness = max(1, int(width / 500))  # Scale thickness based on frame width
    color = (255, 255, 255)  # White text
    
    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    
    # Position text at top center
    x = (width - text_width) // 2
    y = text_height + 10
    
    # Add semi-transparent background rectangle
    overlay = frame_with_label.copy()
    cv2.rectangle(overlay, (x - 5, y - text_height - 5), 
                  (x + text_width + 5, y + baseline + 5), 
                  (0, 0, 0), -1)  # Black background
    
    # Blend the overlay with the original frame
    alpha = 0.7  # Transparency factor
    cv2.addWeighted(overlay, alpha, frame_with_label, 1 - alpha, 0, frame_with_label)
    
    # Add the text
    cv2.putText(frame_with_label, label, (x, y), font, font_scale, color, thickness)
    
    return frame_with_label


def combine_videos(video_files: List[str], output_path: str, 
                  grid_size: Optional[Tuple[int, int]] = None,
                  frame_rate: int = 30,
                  add_labels: bool = True,
                  cell_size: Optional[Tuple[int, int]] = None) -> None:
    """
    Combine multiple videos into a single grid video.
    
    Args:
        video_files: List of video file paths
        output_path: Output video file path
        grid_size: Grid size as (rows, cols), if None auto-calculate
        frame_rate: Output video frame rate
        add_labels: Whether to add video labels
        cell_size: Size of each cell as (width, height), if None auto-calculate
    """
    if not video_files:
        print("No video files found!")
        return
    
    print(f"Found {len(video_files)} video files:")
    for i, video_file in enumerate(video_files):
        print(f"  {i+1}. {os.path.basename(video_file)}")
    
    # Calculate grid size
    rows, cols = calculate_grid_size(len(video_files), grid_size)
    print(f"Using grid layout: {rows}x{cols}")
    
    # Open all video files
    video_captures = []
    video_properties = []
    
    for video_file in video_files:
        cap = cv2.VideoCapture(video_file)
        if not cap.isOpened():
            print(f"Warning: Could not open video {video_file}, skipping...")
            continue
            
        video_captures.append(cap)
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        video_properties.append({
            'fps': fps,
            'frame_count': frame_count,
            'width': width,
            'height': height,
            'filename': os.path.basename(video_file)
        })
        
        print(f"  {os.path.basename(video_file)}: {width}x{height}, {fps:.1f} FPS, {frame_count} frames")
    
    if not video_captures:
        print("No valid video files could be opened!")
        return
    
    # Calculate cell size if not provided
    if cell_size is None:
        # Use the smallest video dimensions as base, scaled down if needed
        min_width = min(props['width'] for props in video_properties)
        min_height = min(props['height'] for props in video_properties)
        
        # Scale down if videos are too large
        max_cell_width = 400
        max_cell_height = 300
        
        if min_width > max_cell_width or min_height > max_cell_height:
            scale_w = max_cell_width / min_width
            scale_h = max_cell_height / min_height
            scale = min(scale_w, scale_h)
            cell_width = int(min_width * scale)
            cell_height = int(min_height * scale)
        else:
            cell_width = min_width
            cell_height = min_height
    else:
        cell_width, cell_height = cell_size
    
    print(f"Cell size: {cell_width}x{cell_height}")
    
    # Calculate output video dimensions
    output_width = cols * cell_width
    output_height = rows * cell_height
    
    print(f"Output video dimensions: {output_width}x{output_height}")
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, frame_rate, (output_width, output_height))
    
    if not video_writer.isOpened():
        print(f"Error: Could not create output video writer for {output_path}")
        return
    
    # Process frames
    frame_count = 0
    max_frames = max(props['frame_count'] for props in video_properties)
    
    print(f"Processing {max_frames} frames...")
    
    while frame_count < max_frames:
        # Create output frame
        output_frame = np.zeros((output_height, output_width, 3), dtype=np.uint8)
        
        # Process each video
        for i, (cap, props) in enumerate(zip(video_captures, video_properties)):
            if frame_count < props['frame_count']:
                # Read frame
                ret, frame = cap.read()
                if ret:
                    # Resize frame to cell size
                    resized_frame = resize_video_frame(frame, (cell_width, cell_height))
                    
                    # Add label if requested
                    if add_labels:
                        label = props['filename'].replace('.mp4', '').replace('.avi', '').replace('.mov', '')
                        resized_frame = add_video_label(resized_frame, label)
                    
                    # Calculate position in grid
                    row = i // cols
                    col = i % cols
                    
                    # Place frame in output
                    start_y = row * cell_height
                    end_y = start_y + cell_height
                    start_x = col * cell_width
                    end_x = start_x + cell_width
                    
                    output_frame[start_y:end_y, start_x:end_x] = resized_frame
        
        # Write output frame
        video_writer.write(output_frame)
        frame_count += 1
        
        if frame_count % 30 == 0:  # Progress update every 30 frames
            print(f"Processed {frame_count}/{max_frames} frames...")
    
    # Clean up
    for cap in video_captures:
        cap.release()
    video_writer.release()
    
    print(f"Combined video saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Combine multiple videos into a single grid video",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Combine specific video files
  python combine_videos.py --inputs video1.mp4 video2.mp4 video3.mp4 --output combined.mp4
  
  # Combine all videos in a folder
  python combine_videos.py --inputs /path/to/videos/ --output grid_video.mp4
  
  # Mix files and folders
  python combine_videos.py --inputs video1.mp4 folder1/ video2.mp4 --output combined.mp4
  
  # Specify grid size
  python combine_videos.py --inputs *.mp4 --output grid.mp4 --grid-size 2x2
  
  # Custom cell size and frame rate
  python combine_videos.py --inputs videos/ --output combined.mp4 --cell-size 300x200 --frame-rate 15
        """
    )
    
    parser.add_argument(
        '--inputs', '-i',
        nargs='+',
        required=True,
        help='Input video files and/or folders containing videos'
    )
    
    parser.add_argument(
        '--output', '-o',
        required=True,
        help='Output video file path'
    )
    
    parser.add_argument(
        '--grid-size',
        help='Grid size as RxC (e.g., 2x2, 3x4). If not specified, auto-calculated.'
    )
    
    parser.add_argument(
        '--cell-size',
        help='Size of each cell as WIDTHxHEIGHT (e.g., 400x300). If not specified, auto-calculated.'
    )
    
    parser.add_argument(
        '--frame-rate', '-f',
        type=int,
        default=30,
        help='Output video frame rate in FPS (default: 30)'
    )
    
    parser.add_argument(
        '--no-labels',
        action='store_true',
        help='Do not add video labels to each cell'
    )
    
    args = parser.parse_args()
    
    # Parse grid size
    grid_size = None
    if args.grid_size:
        try:
            rows, cols = map(int, args.grid_size.split('x'))
            grid_size = (rows, cols)
        except ValueError:
            print("Error: Grid size must be in format RxC (e.g., 2x2)")
            return
    
    # Parse cell size
    cell_size = None
    if args.cell_size:
        try:
            width, height = map(int, args.cell_size.split('x'))
            cell_size = (width, height)
        except ValueError:
            print("Error: Cell size must be in format WIDTHxHEIGHT (e.g., 400x300)")
            return
    
    # Discover video files
    video_files = discover_video_files(args.inputs)
    
    if not video_files:
        print("No video files found in the specified inputs!")
        return
    
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Combine videos
    combine_videos(
        video_files=video_files,
        output_path=args.output,
        grid_size=grid_size,
        frame_rate=args.frame_rate,
        add_labels=not args.no_labels,
        cell_size=cell_size
    )


if __name__ == "__main__":
    main()
