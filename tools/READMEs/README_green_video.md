# Green Maps Video Generator

The `generate_green_video.py` script creates MP4 videos from PNG files in the `maps/green_maps/` directory.

## Features

- **Numerical Ordering**: Sorts PNG files by numerical order (0.png, 1.png, 2.png...) instead of lexicographic order
- **Configurable Frame Rate**: Control the video playback speed through command line arguments
- **Optional Blur Effect**: Add smooth transitions between frames with configurable blur intensity
- **Automatic Dimension Detection**: Automatically detects image dimensions from the first PNG file

## Requirements

- Python 3.10+
- OpenCV (cv2) - automatically installed via conda
- PNG files in `maps/green_maps/` directory

## Usage

### Basic Usage

```bash
# Create a video with default settings (30 FPS, no blur)
# Saves to output/videos/green_maps_video.mp4
python tools/generate_green_video.py

# Specify output filename
python tools/generate_green_video.py --output output/videos/my_video.mp4
```

### Advanced Usage

```bash
# Control frame rate
python tools/generate_green_video.py --frame-rate 15

# Add blur effect between frames
python tools/generate_green_video.py --add-blur

# Customize blur intensity (more frames = smoother transitions)
python tools/generate_green_video.py --add-blur --blur-frames 5

# Combine all options
python tools/generate_green_video.py \
    --output output/videos/high_quality_video.mp4 \
    --frame-rate 10 \
    --add-blur \
    --blur-frames 8
```

## Command Line Options

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--output` | `-o` | `output/videos/green_maps_video.mp4` | Output video file path |
| `--frame-rate` | `-f` | `30` | Video frame rate in FPS |
| `--add-blur` | | `False` | Enable blurring between frames |
| `--blur-frames` | | `3` | Number of blur frames between images |
| `--green-maps-dir` | | `maps/green_maps` | Path to green_maps directory |

## How It Works

1. **File Discovery**: Scans the `maps/green_maps/` directory for PNG files
2. **Natural Sorting**: Sorts files by numerical order (0.png, 1.png, 2.png...) using regex extraction
3. **Dimension Detection**: Reads the first image to determine video dimensions
4. **Frame Processing**: 
   - If blur is enabled, creates intermediate frames between consecutive images
   - Each intermediate frame is a weighted blend of the previous and current image
5. **Video Creation**: Writes all frames to an MP4 file using OpenCV

## Blur Effect Details

When `--add-blur` is enabled, the script creates smooth transitions between consecutive images:

- **Blur Frames**: The `--blur-frames` parameter controls how many intermediate frames are created
- **Blending**: Each intermediate frame is a weighted average of the previous and current image
- **Smooth Transitions**: More blur frames = smoother transitions but larger file size

Example with `--blur-frames 3`:
- Frame 1: 100% previous image
- Frame 2: 75% previous + 25% current
- Frame 3: 50% previous + 50% current  
- Frame 4: 25% previous + 75% current
- Frame 5: 100% current image

## Output

The script generates an MP4 video file with:
- **Format**: MP4 (H.264 codec)
- **Dimensions**: Automatically detected from PNG files
- **Frame Rate**: Configurable via `--frame-rate` argument
- **Quality**: High quality, suitable for presentations and analysis

## Examples

### Quick Preview Video
```bash
python tools/generate_green_video.py --frame-rate 5
```
Creates a slower video for detailed frame-by-frame analysis.

### Smooth Presentation Video
```bash
python tools/generate_green_video.py \
    --frame-rate 10 \
    --add-blur \
    --blur-frames 5
```
Creates a smooth video with gentle transitions between frames.

### High-Speed Overview
```bash
python tools/generate_green_video.py --frame-rate 60
```
Creates a fast video for quick overview of all maps.

## Troubleshooting

### Common Issues

1. **"No module named 'cv2'"**: Install OpenCV via conda:
   ```bash
   conda install -c conda-forge opencv
   ```

2. **Large file sizes**: Reduce blur frames or frame rate:
   ```bash
   python tools/generate_green_video.py --frame-rate 15 --blur-frames 2
   ```

3. **Video too fast/slow**: Adjust frame rate:
   ```bash
   # Slower playback
   python tools/generate_green_video.py --frame-rate 5
   
   # Faster playback  
   python tools/generate_green_video.py --frame-rate 60
   ```

### Performance Tips

- **Lower frame rates** (5-15 FPS) are better for analysis
- **Higher frame rates** (30-60 FPS) are better for smooth playback
- **Fewer blur frames** (2-3) for smaller file sizes
- **More blur frames** (5-8) for smoother transitions

## File Organization

The script expects PNG files to be named numerically:
```
maps/green_maps/
├── 0.png
├── 1.png
├── 2.png
├── ...
├── 113.png
```

Files are processed in numerical order, not alphabetical order.
