# Generic Video Generation Script

The `generate_video.py` script creates timelapse videos from PNG files in any directory.

## Features

- **Generic input/output**: Accepts any input directory and output path
- **Natural sorting**: Sorts PNG files by numerical order (1.png, 2.png, ..., 10.png, 11.png)
- **Frame numbering**: Adds frame numbers as overlay on each frame
- **Blur effects**: Optional smooth transitions between frames
- **Customizable frame rate**: Control video playback speed
- **Auto directory creation**: Creates output directories if they don't exist

## Usage

```bash
python generate_video.py --input-dir <PNG_DIRECTORY> --output-path <OUTPUT_VIDEO_PATH>
```

### Required Arguments

- `--input-dir, -i`: Directory containing PNG files
- `--output-path, -o`: Output video file path (including filename and extension)

### Optional Arguments

- `--frame-rate, -f`: Video frame rate in FPS (default: 30)
- `--add-blur`: Add blurring/melding effect between frames
- `--blur-frames`: Number of blur frames to insert between each image (default: 3)

## Examples

### Basic Usage
```bash
# Create U3 timelapse video
python generate_video.py --input-dir ../../maps/carbon/u3 --output-path ../../output/videos/u3_timelapse.mp4

# Create D/G ratio timelapse video
python generate_video.py --input-dir ../../maps/carbon/DG_ratio --output-path ../../output/videos/dg_ratio_timelapse.mp4

# Create A1G timelapse video
python generate_video.py --input-dir ../../maps/a1g/ratio_based --output-path ../../output/videos/a1g_timelapse.mp4
```

### Advanced Usage
```bash
# Slower frame rate for detailed viewing
python generate_video.py --input-dir ../../maps/carbon/u3 --output-path u3_video.mp4 --frame-rate 15

# Add smooth transitions between frames
python generate_video.py --input-dir ../../maps/carbon/DG --output-path dg_video.mp4 --add-blur --blur-frames 5

# High-quality smooth video
python generate_video.py --input-dir ../../maps/carbon/u3 --output-path smooth_u3.mp4 --frame-rate 60 --add-blur --blur-frames 10
```

## Input Requirements

- PNG files should be named with numbers (e.g., `0.png`, `1.png`, `2.png`, etc.)
- Files will be sorted in natural numerical order
- All PNG files in the directory will be included in the video

## Output

- Creates MP4 video files using H.264 codec
- Adds frame number overlay in top-right corner
- Automatically creates output directories if they don't exist
- Reports progress during video creation

## Technical Details

- Uses OpenCV for video processing
- Supports any PNG image dimensions
- Frame numbers are scaled based on image size
- Blur effect creates smooth transitions by blending consecutive frames
- Video dimensions match the first PNG file in the sequence
