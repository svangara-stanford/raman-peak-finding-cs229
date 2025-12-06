# Carbon Peak Mapping Scripts

This directory contains six scripts for generating colormap visualizations from carbon peak data in `counts/counts_carbon/` CSV files.

## Scripts Overview

### 1. `generate_u3_maps.py`
Creates U3 peak intensity maps with pink/purple colorbar.

**Features:**
- Filters U3 peaks by confidence threshold (default: 0.99)
- Applies height cutoffs (max_height, min_height)
- Pink/purple gradient colormap: black → dark purple → purple → pink → light pink → almost white
- Standardized colorbar across all maps
- Edge blending and blurring options
- Y-axis flip transformation (same as a1g scripts)

**Output:** `maps/carbon/u3/*.png`

**Usage:**
```bash
python generate_u3_maps.py --max-height 1000 --min-height 50 --confidence-threshold 0.99
python generate_u3_maps.py --no-legend  # Generate clean images without text overlays
```

### 2. `generate_d_maps.py`
Creates D peak intensity maps with orange colorbar.

**Features:**
- Filters D peaks by confidence threshold (default: 0.99)
- Applies height cutoffs (max_height, min_height)
- Orange gradient colormap: black → dark orange → orange → light orange → almost white
- Standardized colorbar across all maps
- Edge blending and blurring options
- Y-axis flip transformation

**Output:** `maps/carbon/d/*.png`

**Usage:**
```bash
python generate_d_maps.py --max-height 5000 --min-height 100 --confidence-threshold 0.99
```

### 3. `generate_g_maps.py`
Creates G peak intensity maps with purple colorbar.

**Features:**
- Filters G peaks by confidence threshold (default: 0.99)
- Applies height cutoffs (max_height, min_height)
- Purple gradient colormap: black → indigo → purple → light purple → almost white
- Standardized colorbar across all maps
- Edge blending and blurring options
- Y-axis flip transformation

**Output:** `maps/carbon/g/*.png`

**Usage:**
```bash
python generate_g_maps.py --max-height 5000 --min-height 100 --confidence-threshold 0.99
```

### 4. `generate_u_maps.py`
Creates combined U peak intensity maps (U1+U2+U3) with pink colorbar.

**Features:**
- Combines U1, U2, and U3 heights
- Filters by confidence threshold (default: 0.99) - requires at least one U peak to have high confidence
- Applies height cutoffs (max_height, min_height)
- Pink gradient colormap: black → dark magenta → hot pink → pink → light pink → almost white
- Standardized colorbar across all maps
- Edge blending and blurring options
- Y-axis flip transformation

**Output:** `maps/carbon/u/*.png`

**Usage:**
```bash
python generate_u_maps.py --max-height 10000 --min-height 50 --confidence-threshold 0.99
```

### 5. `generate_DG_ratio_maps.py`
Creates D/G ratio maps showing D/(D+G) or G/(D+G) ratios.

**Features:**
- Filters D and G peaks by confidence threshold (default: 0.99)
- Calculates D/(D+G) ratio by default, or G/(D+G) with `--gd` flag
- Blue gradient for D/(D+G): black → dark blue → blue → light blue → almost white
- Yellow gradient for G/(D+G): black → dark yellow → yellow → light yellow → almost white
- Height cutoffs (max_height, min_height)
- Standardized colorbar (0 to 1 ratio)
- Edge blending and blurring options
- Y-axis flip transformation

**Output:** `maps/carbon/DG_ratio/*.png`

**Usage:**
```bash
# D/(D+G) ratio (default)
python generate_DG_ratio_maps.py --confidence-threshold 0.99

# G/(D+G) ratio
python generate_DG_ratio_maps.py --gd --confidence-threshold 0.99
```

### 6. `generate_DG_maps.py`
Creates ratio-based maps showing D vs G dominance (similar to a1g script).

**Features:**
- Same logic as `tools/a1g/generate_combined_maps.py` but adapted for D and G peaks
- Green = Strong D dominance (D > 1.5× G)
- Red = Strong G dominance (G > 1.5× D)
- Yellow = Mixed (heights within 50% of each other)
- Black = Low signal/confidence
- Three colorbars: D height, G height, and D/(D+G) ratio
- Height cutoff (max_height_cutoff, default: 5000)
- Edge blending and blurring options
- Y-axis flip transformation

**Output:** `maps/carbon/DG/*.png`

**Usage:**
```bash
python generate_DG_maps.py --max-height-cutoff 5000 --confidence-threshold 0.95
```

## Common Arguments

All scripts support these common arguments:

- `--counts-dir`: Directory containing CSV files (default: `../../counts/counts_carbon`)
- `--output-dir`: Output directory for maps
- `--verbose, -v`: Verbose output
- `--scale, -s`: Scale factor for image size (default: 10)
- `--blur, -b`: Smoothing intensity (default: 1.0)
- `--edge-blend`: Edge blending strength (default: 0.3)
- `--no-legend`: Generate clean images without colorbar, title, or explanatory text

## Data Structure

The scripts expect CSV files with columns:
- `x`, `y`: Coordinates
- `d height`, `d confidence`: D peak height and confidence
- `g height`, `g confidence`: G peak height and confidence
- `u1 height`, `u1 confidence`: U1 peak height and confidence
- `u2 height`, `u2 confidence`: U2 peak height and confidence
- `u3 height`, `u3 confidence`: U3 peak height and confidence

## Transformations Applied

All scripts apply the same transformations as the a1g scripts:
1. Y-axis flip using `np.flipud()` 
2. Edge blending for smooth boundaries
3. Gaussian blurring (legacy parameter)
4. Global statistics normalization for consistent colorbars

## Output Directories

- `maps/carbon/u3/`: U3 peak intensity maps
- `maps/carbon/d/`: D peak intensity maps
- `maps/carbon/g/`: G peak intensity maps
- `maps/carbon/u/`: Combined U peak intensity maps (U1+U2+U3)
- `maps/carbon/DG_ratio/`: D/G ratio maps  
- `maps/carbon/DG/`: D vs G dominance maps