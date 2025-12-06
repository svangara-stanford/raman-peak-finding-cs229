#!/usr/bin/env python3
"""
Correct Bayesian counts CSV files by converting area values to actual peak heights.

The Bayesian method stores peak area in the "height" column, but for consistency
with other methods (NMF, EM), we want to convert these to actual peak heights
using the Lorentzian area formula: H = (2 * A) / (π * FWHM)

This script:
1. Processes all CSV files in counts/bayesian/{region}/
2. For each peak's "height" column (which contains area), converts to height
3. Uses the corresponding "width" column (FWHM) for the conversion
4. Replaces the height column values in place

Usage:
    python tools/correct_bayesian_area_to_height.py [--region {a1g,carbon,both}]
    python tools/correct_bayesian_area_to_height.py --region a1g
    python tools/correct_bayesian_area_to_height.py --region carbon
    python tools/correct_bayesian_area_to_height.py --region both
"""

import sys
import argparse
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from typing import List, Tuple

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.bayes_peak.lineshapes import area_to_height_lorentz


def setup_logging():
    """Set up logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)


def find_height_width_pairs(columns: List[str]) -> List[Tuple[str, str]]:
    """
    Find pairs of height and width columns for each peak.
    
    Parameters:
    -----------
    columns : List[str]
        List of column names
        
    Returns:
    --------
    List[Tuple[str, str]]
        List of (height_column, width_column) pairs
    """
    pairs = []
    
    # Find all height columns
    height_cols = [col for col in columns if col.endswith(' height')]
    
    for height_col in height_cols:
        # Extract peak name (everything before " height")
        peak_name = height_col[:-7]  # Remove " height"
        
        # Find corresponding width column
        width_col = f"{peak_name} width"
        
        if width_col in columns:
            pairs.append((height_col, width_col))
        else:
            logging.warning(f"Could not find width column '{width_col}' for height column '{height_col}'")
    
    return pairs


def convert_area_to_height(area: float, fwhm: float) -> float:
    """
    Convert Lorentzian peak area to height.
    
    Formula: H = (2 * A) / (π * FWHM)
    
    Parameters:
    -----------
    area : float
        Peak area (currently stored in "height" column)
    fwhm : float
        Full width at half maximum (from "width" column)
        
    Returns:
    --------
    float
        Peak height
    """
    if fwhm <= 0 or area <= 0:
        return 0.0
    
    # Use the same formula as in src/bayes_peak/lineshapes.py
    height = area_to_height_lorentz(area, fwhm)
    return float(height)


def process_csv_file(csv_path: Path, logger: logging.Logger, dry_run: bool = False) -> bool:
    """
    Process a single CSV file to convert area values to heights.
    
    Parameters:
    -----------
    csv_path : Path
        Path to the CSV file
    logger : logging.Logger
        Logger instance
    dry_run : bool
        If True, don't modify files, just report what would be changed
        
    Returns:
    --------
    bool
        True if successful, False otherwise
    """
    try:
        # Read CSV
        df = pd.read_csv(csv_path)
        
        if df.empty:
            logger.warning(f"  {csv_path.name}: Empty file, skipping")
            return False
        
        # Find height/width column pairs
        pairs = find_height_width_pairs(df.columns.tolist())
        
        if not pairs:
            logger.warning(f"  {csv_path.name}: No height/width column pairs found, skipping")
            return False
        
        # Track changes
        total_converted = 0
        total_zeros = 0
        
        # Process each peak (e.g., "a1g_c", "a1g_d", "eg")
        # For each peak, we pair its "height" column (containing area) with its "width" column (FWHM)
        for height_col, width_col in pairs:
            # Get area and FWHM values for this peak (entire columns)
            areas = df[height_col].values  # e.g., all values from "a1g_c height" column
            fwhms = df[width_col].values    # e.g., all values from "a1g_c width" column
            
            # Convert area to height row by row
            # For each row, use the area and FWHM from the SAME peak in that row
            heights = []
            for area, fwhm in zip(areas, fwhms):
                if pd.isna(area) or pd.isna(fwhm):
                    heights.append(0.0)
                    total_zeros += 1
                elif area == 0.0 or fwhm == 0.0:
                    heights.append(0.0)
                    total_zeros += 1
                else:
                    height = convert_area_to_height(float(area), float(fwhm))
                    heights.append(height)
                    if height > 0:
                        total_converted += 1
            
            # Replace height column
            df[height_col] = heights
        
        # Save the modified DataFrame
        if not dry_run:
            df.to_csv(csv_path, index=False)
            logger.info(f"  {csv_path.name}: Converted {total_converted} values, {total_zeros} zeros/NaN")
        else:
            logger.info(f"  {csv_path.name}: [DRY RUN] Would convert {total_converted} values, {total_zeros} zeros/NaN")
        
        return True
        
    except Exception as e:
        logger.error(f"  {csv_path.name}: Error processing - {e}")
        return False


def process_region(region: str, base_dir: Path, logger: logging.Logger, dry_run: bool = False) -> Tuple[int, int]:
    """
    Process all CSV files in a region directory.
    
    Parameters:
    -----------
    region : str
        Region name ("a1g" or "carbon")
    base_dir : Path
        Base directory (counts/bayesian)
    logger : logging.Logger
        Logger instance
    dry_run : bool
        If True, don't modify files
        
    Returns:
    --------
    Tuple[int, int]
        (successful_files, failed_files)
    """
    region_dir = base_dir / region
    
    if not region_dir.exists():
        logger.warning(f"Region directory {region_dir} does not exist, skipping")
        return 0, 0
    
    # Find all CSV files
    csv_files = sorted(region_dir.glob("*.csv"))
    
    if not csv_files:
        logger.warning(f"No CSV files found in {region_dir}")
        return 0, 0
    
    logger.info(f"\nProcessing {len(csv_files)} CSV files in {region_dir}")
    
    successful = 0
    failed = 0
    
    for csv_path in csv_files:
        if process_csv_file(csv_path, logger, dry_run):
            successful += 1
        else:
            failed += 1
    
    return successful, failed


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Convert Bayesian peak area values to actual peak heights",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process both regions (default)
  python tools/correct_bayesian_area_to_height.py
  
  # Process only A1g region
  python tools/correct_bayesian_area_to_height.py --region a1g
  
  # Process only Carbon region
  python tools/correct_bayesian_area_to_height.py --region carbon
  
  # Dry run (see what would be changed without modifying files)
  python tools/correct_bayesian_area_to_height.py --dry-run
        """
    )
    
    parser.add_argument('--region', type=str, default='both', choices=['a1g', 'carbon', 'both'],
                       help='Region to process (default: both)')
    parser.add_argument('--dry-run', action='store_true',
                       help='Dry run mode: show what would be changed without modifying files')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging()
    
    # Base directory
    base_dir = Path("counts/bayesian")
    
    if not base_dir.exists():
        logger.error(f"Base directory {base_dir} does not exist")
        return 1
    
    logger.info("=" * 60)
    logger.info("Bayesian Area-to-Height Conversion")
    logger.info("=" * 60)
    logger.info(f"Base directory: {base_dir.absolute()}")
    logger.info(f"Region: {args.region}")
    logger.info(f"Mode: {'DRY RUN' if args.dry_run else 'MODIFY FILES'}")
    logger.info("")
    logger.info("Formula: H = (2 * A) / (π * FWHM)")
    logger.info("  where A = area (current 'height' column value)")
    logger.info("        FWHM = full width at half maximum (from 'width' column)")
    logger.info("")
    
    total_successful = 0
    total_failed = 0
    
    # Process regions
    if args.region in ['a1g', 'both']:
        successful, failed = process_region('a1g', base_dir, logger, args.dry_run)
        total_successful += successful
        total_failed += failed
    
    if args.region in ['carbon', 'both']:
        successful, failed = process_region('carbon', base_dir, logger, args.dry_run)
        total_successful += successful
        total_failed += failed
    
    # Summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total files processed: {total_successful + total_failed}")
    logger.info(f"Successful: {total_successful}")
    logger.info(f"Failed: {total_failed}")
    
    if args.dry_run:
        logger.info("")
        logger.info("This was a DRY RUN - no files were modified")
        logger.info("Run without --dry-run to apply changes")
    
    if total_failed > 0:
        logger.warning(f"{total_failed} files failed to process. Check the log for details.")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

