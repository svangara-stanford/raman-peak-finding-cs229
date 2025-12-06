# src/cli_args.py
"""
Shared CLI argument definitions and validation for priors and clipping configuration.

This module provides reusable helpers for scripts that need to accept:
- --priors-file: Short name for priors CSV (opens data/end_members_<name>.csv)
- --lower-clip, --upper-clip: X-axis clipping window bounds
"""

from __future__ import annotations
import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List

# Determine the data directory relative to this file's location
DATA_DIR = Path(__file__).parent.parent / "data"


@dataclass(frozen=True)
class ClipWindow:
    """
    Represents a wavenumber clipping window.
    
    Attributes:
        lower: Lower bound (inclusive) in cm⁻¹
        upper: Upper bound (inclusive) in cm⁻¹
    """
    lower: float
    upper: float
    
    def __post_init__(self):
        """Validate that lower < upper."""
        if not (self.lower < self.upper):
            raise ValueError(
                f"Invalid clip window: lower={self.lower}, upper={self.upper}. "
                f"Require lower < upper."
            )


def add_priors_arg(parser: argparse.ArgumentParser) -> None:
    """
    Add --priors-file / --priors_file argument to an ArgumentParser.
    
    Parameters:
        parser: ArgumentParser instance to add the argument to
    """
    parser.add_argument(
        "--priors-file", "--priors_file",
        required=True,
        type=str,
        dest="priors_file",
        help=(
            "Short name for priors CSV; opens data/end_members_<name>.csv. "
            "Example: 'default' opens data/end_members_default.csv, "
            "'carbon' opens data/end_members_carbon.csv"
        )
    )


def add_clip_args(parser: argparse.ArgumentParser) -> None:
    """
    Add --lower-clip / --upper-clip arguments to an ArgumentParser.
    
    Parameters:
        parser: ArgumentParser instance to add the arguments to
    """
    parser.add_argument(
        "--lower-clip", "--lower_clip",
        required=True,
        type=float,
        dest="lower_clip",
        help="Lower bound of x-axis clipping window in cm⁻¹ (inclusive)"
    )
    parser.add_argument(
        "--upper-clip", "--upper_clip",
        required=True,
        type=float,
        dest="upper_clip",
        help="Upper bound of x-axis clipping window in cm⁻¹ (inclusive)"
    )


def resolve_priors_path(name: str) -> Path:
    """
    Resolve a short priors name to an absolute path.
    
    Parameters:
        name: Short name (e.g., 'default', 'carbon')
        
    Returns:
        Absolute path to data/end_members_<name>.csv
        
    Raises:
        FileNotFoundError: If the priors file doesn't exist, with a helpful
                          message listing available files
    """
    path = DATA_DIR / f"end_members_{name}.csv"
    if not path.exists():
        # List available priors files to help the user
        available = list(DATA_DIR.glob("end_members_*.csv"))
        available_names = [f.stem.replace("end_members_", "") for f in available]
        
        raise FileNotFoundError(
            f"Missing priors CSV: {path}\n"
            f"Available priors: {', '.join(available_names) if available_names else 'none'}\n"
            f"(Files in {DATA_DIR})"
        )
    return path


def parse_clip_window(args: argparse.Namespace) -> ClipWindow:
    """
    Parse clip window from parsed arguments.
    
    Parameters:
        args: Parsed argparse Namespace containing lower_clip and upper_clip
        
    Returns:
        ClipWindow instance
        
    Raises:
        ValueError: If lower >= upper
    """
    lower = float(args.lower_clip)
    upper = float(args.upper_clip)
    return ClipWindow(lower, upper)


def list_available_priors() -> List[str]:
    """
    List available priors files in the data directory.
    
    Returns:
        List of short names (e.g., ['default', 'carbon', 'a1g'])
    """
    available = list(DATA_DIR.glob("end_members_*.csv"))
    return [f.stem.replace("end_members_", "") for f in available]

