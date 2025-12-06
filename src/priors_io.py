# src/priors_io.py
"""
I/O utilities for loading end-members (priors) CSV files.

This module provides functions to load and validate priors CSV files that define
peak windows and prior parameters for Bayesian peak detection.
"""

from __future__ import annotations
import csv
from pathlib import Path
from typing import Dict, List

from .types import PeakPrior


def load_end_members_csv(path: str | Path) -> List[Dict[str, str]]:
    """
    Load end-members CSV file and return all data rows.
    
    The CSV is expected to have the following columns (with variations):
    - Column 0: peak type/label/name (e.g., "A1g (charged)", "D", "G")
    - x (center): Peak center position
    - x (lower limit): Lower bound for peak center
    - x (upper limit): Upper bound for peak center
    - FWHM (lower limit): Lower bound for peak FWHM
    - FWHM (upper limit): Upper bound for peak FWHM
    
    Parameters:
        path: Path to the CSV file
        
    Returns:
        List of dictionaries, one per data row (excluding header).
        Each dict maps column headers to string values (preserving decimal precision).
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the file has no data rows or is missing required columns
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Priors CSV not found: {path}")
    
    rows: List[Dict[str, str]] = []
    with path.open(newline="", encoding="utf-8-sig") as f:  # utf-8-sig removes BOM
        reader = csv.DictReader(f)
        
        # Validate that we have the expected headers
        if reader.fieldnames is None:
            raise ValueError(f"Could not read headers from {path}")
        
        # Strip whitespace from fieldnames to normalize
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        
        # Expected headers (with some flexibility in naming)
        required_patterns = [
            "x (center)",
            "x (lower limit)",
            "x (upper limit)",
            "FWHM (lower limit)",
            "FWHM (upper limit)"
        ]
        
        # Check that all required patterns are present
        missing = []
        for pattern in required_patterns:
            if pattern not in reader.fieldnames:
                missing.append(pattern)
        
        if missing:
            raise ValueError(
                f"Missing required columns in {path}:\n"
                f"  Missing: {', '.join(missing)}\n"
                f"  Found: {', '.join(reader.fieldnames)}"
            )
        
        # Read all data rows
        for row_idx, row in enumerate(reader):
            # Keep original string values (numeric conversion happens at use site)
            rows.append(row)
    
    if not rows:
        raise ValueError(f"No peak data rows found in {path}")
    
    return rows


def get_peak_label(row: Dict[str, str]) -> str:
    """
    Extract the peak label/name from a priors row.
    
    Tries multiple possible column names to be flexible with CSV formats.
    
    Parameters:
        row: Dictionary from load_end_members_csv()
        
    Returns:
        Peak label string, or empty string if not found
    """
    # Try various possible column names for the label
    for key in ["peak type", "label", "name", ""]:
        if key in row and row[key]:
            return row[key].strip()
    return ""


def convert_row_to_floats(row: Dict[str, str]) -> Dict[str, float | str]:
    """
    Convert numeric columns in a priors row to floats.
    
    Parameters:
        row: Dictionary from load_end_members_csv()
        
    Returns:
        Dictionary with numeric values converted to float, label kept as string
    """
    result = {}
    
    # Keep label as string
    result["label"] = get_peak_label(row)
    
    # Convert numeric fields
    numeric_fields = [
        "x (center)",
        "x (lower limit)",
        "x (upper limit)",
        "FWHM (lower limit)",
        "FWHM (upper limit)"
    ]
    
    for field in numeric_fields:
        if field in row:
            try:
                result[field] = float(row[field])
            except (ValueError, TypeError) as e:
                raise ValueError(
                    f"Could not convert '{field}' = '{row[field]}' to float: {e}"
                )
    
    return result


def rows_to_peak_priors(priors_rows: List[Dict[str, str]]) -> List[PeakPrior]:
    """
    Convert raw CSV rows into `PeakPrior` objects used by detection modules.

    Parameters
    ----------
    priors_rows:
        Rows returned by `load_end_members_csv`.

    Returns
    -------
    List[PeakPrior]
        Ordered list of peak priors mirroring the CSV order.
    """
    priors: List[PeakPrior] = []

    for idx, row in enumerate(priors_rows):
        converted = convert_row_to_floats(row)
        label = converted.get("label", "") or f"peak_{idx}"
        name = (
            label.lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
        )
        name = "".join(c if c.isalnum() or c == "_" else "_" for c in name)
        priors.append(
            PeakPrior(
                name=name,
                center_min=float(converted["x (lower limit)"]),
                center_max=float(converted["x (upper limit)"]),
                fwhm_min=float(converted["FWHM (lower limit)"]),
                fwhm_max=float(converted["FWHM (upper limit)"]),
            )
        )

    return priors


def priors_rows_to_windows(priors_rows: List[Dict[str, str]]):
    """
    Convert priors CSV rows into PeakWindow objects for Bayesian engine.
    
    Parameters:
        priors_rows: List of row dictionaries from load_end_members_csv()
        
    Returns:
        Dictionary mapping peak names to PeakWindow objects
    """
    from .bayes_peak.priors import PeakWindow
    
    windows = {}
    
    for idx, row in enumerate(priors_rows):
        # Convert to floats
        converted = convert_row_to_floats(row)
        label = converted["label"]
        
        # Generate a peak name: use label if available, else "peak_N"
        if label:
            # Sanitize label to make a valid Python identifier
            peak_name = label.lower().replace(" ", "_").replace("(", "").replace(")", "")
            # Remove special characters
            peak_name = "".join(c if c.isalnum() or c == "_" else "_" for c in peak_name)
        else:
            peak_name = f"peak_{idx}"
        
        # Create PeakWindow
        windows[peak_name] = PeakWindow(
            mu_min=converted["x (lower limit)"],
            mu_max=converted["x (upper limit)"],
            fwhm_min=converted["FWHM (lower limit)"],
            fwhm_max=converted["FWHM (upper limit)"]
        )
    
    return windows


def load_priors(region: str, priors_path: str | Path | None = None) -> List[PeakPrior]:
    """
    Convenience helper to load canonical peak priors for a known region.

    Parameters
    ----------
    region:
        Region identifier (e.g. "a1g", "carbon").
    priors_path:
        Optional override path to a priors CSV. When provided, `region` is only used
        for logging/validation.

    Returns
    -------
    List[PeakPrior]
        Peak prior objects ordered as in the source CSV.
    """
    region = region.lower()
    if priors_path is None:
        default_map = {
            "a1g": Path("data/end_members_a1g.csv"),
            "carbon": Path("data/end_members_carbon.csv"),
            "default": Path("data/end_members_default.csv"),
        }
        if region in default_map:
            priors_path = default_map[region]
        else:
            raise ValueError(
                f"Unknown region '{region}'. Provide priors_path explicitly or use one of {sorted(default_map)}."
            )
    priors_path = Path(priors_path)
    rows = load_end_members_csv(priors_path)
    return rows_to_peak_priors(rows)

