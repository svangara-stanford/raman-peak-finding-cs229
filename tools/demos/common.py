"""
Shared utilities for peak detection demo scripts.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from src.bayes_peak.priors import PeakWindow
from src.preprocessing import preprocess_spectrum
from src.priors_io import convert_row_to_floats, load_end_members_csv, priors_rows_to_windows
from src.peak_detection import DetectedPeak, DetectionResult

DEFAULT_CLIP_LOWER = 200.0
DEFAULT_CLIP_UPPER = 800.0
DEFAULT_SELECTION_PATH = Path("output/demos/selection.json")
WINDOW_ALIAS = {
    "a1g_charged": "a1g_c",
    "a1g_discharged": "a1g_d",
    "eg": "eg",
}

DemoDetector = Callable[
    [np.ndarray, np.ndarray, Mapping[str, PeakWindow], Sequence[str]],
    DetectionResult,
]


@dataclass(frozen=True)
class SpectrumSelection:
    filename: str
    line_index: int


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_wavenumbers(data_dir: Path) -> np.ndarray:
    path = data_dir / "x-scale.txt"
    if not path.exists():
        raise FileNotFoundError(f"Wavenumber axis not found at {path}")
    return np.loadtxt(path)


def load_or_create_selection(
    selection_path: Path,
    seed: int,
    num_spectra: int,
    data_dir: Path,
    exclude: Sequence[str] = ("x-scale.txt", "end members.xlsx"),
) -> List[SpectrumSelection]:
    if selection_path.exists():
        with selection_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        return [
            SpectrumSelection(filename=item["filename"], line_index=item["line_index"])
            for item in payload
        ]

    rng = random.Random(seed)
    spectrum_files = sorted(
        [
            f
            for f in data_dir.glob("*.txt")
            if f.name not in exclude and not f.name.startswith("~$")
        ],
        key=lambda p: p.name,
    )
    if not spectrum_files:
        raise ValueError(f"No spectrum files found in {data_dir}")

    selections: List[SpectrumSelection] = []
    for _ in range(num_spectra):
        file_path = rng.choice(spectrum_files)
        with file_path.open("r", encoding="utf-8") as fh:
            lines = fh.readlines()
        if not lines:
            raise ValueError(f"No spectra found in {file_path}")
        line_index = rng.randrange(len(lines))
        selections.append(SpectrumSelection(filename=file_path.name, line_index=line_index))

    ensure_directory(selection_path.parent)
    with selection_path.open("w", encoding="utf-8") as fh:
        json.dump(
            [
                {"filename": sel.filename, "line_index": sel.line_index}
                for sel in selections
            ],
            fh,
            indent=2,
        )

    return selections


def load_raw_spectrum(
    data_dir: Path,
    selection: SpectrumSelection,
    wavenumbers: np.ndarray,
) -> np.ndarray:
    file_path = data_dir / selection.filename
    if not file_path.exists():
        raise FileNotFoundError(f"Spectrum file not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if idx == selection.line_index:
                stripped = line.strip()
                if not stripped:
                    raise ValueError(
                        f"Empty spectrum at line {selection.line_index} in {file_path}"
                    )
                numeric_line = stripped.replace(",", " ")
                data = np.fromstring(numeric_line, sep=" ")
                break
        else:
            raise ValueError(
                f"Line {selection.line_index} not found in {file_path}. "
                f"File contains {idx + 1} lines."
            )

    if data.size == 0:
        raise ValueError(
            f"Unable to parse numeric spectrum for {selection.filename} line {selection.line_index}"
        )

    target_len = len(wavenumbers)
    if data.size < target_len:
        padded = np.zeros(target_len, dtype=np.float64)
        padded[: data.size] = data
        return padded
    if data.size > target_len:
        return data[:target_len]
    return data


def preprocess_and_clip(
    wavenumbers: np.ndarray,
    raw_spectrum: np.ndarray,
    clip_lower: float = DEFAULT_CLIP_LOWER,
    clip_upper: float = DEFAULT_CLIP_UPPER,
) -> Tuple[np.ndarray, np.ndarray]:
    mask = (wavenumbers >= clip_lower) & (wavenumbers <= clip_upper)
    clipped_wavenumbers = wavenumbers[mask]

    processed = preprocess_spectrum(
        wavenumbers,
        raw_spectrum,
        clip_lower=clip_lower,
        clip_upper=clip_upper,
    )

    if processed.shape[0] != clipped_wavenumbers.shape[0]:
        raise ValueError(
            "Processed spectrum length does not match clipped wavenumber axis "
            f"({processed.shape[0]} vs {clipped_wavenumbers.shape[0]})."
        )

    return clipped_wavenumbers, processed


def load_peak_windows(priors_path: Path) -> Tuple[Dict[str, PeakWindow], List[str]]:
    rows = load_end_members_csv(priors_path)
    windows_raw = priors_rows_to_windows(rows)

    windows: Dict[str, PeakWindow] = {}
    ordered_names: List[str] = []

    for row in rows:
        converted = convert_row_to_floats(row)
        sanitized = converted["label"].lower().replace(" ", "_").replace("(", "").replace(")", "")
        sanitized = "".join(c if c.isalnum() or c == "_" else "_" for c in sanitized)
        alias = WINDOW_ALIAS.get(sanitized, sanitized)
        window = windows_raw[sanitized]
        windows[alias] = window
        ordered_names.append(alias)

    return windows, ordered_names


def _lorentzian_curve(
    wavenumbers: np.ndarray,
    center: float,
    width: float,
    area: float,
) -> np.ndarray:
    if width <= 0 or area <= 0:
        return np.zeros_like(wavenumbers)
    gamma = width / 2.0
    if gamma <= 0:
        return np.zeros_like(wavenumbers)
    height = area / (np.pi * gamma)
    return height * (gamma**2) / ((wavenumbers - center) ** 2 + gamma**2)


def plot_detection_result(
    method_name: str,
    selection: SpectrumSelection,
    wavenumbers: np.ndarray,
    processed: np.ndarray,
    detection_result: DetectionResult,
    expected_ids: Sequence[str],
    windows: Mapping[str, PeakWindow],
    output_path: Path,
) -> None:
    colors = {
        name: color
        for name, color in zip(
            expected_ids,
            [
                "#e41a1c",
                "#4daf4a",
                "#377eb8",
                "#ff7f00",
                "#984ea3",
                "#f781bf",
            ],
        )
    }

    completed = detection_result.ensure_all_peaks(expected_ids)
    peaks_by_id = {peak.identifier: peak for peak in completed.peaks}

    fig, ax_spectrum = plt.subplots(1, 1, figsize=(12, 9))

    ax_spectrum.plot(wavenumbers, processed, color="black", linewidth=1.5)

    for peak_id in expected_ids:
        window = windows.get(peak_id)
        if window is None:
            continue
        color = colors.get(peak_id, "#777777")
        ax_spectrum.axvspan(
            window.mu_min,
            window.mu_max,
            color=color,
            alpha=0.15,
        )

    total_fit = np.zeros_like(wavenumbers)
    has_any_component = False

    for peak_id in expected_ids:
        peak = peaks_by_id.get(peak_id)
        if peak is None or peak.confidence <= 0.0:
            continue
        width = float(max(peak.width, 1e-9))
        gamma = width / 2.0
        # Bayesian detection returns area in peak.height, other methods return height
        if method_name.lower().startswith("bayesian"):
            # For Bayesian: peak.height is area, use directly
            area = float(peak.height)
        else:
            # For EM and other methods: peak.height is height, convert to area
            area = float(peak.height) * np.pi * gamma
        curve = _lorentzian_curve(wavenumbers, peak.center, width, area)
        if np.any(curve):
            has_any_component = True
            total_fit += curve
            ax_spectrum.plot(
                wavenumbers,
                curve,
                color=colors.get(peak_id, "#777777"),
                linewidth=2.0,
            )
            ax_spectrum.axvline(
                peak.center,
                color=colors.get(peak_id, "#777777"),
                linestyle="--",
                linewidth=1.2,
            )

    if has_any_component:
        ax_spectrum.plot(
            wavenumbers,
            total_fit,
            color="#2c2c2c",
            linewidth=2.0,
            linestyle="--",
        )

    ax_spectrum.set_xlabel("Wavenumber (cm⁻¹)", fontsize=54, fontweight='bold')
    ax_spectrum.set_ylabel("Intensity (a.u.)", fontsize=54, fontweight='bold')
    ax_spectrum.tick_params(axis='both', which='major', labelsize=45)
    ax_spectrum.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def run_demo(
    *,
    method_name: str,
    detect_callable: DemoDetector,
    data_dir: Path,
    output_dir: Path,
    priors_path: Path,
    selection_path: Path = DEFAULT_SELECTION_PATH,
    seed: int = 2025,
    num_spectra: int = 10,
    clip_lower: float = DEFAULT_CLIP_LOWER,
    clip_upper: float = DEFAULT_CLIP_UPPER,
) -> List[Path]:
    ensure_directory(output_dir)

    wavenumbers_axis = load_wavenumbers(data_dir)
    windows, expected_ids = load_peak_windows(priors_path)
    selections = load_or_create_selection(
        selection_path=selection_path,
        seed=seed,
        num_spectra=num_spectra,
        data_dir=data_dir,
    )

    saved_paths: List[Path] = []

    for selection in selections:
        raw = load_raw_spectrum(data_dir, selection, wavenumbers_axis)
        clipped_wavenumbers, processed = preprocess_and_clip(
            wavenumbers_axis,
            raw,
            clip_lower=clip_lower,
            clip_upper=clip_upper,
        )

        detection_result = detect_callable(clipped_wavenumbers, processed, windows, expected_ids)

        output_file = output_dir / f"{Path(selection.filename).stem}_line_{selection.line_index:03d}.png"
        plot_detection_result(
            method_name=method_name,
            selection=selection,
            wavenumbers=clipped_wavenumbers,
            processed=processed,
            detection_result=detection_result,
            expected_ids=expected_ids,
            windows=windows,
            output_path=output_file,
        )
        saved_paths.append(output_file)

    return saved_paths

