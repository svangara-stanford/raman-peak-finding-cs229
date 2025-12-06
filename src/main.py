# src/main.py

import os
import glob
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

from preprocessing import load_spectrum, subtract_baseline, denoise
from mapping       import reshape_to_grid, smooth_map
from utils         import load_params


def process_timepoint(file_path: str, wavenumbers: np.ndarray, grid_size: int) -> dict:
    """
    Process a single timepoint file and return a dict of smoothed spatial maps
    for each spectrum (preprocessed only, no peak fitting).
    """
    spectra = load_spectrum(file_path)
    results = []

    for spec in spectra:
        y = subtract_baseline(wavenumbers, spec)
        y = denoise(y)
        # Store the preprocessed spectrum (no peak fitting)
        results.append({'processed_spectrum': y})

    # Create a simple map of the processed spectrum intensity
    maps = {}
    processed_spectra = [r['processed_spectrum'] for r in results]
    
    # Calculate mean intensity for each spectrum as a simple metric
    mean_intensities = [np.mean(ps) for ps in processed_spectra]
    grid = reshape_to_grid(mean_intensities, grid_size)
    maps['mean_intensity'] = smooth_map(grid, sigma=1.0)

    return maps


def plot_peak_detection_results(x, y, total_fit, engine, theta_map, ax):
    """
    Plot peak detection results with optional background display.
    
    Parameters:
    -----------
    x : np.ndarray
        Wavenumber axis
    y : np.ndarray
        Observed intensities
    total_fit : np.ndarray
        Total model fit
    engine : BayesPeakEngine
        The Bayesian engine instance
    theta_map : dict
        Parameter dictionary (posterior mean or MAP)
    ax : matplotlib.axes.Axes
        Axes to plot on
    """
    # Plot data
    ax.plot(x, y, 'k-', alpha=0.7, label='Data')
    
    # Plot total fit
    ax.plot(x, total_fit, '--', color='purple', lw=2, label='Total Fit')
    
    # Show background separately (thin)
    if getattr(engine, "Phi", None) is not None and "beta" in theta_map:
        bg = engine.Phi @ theta_map["beta"]
        ax.plot(x, bg, ':', color='gray', lw=1.2, label='Smooth background')
    
    ax.set_xlabel('Wavenumber (cm⁻¹)')
    ax.set_ylabel('Intensity')
    ax.legend()
    ax.grid(True, alpha=0.3)


def run_all(params_path: str = None) -> None:
    """
    Load configuration, process every timepoint, save maps & summaries,
    and generate quick-look figures (preprocessing only).
    """
    # 1) Load config and prepare output directory
    # if no params_path passed, look in src/config/params.yaml next to this file
    if params_path is None:
       pkg_dir     = os.path.dirname(__file__)
       params_path = os.path.join(pkg_dir, "config", "params.yaml")
    cfg = load_params(params_path)
    base_dir    = os.path.dirname(params_path)
    data_dir    = os.path.abspath(os.path.join(base_dir, cfg['data_dir']))
    x_scale_path= os.path.abspath(os.path.join(base_dir, cfg['x_scale_path']))
    wavenumbers = np.loadtxt(x_scale_path)

    out_dir   = os.path.abspath(os.path.join(base_dir, cfg['output_dir']))

    # 2) Read wavenumbers and locate time-series files
    wavenumbers = np.loadtxt(x_scale_path)
    txt_files = [
        f for f in glob.glob(os.path.join(data_dir, "*.txt"))
        if os.path.basename(f).split(".")[0].isdigit()
    ]
    txt_files = sorted(
        txt_files,
        key=lambda p: int(os.path.basename(p).split(".")[0])
    )

    # 3) Infer grid size (assumes square)
    n_pixels = np.loadtxt(txt_files[0]).shape[0]
    grid_size = int(np.sqrt(n_pixels))

    # 4) Build an empty xarray Dataset
    times = [int(os.path.basename(p).split(".")[0]) for p in txt_files]

    # Create dataset with mean intensity as the main variable
    ds = xr.Dataset(
        data_vars={
            'mean_intensity': (("time", "y", "x"),
                    np.full((len(times), grid_size, grid_size), np.nan))
        },
        coords={
            "time": times,
            "y": np.arange(grid_size),
            "x": np.arange(grid_size),
        }
    )

    # 5) Process each timepoint and fill the Dataset
    for ti, fp in enumerate(txt_files):
        maps = process_timepoint(fp, wavenumbers, grid_size)
        for varname, gridmap in maps.items():
            ds[varname][ti, :, :] = gridmap

    # 6) Persist results
    ds.to_netcdf(os.path.join(out_dir, "preprocessed_maps.nc"))
    df = ds.to_dataframe().reset_index()
    df.to_parquet(os.path.join(out_dir, "preprocessed_summary.parquet"))

    # 7) Quick-look heatmaps at t=first time
    t0 = times[0]
    plt.figure(figsize=(5, 4))
    ds['mean_intensity'].sel(time=t0).plot()
    plt.title(f"Mean Intensity @ time {t0}")
    plt.tight_layout()
    out_png = os.path.join(out_dir, f"mean_intensity_t{t0}.png")
    plt.savefig(out_png)
    plt.close()

    print(f"Finished preprocessing. Results in: {out_dir}")


if __name__ == "__main__":
    run_all()
