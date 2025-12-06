"""
Mapping utilities for spatial data processing.
"""

import numpy as np
from scipy.ndimage import gaussian_filter


def reshape_to_grid(data: np.ndarray, grid_size: int) -> np.ndarray:
    """
    Reshape a 1D array to a 2D grid.
    
    Parameters:
    -----------
    data : np.ndarray
        1D array of data points
    grid_size : int
        Size of the square grid (grid_size x grid_size)
        
    Returns:
    --------
    np.ndarray
        2D grid of shape (grid_size, grid_size)
        
    Notes:
    ------
    Assumes data is ordered as: (0,0), (0,1), ..., (0,grid_size-1), (1,0), ...
    """
    if len(data) != grid_size * grid_size:
        raise ValueError(f"Data length ({len(data)}) must equal grid_size² ({grid_size * grid_size})")
    
    return data.reshape(grid_size, grid_size)


def smooth_map(grid: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """
    Apply Gaussian smoothing to a 2D grid.
    
    Parameters:
    -----------
    grid : np.ndarray
        2D grid to smooth
    sigma : float
        Standard deviation for Gaussian smoothing
        
    Returns:
    --------
    np.ndarray
        Smoothed 2D grid
    """
    if sigma <= 0:
        return grid
    
    return gaussian_filter(grid, sigma=sigma)