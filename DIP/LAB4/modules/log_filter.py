"""Laplacian of Gaussian (LoG): Gaussian smoothing followed by the Laplacian."""

import numpy as np

from .convolution import correlate2d
from .laplacian import laplacian_response


def gaussian_kernel(size, sigma):
    """Normalized (sum = 1) 2-D Gaussian mask:  g(x, y) = exp(-(x^2 + y^2) / (2 sigma^2))."""
    if size < 3 or size % 2 == 0:
        raise ValueError("The Gaussian kernel size must be an odd number >= 3.")
    if sigma <= 0:
        raise ValueError("The Gaussian sigma must be > 0.")
    half = size // 2
    ax = np.arange(-half, half + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return kernel / kernel.sum()


def log_response(img, size, sigma, mask):
    """Return (smoothed image, signed LoG response).

    1. smoothed = Gaussian(img)       2. LoG = Laplacian(smoothed)  (signed, not normalized)
    """
    smoothed = correlate2d(img, gaussian_kernel(size, sigma))
    return smoothed, laplacian_response(smoothed, mask)
