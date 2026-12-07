"""Sobel edge detection (first derivative)."""

import numpy as np

from .convolution import correlate2d

# Masks (x grows to the right, y grows downwards, as in image coordinates).
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)


def sobel_gradients(img):
    """Return (Gx, Gy, magnitude, direction).

    Gx, Gy    : horizontal / vertical gradients (signed, float64)
    magnitude : sqrt(Gx^2 + Gy^2)  -- raw Sobel scale (the masks are NOT divided by 8), so a
                step edge of 255 gray levels gives about 1020; this is the scale the Sobel
                threshold and the edge-linking threshold E are expressed in.
    direction : atan2(Gy, Gx) in RADIANS, range (-pi, pi]
    """
    gx = correlate2d(img, SOBEL_X)
    gy = correlate2d(img, SOBEL_Y)
    magnitude = np.sqrt(gx**2 + gy**2)
    direction = np.arctan2(gy, gx)
    return gx, gy, magnitude, direction
