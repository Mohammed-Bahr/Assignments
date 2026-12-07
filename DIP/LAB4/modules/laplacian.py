"""Laplacian edge detection (second derivative)."""

import numpy as np

from .convolution import correlate2d

# The two common 3x3 masks (both have a POSITIVE centre).
LAPLACIAN_MASKS = {
    "Mask 1 (4-neighbour)": np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float64),
    "Mask 2 (8-neighbour)": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float64),
}
DEFAULT_MASK = "Mask 1 (4-neighbour)"


def laplacian_response(img, mask):
    """Signed Laplacian response (float64). Negative values are kept: the zero-crossing step needs them."""
    return correlate2d(img, mask)
