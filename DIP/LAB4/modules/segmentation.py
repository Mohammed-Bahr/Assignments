"""Turning filter outputs into binary (0 / 1) images."""

import numpy as np

from .zero_crossing import zero_crossing


def threshold_segmentation(magnitude, threshold):
    """Sobel: 1 where the gradient magnitude >= threshold, else 0."""
    if threshold < 0:
        raise ValueError("The Sobel threshold must be >= 0.")
    return (np.asarray(magnitude) >= threshold).astype(np.uint8)


def zero_crossing_segmentation(response, contrast_threshold=0.0):
    """Laplacian / LoG: 1 where a zero crossing is detected, else 0."""
    return zero_crossing(response, contrast_threshold)
