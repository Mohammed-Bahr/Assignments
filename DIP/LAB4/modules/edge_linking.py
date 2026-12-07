"""Local edge linking (textbook "local processing")."""

import numpy as np
import cv2


def angular_difference(a, b):
    """Smallest absolute difference between two directions given in RADIANS, in [0, pi].

    Handles the wraparound: +179 deg and -179 deg are 2 deg apart, not 358 deg.
    """
    d = np.abs(a - b) % (2.0 * np.pi)
    return np.minimum(d, 2.0 * np.pi - d)


def local_edge_linking(binary, magnitude, direction, E, A_deg, window=3):
    """Link edge pixels that lie close to each other and have similar gradient properties.

    For every pixel q and every EDGE pixel p in the (window x window) neighbourhood of q:

        | M(p) - M(q) | <= E          (magnitude difference)
        | a(p) - a(q) | <  A          (direction difference, with wraparound)

    If both hold for at least one such p, q is linked, i.e. it becomes an edge pixel. Pixels that
    already are edges stay edges, so the result contains the original binary image.

    binary    : 0/1 image to link (it is NOT modified; a new array is returned)
    magnitude : gradient magnitude (same units as E)
    direction : gradient direction in RADIANS
    E         : magnitude threshold (>= 0)
    A_deg     : direction threshold in DEGREES (> 0)
    window    : odd neighbourhood size (3 = the 8-neighbourhood)

    Border: outside the image there are no edge pixels, and magnitude / direction use reflect padding.
    """
    binary = np.asarray(binary)
    if not (binary.shape == magnitude.shape == direction.shape):
        raise ValueError("binary, magnitude and direction must have the same shape.")
    if E < 0:
        raise ValueError("The magnitude threshold E must be >= 0.")
    if A_deg <= 0:
        raise ValueError("The direction threshold A must be > 0.")
    if window < 3 or window % 2 == 0:
        raise ValueError("The neighbourhood window must be an odd number >= 3.")

    A = np.deg2rad(A_deg)
    r = window // 2
    height, width = binary.shape

    padded_edge = np.pad(binary.astype(bool), r, mode="constant", constant_values=False)
    padded_mag = np.pad(magnitude, r, mode="reflect")
    padded_dir = np.pad(direction, r, mode="reflect")

    linked = np.zeros((height, width), dtype=bool)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0:
                continue
            ys, xs = slice(r + dy, r + dy + height), slice(r + dx, r + dx + width)
            neighbour_is_edge = padded_edge[ys, xs]
            similar = (np.abs(magnitude - padded_mag[ys, xs]) <= E) & (
                angular_difference(direction, padded_dir[ys, xs]) < A
            )
            linked |= neighbour_is_edge & similar

    return (binary.astype(bool) | linked).astype(np.uint8)


def count_components(binary):
    """Number of 8-connected groups of edge pixels (fewer groups = better linked edges)."""
    count, _ = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
    return int(count - 1)  # label 0 is the background
