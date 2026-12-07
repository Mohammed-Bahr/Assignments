"""Zero-crossing detection on a signed response (Laplacian or LoG)."""

import numpy as np

# The four pairs of opposite neighbours, as (dy, dx) offsets from the centre pixel.
OPPOSITE_PAIRS = [
    ((-1, 0), (1, 0)),  # top / bottom
    ((0, -1), (0, 1)),  # left / right
    ((-1, -1), (1, 1)),  # top-left / bottom-right
    ((-1, 1), (1, -1)),  # top-right / bottom-left
]


def zero_crossing(response, contrast_threshold=0.0):
    """Binary map (uint8, 1 = zero crossing) of a signed response.

    A pixel is an edge if AT LEAST ONE of its four opposite neighbour pairs has different signs
    (and, optionally, the two values differ by at least `contrast_threshold`, which suppresses weak
    sign changes caused by noise; 0 = no suppression).

    Conventions
      * zero counts as NON-NEGATIVE (sign "+"); so (-3, 0) is a crossing but (0, 0) and (0, 4) are not.
      * border pixels use reflect padding, so a border pixel never creates a crossing by itself.
    """
    r = np.asarray(response, dtype=np.float64)
    if r.ndim != 2:
        raise ValueError("The response must be a 2-D array.")
    if contrast_threshold < 0:
        raise ValueError("The contrast threshold must be >= 0.")

    height, width = r.shape
    padded = np.pad(r, 1, mode="reflect")

    def neighbour(dy, dx):
        return padded[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]

    edge = np.zeros(r.shape, dtype=bool)
    for (ay, ax), (by, bx) in OPPOSITE_PAIRS:
        a, b = neighbour(ay, ax), neighbour(by, bx)
        signs_differ = (a >= 0) != (b >= 0)
        strong_enough = np.abs(a - b) >= contrast_threshold
        edge |= signs_differ & strong_enough
    return edge.astype(np.uint8)
