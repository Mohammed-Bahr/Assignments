"""The whole experiment as one function: numerical processing only (no plotting, no Streamlit)."""

from dataclasses import dataclass

import numpy as np

from .edge_linking import local_edge_linking, count_components
from .hough_transform import hough_lines
from .laplacian import LAPLACIAN_MASKS, DEFAULT_MASK, laplacian_response
from .log_filter import log_response
from .noise import NOISE_TYPES, add_noise
from .segmentation import threshold_segmentation, zero_crossing_segmentation
from .sobel import sobel_gradients


@dataclass
class Params:
    """Every adjustable parameter, with the default values used when the application starts."""

    # noise
    noise_type: str = "Gaussian"
    noise_amount: float = 0.05
    noise_seed: int = 0
    # Sobel
    sobel_threshold: float = 100.0
    # Laplacian (the LoG uses the same mask)
    laplacian_mask: str = DEFAULT_MASK
    lap_zc_threshold: float = 0.0
    # LoG
    log_sigma: float = 1.0
    log_kernel_size: int = 5
    log_zc_threshold: float = 0.0
    # local edge linking
    link_E: float = 4.0
    link_A: float = 2.0  # degrees
    link_window: int = 3
    # Hough (bonus)
    use_hough: bool = True
    hough_threshold: int = 60
    hough_min_length: int = 30
    hough_max_gap: int = 5
    hough_max_lines: int = 30


def validate(p):
    if p.noise_type not in NOISE_TYPES:
        raise ValueError(f"Unknown noise type '{p.noise_type}'.")
    if p.laplacian_mask not in LAPLACIAN_MASKS:
        raise ValueError(f"Unknown Laplacian mask '{p.laplacian_mask}'.")
    if p.log_kernel_size < 3 or p.log_kernel_size % 2 == 0:
        raise ValueError("The Gaussian kernel size must be an odd number >= 3.")
    if p.log_sigma <= 0:
        raise ValueError("The Gaussian sigma must be > 0.")


def run_pipeline(original, p):
    """Run the complete experiment. The original image is never modified.

    Returns a dict with the original / noisy images and, for each method ("Sobel", "Laplacian",
    "LoG"): the filter response, the binary image, the linked image and (bonus) the Hough segments.
    """
    validate(p)
    original = np.asarray(original)
    if original.ndim != 2:
        raise ValueError("The input must be a grayscale image.")

    # The noisy image is created ONCE and given to all three filters.
    noisy = add_noise(original, p.noise_type, p.noise_amount, p.noise_seed)
    f = noisy.astype(np.float64)
    mask = LAPLACIAN_MASKS[p.laplacian_mask]

    # 1) filters (signed responses are kept as float64)
    _, _, sobel_mag, sobel_dir = sobel_gradients(f)
    lap = laplacian_response(f, mask)
    smoothed, log = log_response(f, p.log_kernel_size, p.log_sigma, mask)

    # 2) segmentation -> binary images
    sobel_bin = threshold_segmentation(sobel_mag, p.sobel_threshold)
    lap_bin = zero_crossing_segmentation(lap, p.lap_zc_threshold)
    log_bin = zero_crossing_segmentation(log, p.log_zc_threshold)

    # 3) gradient information used by the linking.
    #    Sobel: its own gradient.  Laplacian / LoG have no direction, so we take the Sobel gradient of
    #    the image they were computed from: the noisy image (Laplacian) / the Gaussian-smoothed image (LoG).
    _, _, log_mag, log_dir = sobel_gradients(smoothed)
    grads = {
        "Sobel": (sobel_mag, sobel_dir),
        "Laplacian": (sobel_mag, sobel_dir),
        "LoG": (log_mag, log_dir),
    }

    methods = {}
    for name, response, binary in (("Sobel", sobel_mag, sobel_bin), ("Laplacian", lap, lap_bin), ("LoG", log, log_bin)):
        mag, direction = grads[name]
        linked = local_edge_linking(binary, mag, direction, p.link_E, p.link_A, p.link_window)
        entry = {
            "response": response,
            "binary": binary,
            "linked": linked,
            "grad_magnitude": mag,
            "components_binary": count_components(binary),
            "components_linked": count_components(linked),
            "hough_segments": None,
        }
        # 4) bonus: global edge linking with the Hough transform (applied to the binary image)
        if p.use_hough:
            entry["hough_segments"] = hough_lines(
                binary, p.hough_threshold, p.hough_min_length, p.hough_max_gap, p.hough_max_lines
            )
        methods[name] = entry

    return {"original": original, "noisy": noisy, "methods": methods}
