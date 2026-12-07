"""Turning numerical results into images that can be displayed / saved (no processing happens here)."""

import io

import numpy as np
import cv2
from matplotlib.figure import Figure

METHODS = ["Sobel", "Laplacian", "LoG"]

# (file name, title) of the required images, in order, then the 3 bonus images.
REQUIRED = [
    ("01_original", "1. Original Cameraman (grayscale)"),
    ("02_noisy", "2. Noisy image"),
    ("03_sobel_output", "3. Sobel filter output"),
    ("04_laplacian_output", "4. Laplacian filter output"),
    ("05_log_output", "5. LoG filter output"),
    ("06_sobel_binary", "6. Sobel binary (threshold)"),
    ("07_laplacian_binary", "7. Laplacian binary (zero crossing)"),
    ("08_log_binary", "8. LoG binary (zero crossing)"),
    ("09_sobel_linked", "9. Sobel after local edge linking"),
    ("10_laplacian_linked", "10. Laplacian after local edge linking"),
    ("11_log_linked", "11. LoG after local edge linking"),
]
BONUS = [
    ("12_sobel_hough", "12. Sobel + Hough lines"),
    ("13_laplacian_hough", "13. Laplacian + Hough lines"),
    ("14_log_hough", "14. LoG + Hough lines"),
]
TITLES = dict(REQUIRED + BONUS)


def to_display_unsigned(x, percentile=99.5):
    """Scale a non-negative response (gradient magnitude) to 0..255 for display only."""
    x = np.abs(np.asarray(x, dtype=np.float64))
    limit = np.percentile(x, percentile)
    if limit <= 0:
        return np.zeros(x.shape, dtype=np.uint8)
    return np.clip(x * (255.0 / limit), 0, 255).astype(np.uint8)


def to_display_signed(x, percentile=99.5):
    """Scale a SIGNED response for display only: zero -> mid gray, negative darker, positive brighter."""
    x = np.asarray(x, dtype=np.float64)
    limit = np.percentile(np.abs(x), percentile)
    if limit <= 0:
        return np.full(x.shape, 128, dtype=np.uint8)
    return np.clip(128.0 + 127.0 * x / limit, 0, 255).astype(np.uint8)


def binary_to_u8(binary):
    return (np.asarray(binary) > 0).astype(np.uint8) * 255


def overlay_added_pixels(binary, linked):
    """RGB image: original edge pixels white, pixels added by the linking red."""
    out = np.zeros(binary.shape + (3,), dtype=np.uint8)
    out[binary > 0] = (255, 255, 255)
    out[(linked > 0) & (binary == 0)] = (255, 0, 0)
    return out


def overlay_hough(binary, segments):
    """RGB image: original edge pixels in gray, Hough line segments in red (so they are easy to tell apart)."""
    out = np.zeros(binary.shape + (3,), dtype=np.uint8)
    out[binary > 0] = (150, 150, 150)
    for x1, y1, x2, y2 in segments:
        cv2.line(out, (x1, y1), (x2, y2), (255, 0, 0), 1)
    return out


def build_output_images(results):
    """The 11 required images (+ 3 Hough images if available), as {file name: uint8 image}.

    Gray images are (M, N); RGB overlays are (M, N, 3) in RGB order.
    """
    m = results["methods"]
    images = {
        "01_original": results["original"],
        "02_noisy": results["noisy"],
        "03_sobel_output": to_display_unsigned(m["Sobel"]["response"]),
        "04_laplacian_output": to_display_signed(m["Laplacian"]["response"]),
        "05_log_output": to_display_signed(m["LoG"]["response"]),
        "06_sobel_binary": binary_to_u8(m["Sobel"]["binary"]),
        "07_laplacian_binary": binary_to_u8(m["Laplacian"]["binary"]),
        "08_log_binary": binary_to_u8(m["LoG"]["binary"]),
        "09_sobel_linked": binary_to_u8(m["Sobel"]["linked"]),
        "10_laplacian_linked": binary_to_u8(m["Laplacian"]["linked"]),
        "11_log_linked": binary_to_u8(m["LoG"]["linked"]),
    }
    if all(m[name]["hough_segments"] is not None for name in METHODS):
        for key, name in (("12_sobel_hough", "Sobel"), ("13_laplacian_hough", "Laplacian"), ("14_log_hough", "LoG")):
            images[key] = overlay_hough(m[name]["binary"], m[name]["hough_segments"])
    return images


def _show(ax, img, title):
    if img.ndim == 2:
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    else:
        ax.imshow(img)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def comparison_figure(images):
    """One matplotlib Figure with every result: a row per method, a column per processing step."""
    with_hough = "12_sobel_hough" in images
    ncols = 4 if with_hough else 3
    fig = Figure(figsize=(4 * ncols, 12), constrained_layout=True)
    ax = fig.subplots(4, ncols, squeeze=False)
    for a in ax.ravel():
        a.axis("off")

    _show(ax[0, 0], images["01_original"], TITLES["01_original"])
    _show(ax[0, 1], images["02_noisy"], TITLES["02_noisy"])
    for row, name in enumerate(METHODS, start=1):
        keys = [  # file names: outputs are 03-05, binaries 06-08, linked 09-11, Hough 12-14
            f"{row + 2:02d}_{name.lower()}_output",
            f"{row + 5:02d}_{name.lower()}_binary",
            f"{row + 8:02d}_{name.lower()}_linked",
        ]
        if with_hough:
            keys.append(f"{row + 11:02d}_{name.lower()}_hough")
        for col, key in enumerate(keys):
            _show(ax[row, col], images[key], TITLES[key])
    fig.suptitle("Edge detection, segmentation and edge linking: all results", fontsize=14)
    return fig


def figure_to_png_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    return buf.getvalue()
