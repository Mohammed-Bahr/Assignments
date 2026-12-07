"""
Basic 2-D filtering used by every filter in the project.

Padding (boundary handling): the image is padded by REFLECTION (numpy 'reflect', which is the
same as OpenCV's default BORDER_REFLECT_101: ... c b | a b c d | c b ...). The output has the
same size as the input and is returned as float64, so negative (signed) responses are kept.
"""

import numpy as np


def correlate2d(img, kernel):
    """Apply a mask to an image:  out(y, x) = sum_ij kernel(i, j) * img(y + i - cy, x + j - cx).

    This is what "applying a mask" means in the textbook (correlation). For the symmetric masks
    (Laplacian, Gaussian) it is identical to convolution; for the Sobel masks the only difference
    is the sign of Gx / Gy, so the gradient magnitude is the same.

    The loop runs over the (few) kernel entries, and every step is a whole-image NumPy operation.
    """
    img = np.asarray(img, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("The image must be a 2-D (grayscale) array.")
    if kernel.ndim != 2 or kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError("The mask must be 2-D with an odd number of rows and columns.")

    kh, kw = kernel.shape
    py, px = kh // 2, kw // 2
    padded = np.pad(img, ((py, py), (px, px)), mode="reflect")
    height, width = img.shape

    out = np.zeros((height, width), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            weight = kernel[i, j]
            if weight != 0.0:
                out += weight * padded[i : i + height, j : j + width]
    return out
