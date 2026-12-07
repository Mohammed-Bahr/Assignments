"""Loading the input image (always returned as an 8-bit grayscale array) and the demo fallback."""

import os

import numpy as np
import cv2

# Names tried (in this order) inside the assets folder.
DEFAULT_NAMES = ["cameraman.png", "cameraman.jpg", "cameraman.jpeg", "cameraman.tif", "cameraman.tiff", "cameraman.bmp"]


def to_gray_uint8(img):
    """Make sure the array is an (M, N) uint8 grayscale image."""
    if img is None:
        raise ValueError("The image could not be decoded.")
    if img.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        img = cv2.cvtColor(img, code)
    if img.dtype != np.uint8:
        img = cv2.normalize(img.astype(np.float64), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def load_gray_from_path(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)  # converts color files to grayscale
    if img is None:
        raise ValueError(f"Could not read the image '{path}'.")
    return to_gray_uint8(img)


def load_gray_from_bytes(data):
    """Decode an uploaded file (bytes) as grayscale."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("The uploaded file is not a valid image.")
    return to_gray_uint8(img)


def make_demo_image(h=256, w=256, seed=0):
    """Synthetic 'cameraman-like' scene, used only if assets/cameraman.png is missing."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    img = np.where(y < h * 0.65, 170 - 40 * (y / h), 90.0)  # sky gradient / ground
    img = img + 12 * np.sin(x / 3.0) * (y >= h * 0.65)  # texture on the ground
    body = (abs(x - w * 0.4) < w * 0.10) & (y > h * 0.35) & (y < h * 0.85)
    head = ((x - w * 0.4) ** 2 + (y - h * 0.28) ** 2) < (h * 0.07) ** 2
    tripod = (abs(x - w * 0.72) < 3) & (y > h * 0.4)
    img = np.where(body, 30, img)
    img = np.where(head, 60, img)
    img = np.where(tripod, 20, img)
    img = img + rng.normal(0, 2, (h, w))
    return np.clip(img, 0, 255).astype(np.uint8)


def load_default(assets_dir):
    """Load the standard Cameraman image from `assets_dir`.

    Returns (image, description). If the file is missing, a synthetic demo image is returned so
    the application still runs, and the description says so.
    """
    for name in DEFAULT_NAMES:
        path = os.path.join(assets_dir, name)
        if os.path.exists(path):
            return load_gray_from_path(path), f"Cameraman ({name})"
    return make_demo_image(), "Synthetic demo image (put cameraman.png in the assets folder)"
