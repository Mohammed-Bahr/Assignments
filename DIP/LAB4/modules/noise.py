"""Noise generation. A seed makes the noise reproducible, so the same noisy image can be reused."""

import numpy as np

NOISE_TYPES = ["Gaussian", "Salt and Pepper"]


def _check_amount(amount):
    if not 0.0 <= amount <= 1.0:
        raise ValueError("The noise amount must be between 0 and 1.")


def add_gaussian_noise(img, amount, seed=None):
    """Zero-mean Gaussian noise with standard deviation  sigma = amount * 255.

    (amount = 0.05 -> sigma = 12.75 gray levels.) The result is clipped to [0, 255].
    """
    _check_amount(amount)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, amount * 255.0, img.shape)
    return np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)


def add_salt_pepper(img, amount, seed=None):
    """Salt & pepper noise: a fraction `amount` of the pixels is corrupted, half black, half white."""
    _check_amount(amount)
    rng = np.random.default_rng(seed)
    r = rng.random(img.shape)
    noisy = img.copy()
    noisy[r < amount / 2] = 0  # pepper
    noisy[(r >= amount / 2) & (r < amount)] = 255  # salt
    return noisy


def add_noise(img, kind, amount, seed=None):
    if kind == "Gaussian":
        return add_gaussian_noise(img, amount, seed)
    if kind == "Salt and Pepper":
        return add_salt_pepper(img, amount, seed)
    raise ValueError(f"Unknown noise type '{kind}'.")
