"""Global edge linking with the (standard) Hough transform for lines.

A line is described by  rho = x*cos(theta) + y*sin(theta)  (theta in [-90, 90) degrees).
Every edge pixel votes for all lines through it; peaks of the accumulator are the lines that
pass through many edge pixels. Each detected line is then cut into segments that follow the
edge pixels (minimum length and maximum gap).
"""

import numpy as np
import cv2


def hough_accumulator(binary, theta_step_deg=1.0):
    """Vote. Returns (accumulator[rho, theta], rho values, theta values in radians)."""
    if theta_step_deg <= 0:
        raise ValueError("The theta step must be > 0.")
    height, width = binary.shape
    diag = int(np.ceil(np.hypot(height, width)))
    thetas = np.deg2rad(np.arange(-90.0, 90.0, theta_step_deg))
    rhos = np.arange(-diag, diag + 1)

    ys, xs = np.nonzero(binary)
    acc = np.zeros((len(rhos), len(thetas)), dtype=np.int32)
    for t, theta in enumerate(thetas):  # one vote for every edge pixel, for each theta
        rho_idx = np.round(xs * np.cos(theta) + ys * np.sin(theta)).astype(np.int64) + diag
        acc[:, t] = np.bincount(rho_idx, minlength=len(rhos))
    return acc, rhos, thetas


def hough_peaks(acc, threshold, max_lines, nms_size=9):
    """Accumulator cells with >= `threshold` votes that are local maxima (non-maximum suppression),
    strongest first, at most `max_lines`. Returns (rho indices, theta indices)."""
    acc_f = acc.astype(np.float32)
    local_max = cv2.dilate(acc_f, np.ones((nms_size, nms_size), np.uint8))
    peaks = (acc_f == local_max) & (acc >= threshold)
    rho_idx, theta_idx = np.nonzero(peaks)
    order = np.argsort(acc[rho_idx, theta_idx])[::-1][:max_lines]
    return rho_idx[order], theta_idx[order]


def line_segments(edge_near, rho, theta, min_length, max_gap):
    """Segments of the line (rho, theta) that are supported by edge pixels.

    edge_near : boolean image, True on (or right next to) an edge pixel
    Walk along the line one pixel at a time; consecutive supported samples that are at most
    `max_gap` pixels apart belong to the same segment; segments shorter than `min_length` are dropped.
    Returns a list of (x1, y1, x2, y2).
    """
    height, width = edge_near.shape
    diag = int(np.ceil(np.hypot(height, width)))
    c, s = np.cos(theta), np.sin(theta)
    t = np.arange(-diag, diag + 1, dtype=np.float64)
    xs = np.round(rho * c - t * s).astype(np.int64)  # direction of the line is (-sin, cos)
    ys = np.round(rho * s + t * c).astype(np.int64)
    inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    xs, ys = xs[inside], ys[inside]
    if xs.size == 0:
        return []

    supported = np.nonzero(edge_near[ys, xs])[0]
    if supported.size == 0:
        return []
    breaks = np.nonzero(np.diff(supported) > max_gap + 1)[0]
    starts = np.concatenate(([supported[0]], supported[breaks + 1]))
    ends = np.concatenate((supported[breaks], [supported[-1]]))

    segments = []
    for a, b in zip(starts, ends):
        if b - a + 1 >= min_length:
            segments.append((int(xs[a]), int(ys[a]), int(xs[b]), int(ys[b])))
    return segments


def hough_lines(binary, threshold, min_length, max_gap, max_lines=30):
    """Detect lines in a binary edge image. Returns the list of segments (x1, y1, x2, y2)."""
    if threshold < 1 or min_length < 1 or max_gap < 0 or max_lines < 1:
        raise ValueError("Invalid Hough parameters.")
    binary = np.asarray(binary).astype(np.uint8)
    acc, rhos, thetas = hough_accumulator(binary)
    rho_idx, theta_idx = hough_peaks(acc, threshold, max_lines)
    edge_near = cv2.dilate(binary, np.ones((3, 3), np.uint8)).astype(bool)  # +-1 pixel tolerance

    segments = []
    for ri, ti in zip(rho_idx, theta_idx):
        segments += line_segments(edge_near, rhos[ri], thetas[ti], min_length, max_gap)
    return segments
