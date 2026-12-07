"""Quick self-checks of the numerical modules. Run:  python tests/test_modules.py"""

import os
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.convolution import correlate2d
from modules.edge_linking import angular_difference, local_edge_linking
from modules.hough_transform import hough_lines
from modules.image_loader import make_demo_image
from modules.laplacian import LAPLACIAN_MASKS, laplacian_response
from modules.log_filter import gaussian_kernel, log_response
from modules.noise import add_gaussian_noise, add_salt_pepper
from modules.pipeline import Params, run_pipeline
from modules.sobel import SOBEL_X, SOBEL_Y, sobel_gradients
from modules.visualization import build_output_images
from modules.zero_crossing import zero_crossing

rng = np.random.default_rng(1)
img = (rng.random((40, 50)) * 255).astype(np.uint8)


def test_correlation_matches_opencv():
    for kernel in (SOBEL_X, SOBEL_Y, *LAPLACIAN_MASKS.values(), gaussian_kernel(5, 1.2)):
        mine = correlate2d(img, kernel)
        ref = cv2.filter2D(img.astype(np.float64), cv2.CV_64F, kernel)  # same reflect-101 border
        assert np.allclose(mine, ref), "correlate2d differs from cv2.filter2D"


def test_sobel_and_signed_laplacian():
    gx, gy, mag, direction = sobel_gradients(img)
    assert np.allclose(mag, np.hypot(gx, gy)) and np.allclose(direction, np.arctan2(gy, gx))
    lap = laplacian_response(img, LAPLACIAN_MASKS["Mask 1 (4-neighbour)"])
    assert lap.min() < 0 < lap.max(), "the Laplacian must keep its negative values"


def test_log_is_laplacian_of_gaussian():
    smoothed, log = log_response(img, 5, 1.0, LAPLACIAN_MASKS["Mask 2 (8-neighbour)"])
    assert np.allclose(log, laplacian_response(smoothed, LAPLACIAN_MASKS["Mask 2 (8-neighbour)"]))
    assert abs(gaussian_kernel(5, 1.0).sum() - 1) < 1e-12


def test_zero_crossing_rules():
    r = np.array([[-1.0, -1, 1, 1]] * 4)  # sign change between columns 1 and 2
    zc = zero_crossing(r)
    assert zc[:, 1].all() and zc[:, 2].all() and not zc[:, 0].any() and not zc[:, 3].any()
    # a single differing pair is enough (only the diagonal pair differs here)
    r = np.ones((3, 3)); r[0, 0] = -1
    assert zero_crossing(r)[1, 1] == 1
    # zero counts as non-negative
    assert zero_crossing(np.zeros((3, 3)))[1, 1] == 0
    # contrast threshold suppresses weak sign changes
    weak = np.array([[-1.0, -1, 1, 1]] * 4)
    assert zero_crossing(weak, contrast_threshold=5).sum() == 0


def test_angle_wraparound():
    d = np.rad2deg(angular_difference(np.deg2rad(179.0), np.deg2rad(-179.0)))
    assert abs(d - 2.0) < 1e-9


def test_local_linking_closes_a_gap_only_when_similar():
    binary = np.zeros((7, 7), np.uint8); binary[3, 0:3] = 1; binary[3, 4:7] = 1  # gap at (3, 3)
    mag = np.full((7, 7), 100.0); direction = np.zeros((7, 7))
    assert local_edge_linking(binary, mag, direction, E=4, A_deg=2)[3, 3] == 1
    mag2 = mag.copy(); mag2[3, 3] = 300.0  # very different magnitude -> not linked
    assert local_edge_linking(binary, mag2, direction, E=4, A_deg=2)[3, 3] == 0
    dir2 = direction.copy(); dir2[3, 3] = np.deg2rad(40)  # very different direction -> not linked
    assert local_edge_linking(binary, mag, dir2, E=4, A_deg=2)[3, 3] == 0
    assert binary.sum() == 6, "the input binary image must not be modified"


def test_hough_finds_a_line():
    binary = np.zeros((100, 100), np.uint8)
    cv2.line(binary, (10, 20), (90, 70), 1, 1)
    segs = hough_lines(binary, threshold=40, min_length=30, max_gap=3)
    assert segs, "no line detected"
    x1, y1, x2, y2 = max(segs, key=lambda s: abs(s[2] - s[0]) + abs(s[3] - s[1]))
    assert np.hypot(x2 - x1, y2 - y1) > 70


def test_noise_is_reproducible():
    a = add_gaussian_noise(img, 0.05, seed=3); b = add_gaussian_noise(img, 0.05, seed=3)
    assert np.array_equal(a, b) and not np.array_equal(a, img)
    sp = add_salt_pepper(img, 0.1, seed=3)
    assert 0.08 < (sp != img).mean() < 0.12, "about 10% of the pixels should change"
    assert set(np.unique(sp[sp != img])) <= {0, 255}


def test_pipeline_makes_all_images():
    demo = make_demo_image()
    before = demo.copy()
    r = run_pipeline(demo, Params())
    imgs = build_output_images(r)
    assert len(imgs) == 14 and np.array_equal(demo, before), "14 images expected; original must be unchanged"
    r2 = run_pipeline(demo, Params(use_hough=False))
    assert len(build_output_images(r2)) == 11
    assert np.array_equal(run_pipeline(demo, Params())["noisy"], r["noisy"]), "same settings -> same noisy image"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"\nAll {len(tests)} checks passed.")
