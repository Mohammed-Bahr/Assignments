"""
Digital Image Processing - Image Segmentation, Experiment 1
Edge detection (Sobel, Laplacian, LoG), segmentation (threshold / zero crossing),
local edge linking and (bonus) Hough-transform edge linking, all controlled from a Streamlit GUI.

Run:   streamlit run app.py
"""

import os
import random
import sys
from dataclasses import asdict, fields

import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)  # so "modules" can be imported wherever streamlit is started from

from modules.image_loader import load_default, load_gray_from_bytes
from modules.laplacian import LAPLACIAN_MASKS
from modules.noise import NOISE_TYPES
from modules.pipeline import Params, run_pipeline
from modules.results_io import images_to_zip_bytes, save_images
from modules.visualization import (
    BONUS,
    METHODS,
    REQUIRED,
    TITLES,
    build_output_images,
    comparison_figure,
    figure_to_png_bytes,
    overlay_added_pixels,
)

ASSETS_DIR = os.path.join(BASE_DIR, "assets")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

st.set_page_config(page_title="Edge Detection & Segmentation", layout="wide")

# --------------------------------------------------------------------------
# Parameters live in st.session_state (one key per widget); these are the starting values.
# --------------------------------------------------------------------------
DEFAULTS = asdict(Params())
DEFAULTS["auto_run"] = True
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def reset_parameters():
    """Button callback: put every control back to its default value."""
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


def regenerate_noise():
    """Button callback: a new seed -> a new noise realization (same type and amount)."""
    st.session_state["noise_seed"] = random.randint(1, 10**6)


@st.cache_data
def default_image():
    return load_default(ASSETS_DIR)


# --------------------------------------------------------------------------
# Sidebar: all controls
# --------------------------------------------------------------------------
with st.sidebar:
    st.title("Controls")

    st.header("1. Input image")
    uploaded = st.file_uploader("Upload a grayscale image (optional)", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"])

    st.header("2. Noise")
    st.selectbox("Noise type", NOISE_TYPES, key="noise_type")
    st.slider("Noise amount", 0.0, 0.5, step=0.01, format="%.2f", key="noise_amount",
              help="Gaussian: sigma = amount x 255.  Salt & pepper: fraction of corrupted pixels.")
    st.button("Regenerate Noise", on_click=regenerate_noise)
    st.caption(f"Noise seed: {st.session_state['noise_seed']}")

    st.header("3. Edge detection")
    st.subheader("Sobel")
    st.slider("Gradient magnitude threshold", 0.0, 1500.0, step=5.0, key="sobel_threshold",
              help="Raw Sobel scale: a 255-level step edge gives about 1020.")
    st.subheader("Laplacian")
    st.selectbox("Laplacian mask", list(LAPLACIAN_MASKS), key="laplacian_mask",
                 help="The LoG uses the same mask.")
    st.slider("Zero-crossing contrast threshold (Laplacian)", 0.0, 500.0, step=5.0, key="lap_zc_threshold",
              help="0 = keep every sign change. Try about 100-150 to suppress the noise.")
    st.subheader("Laplacian of Gaussian (LoG)")
    st.slider("Gaussian sigma", 0.5, 5.0, step=0.1, key="log_sigma")
    st.select_slider("Gaussian kernel size", options=[3, 5, 7, 9, 11, 13, 15], key="log_kernel_size")
    st.slider("Zero-crossing contrast threshold (LoG)", 0.0, 500.0, step=5.0, key="log_zc_threshold",
              help="0 = keep every sign change. Try about 20-30 to suppress the noise.")

    st.header("4. Local edge linking")
    st.slider("Magnitude threshold E", 0.0, 50.0, step=0.5, key="link_E",
              help="|M(p) - M(q)| <= E, in raw Sobel magnitude units.")
    st.slider("Direction threshold A (degrees)", 0.5, 90.0, step=0.5, key="link_A",
              help="|angle(p) - angle(q)| < A, with wraparound.")
    st.select_slider("Neighbourhood size", options=[3, 5], key="link_window")

    st.header("5. Hough transform (bonus)")
    st.checkbox("Enable the Hough bonus", key="use_hough")
    hough_off = not st.session_state["use_hough"]
    st.slider("Accumulator threshold (votes)", 10, 300, step=5, key="hough_threshold", disabled=hough_off)
    st.slider("Minimum line length (pixels)", 5, 200, step=5, key="hough_min_length", disabled=hough_off)
    st.slider("Maximum line gap (pixels)", 0, 30, step=1, key="hough_max_gap", disabled=hough_off)
    st.slider("Maximum number of lines", 1, 100, step=1, key="hough_max_lines", disabled=hough_off)

    st.header("6. Processing")
    st.checkbox("Auto-run when a parameter changes", key="auto_run")
    run_clicked = st.button("Run All Filters", type="primary")
    st.button("Reset Parameters", on_click=reset_parameters)

# --------------------------------------------------------------------------
# Input image (the original is never modified)
# --------------------------------------------------------------------------
image, source = None, None
if uploaded is not None:
    try:
        image, source = load_gray_from_bytes(uploaded.getvalue()), f"Uploaded: {uploaded.name}"
    except ValueError as err:
        st.sidebar.error(f"{err} Using the default image instead.")
if image is None:
    image, source = default_image()

# --------------------------------------------------------------------------
# Run the pipeline (always on the first load, then on "Run All Filters" or automatically)
# --------------------------------------------------------------------------
params = Params(**{f.name: st.session_state[f.name] for f in fields(Params)})
signature = (tuple(asdict(params).values()), source, image.shape)

if run_clicked or st.session_state["auto_run"] or "results" not in st.session_state:
    try:
        st.session_state["results"] = run_pipeline(image, params)
        st.session_state["last_signature"] = signature
        st.session_state["last_params"] = params
    except (ValueError, OSError) as err:
        st.error(f"Could not run the experiment: {err}")
        st.stop()

results = st.session_state["results"]
used = st.session_state["last_params"]
images = build_output_images(results)

st.title("Image Segmentation - Experiment 1")
st.caption(f"Input: {source}  |  size {image.shape[1]}x{image.shape[0]}")
if st.session_state["last_signature"] != signature:
    st.info("The parameters changed. Press **Run All Filters** to update the results below.")

# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------
c1, c2, _ = st.columns(3)
c1.image(images["01_original"], caption=TITLES["01_original"])
c2.image(images["02_noisy"], caption=f"{TITLES['02_noisy']} ({used.noise_type}, amount {used.noise_amount:g})")
st.caption("All three filters process this same noisy image.")


def method_tab(name):
    """Filter output, binary image and linked image of one method (+ extras)."""
    i = METHODS.index(name)
    out_key, bin_key, link_key = REQUIRED[2 + i][0], REQUIRED[5 + i][0], REQUIRED[8 + i][0]
    hough_key = BONUS[i][0]
    m = results["methods"][name]

    if name == "Sobel":
        st.caption(f"Gradient magnitude sqrt(Gx^2 + Gy^2); binary: magnitude >= {used.sobel_threshold:g}.")
    elif name == "Laplacian":
        st.caption(f"{used.laplacian_mask}; binary: zero crossing (contrast threshold {used.lap_zc_threshold:g}). "
                   "The output is shown with 0 = mid gray.")
    else:
        st.caption(f"Gaussian (sigma {used.log_sigma:g}, size {used.log_kernel_size}) then {used.laplacian_mask}; "
                   f"binary: zero crossing (contrast threshold {used.log_zc_threshold:g}). The output is shown with 0 = mid gray.")

    a, b, c = st.columns(3)
    a.image(images[out_key], caption=TITLES[out_key])
    b.image(images[bin_key], caption=TITLES[bin_key])
    c.image(images[link_key], caption=TITLES[link_key])

    d, e, _ = st.columns(3)
    d.image(overlay_added_pixels(m["binary"], m["linked"]), caption="Pixels added by the linking (red)")
    if hough_key in images:
        e.image(images[hough_key], caption=f"{TITLES[hough_key]} (red = detected lines, gray = edge pixels)")

    before, after = int(m["binary"].sum()), int(m["linked"].sum())
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Edge pixels (binary)", before)
    k2.metric("Edge pixels (after linking)", after, delta=after - before)
    k3.metric("Edge groups before -> after", f"{m['components_binary']} -> {m['components_linked']}")
    k4.metric("Hough segments", "-" if m["hough_segments"] is None else len(m["hough_segments"]))


tab_s, tab_l, tab_g, tab_c = st.tabs(["Sobel Results", "Laplacian Results", "LoG Results", "Comparison"])
with tab_s:
    method_tab("Sobel")
with tab_l:
    method_tab("Laplacian")
with tab_g:
    method_tab("LoG")
with tab_c:
    fig = comparison_figure(images)
    st.pyplot(fig)
    st.download_button("Download the comparison figure (PNG)", figure_to_png_bytes(fig),
                       file_name="comparison.png", mime="image/png")
    st.subheader("Local linking vs. Hough transform")
    rows = []
    for name in METHODS:
        m = results["methods"][name]
        before, after = int(m["binary"].sum()), int(m["linked"].sum())
        rows.append({
            "Method": name,
            "Edge pixels (binary)": before,
            "Edge pixels (local linking)": after,
            "Added by local linking": after - before,
            "Edge groups before": m["components_binary"],
            "Edge groups after": m["components_linked"],
            "Hough segments": "-" if m["hough_segments"] is None else len(m["hough_segments"]),
        })
    st.dataframe(rows, hide_index=True)

# --------------------------------------------------------------------------
# Save / download
# --------------------------------------------------------------------------
st.divider()
st.subheader("Save / download the results")
s1, s2 = st.columns(2)
if s1.button(f"Save all {len(images)} images to the results folder"):
    try:
        paths = save_images(images, RESULTS_DIR)
        s1.success(f"Saved {len(paths)} images in {RESULTS_DIR}")
    except OSError as err:
        s1.error(f"Could not save the images: {err}")
s2.download_button(f"Download all {len(images)} images (ZIP)", images_to_zip_bytes(images),
                   file_name="edge_segmentation_results.zip", mime="application/zip")
