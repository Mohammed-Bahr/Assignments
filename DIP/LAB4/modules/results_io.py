"""Saving the result images to disk or into a ZIP file."""

import io
import os
import zipfile

import cv2


def _to_bgr(img):
    """RGB overlays -> BGR for OpenCV; gray images are unchanged."""
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img


def save_images(images, folder):
    """Write every image as a lossless PNG in `folder` (created if needed). Returns the file paths."""
    os.makedirs(folder, exist_ok=True)
    paths = []
    for name, img in images.items():
        path = os.path.join(folder, name + ".png")
        if not cv2.imwrite(path, _to_bgr(img)):
            raise OSError(f"Could not write '{path}'.")
        paths.append(path)
    return paths


def images_to_zip_bytes(images):
    """All images as PNG files inside one in-memory ZIP archive (for a download button)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, img in images.items():
            ok, png = cv2.imencode(".png", _to_bgr(img))
            if ok:
                zf.writestr(name + ".png", png.tobytes())
    return buf.getvalue()
