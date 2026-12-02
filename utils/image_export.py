"""Export helpers: encoding results for download and saving to disk."""

from __future__ import annotations

import os
from typing import Union

import cv2
import numpy as np

SUPPORTED_EXPORT_FORMATS = {"PNG": ".png", "JPEG": ".jpg"}
MIME_TYPES = {"PNG": "image/png", "JPEG": "image/jpeg"}


def _as_uint8(image: np.ndarray) -> np.ndarray:
    if image is None:
        raise ValueError("No image to export.")
    if image.dtype == np.uint8:
        return image
    if np.issubdtype(image.dtype, np.floating) and image.max() <= 1.0:
        image = image * 255.0
    return np.clip(image, 0, 255).astype(np.uint8)


def encode_image(image: np.ndarray, fmt: str = "PNG", jpeg_quality: int = 95) -> bytes:
    """Encode an OpenCV (BGR or grayscale) image to PNG or JPEG bytes.

    The full resolution of the image is preserved (FR-13).
    """
    fmt = fmt.upper()
    if fmt == "JPG":
        fmt = "JPEG"
    if fmt not in SUPPORTED_EXPORT_FORMATS:
        raise ValueError(f"Unsupported export format '{fmt}'. Use PNG or JPEG.")
    image = _as_uint8(image)
    if fmt == "JPEG":
        params = [cv2.IMWRITE_JPEG_QUALITY, int(np.clip(jpeg_quality, 1, 100))]
    else:
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    ok, buffer = cv2.imencode(SUPPORTED_EXPORT_FORMATS[fmt], image, params)
    if not ok:
        raise RuntimeError(f"OpenCV failed to encode the image as {fmt}.")
    return buffer.tobytes()


def save_image(image: np.ndarray, path: Union[str, os.PathLike], jpeg_quality: int = 95) -> str:
    """Save an OpenCV image to ``path``; the format is inferred from the extension."""
    path = os.fspath(path)
    ext = os.path.splitext(path)[1].lower()
    fmt = "JPEG" if ext in (".jpg", ".jpeg") else "PNG"
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(encode_image(image, fmt, jpeg_quality))
    return path


def to_display_rgb(image: np.ndarray) -> np.ndarray:
    """Convert an OpenCV image (BGR / gray / mask) into RGB for Streamlit display."""
    image = _as_uint8(image)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def build_download_name(original_name: str, suffix: str = "restored", fmt: str = "PNG") -> str:
    """Build a sensible download filename, e.g. ``grandpa_restored.png``."""
    stem = os.path.splitext(os.path.basename(original_name or "photo"))[0] or "photo"
    ext = SUPPORTED_EXPORT_FORMATS.get(fmt.upper().replace("JPG", "JPEG"), ".png")
    return f"{stem}_{suffix}{ext}"
