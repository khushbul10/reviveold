"""Stage 2 - Image preprocessing and colour-space utilities.

Conventions used throughout ReviveOld
-------------------------------------
* OpenCV processing uses **BGR** for colour images, ``(H, W, 3) uint8``.
* Grayscale images are kept as 2-D ``(H, W) uint8`` arrays so that colour
  operations (white balance, LAB conversions) can be skipped for them.
* Functions never modify their input in place; they return new arrays.
"""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np


def is_color(image: np.ndarray) -> bool:
    """Return True for 3-channel colour images."""
    return image is not None and image.ndim == 3 and image.shape[2] >= 3


def ensure_uint8(image: np.ndarray) -> np.ndarray:
    """Convert an array of any numeric dtype to ``uint8`` in [0, 255]."""
    if image is None:
        raise ValueError("Image is None.")
    if image.dtype == np.uint8:
        return image
    if image.dtype == bool:
        return image.astype(np.uint8) * 255
    arr = image.astype(np.float64)
    if np.issubdtype(image.dtype, np.floating) and arr.size and arr.max() <= 1.0 and arr.min() >= 0.0:
        arr = arr * 255.0
    elif image.dtype == np.uint16:
        arr = arr / 257.0
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def validate_image(image: np.ndarray) -> np.ndarray:
    """Validate that ``image`` is a usable 2-D or 3-D image array.

    Returns the image as ``uint8``; raises ``ValueError`` otherwise.
    """
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("Expected a NumPy image array.")
    if image.ndim not in (2, 3):
        raise ValueError(f"Expected a 2-D or 3-D image, got shape {image.shape}.")
    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        raise ValueError(f"Unsupported number of channels: {image.shape[2]}.")
    if image.size == 0 or min(image.shape[:2]) < 1:
        raise ValueError("Image is empty.")
    return ensure_uint8(image)


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """Create a clean *working copy* of an input photograph.

    * converts to uint8,
    * squeezes single-channel 3-D arrays to 2-D,
    * drops / composites alpha channels onto white,
    * returns a C-contiguous **copy** so the original is never modified.
    """
    image = validate_image(image)
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]
    elif image.ndim == 3 and image.shape[2] == 4:
        bgr = image[:, :, :3].astype(np.float32)
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        image = (bgr * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return np.ascontiguousarray(image).copy()


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Return a single-channel luminance image (ITU-R BT.601 weights)."""
    image = validate_image(image)
    if image.ndim == 2:
        return image.copy()
    if image.shape[2] == 1:
        return image[:, :, 0].copy()
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def convert_to_bgr(image: np.ndarray) -> np.ndarray:
    """Return a 3-channel BGR version of ``image`` (gray is replicated)."""
    image = preprocess_image(image)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


def convert_to_lab(image: np.ndarray) -> np.ndarray:
    """Convert a BGR (or grayscale) image to 8-bit CIE L*a*b*.

    In OpenCV's 8-bit LAB: L in [0, 255] (scaled from 0..100),
    a and b are offset by 128 so neutral grey has a = b = 128.
    """
    return cv2.cvtColor(convert_to_bgr(image), cv2.COLOR_BGR2LAB)


def lab_to_bgr(lab: np.ndarray) -> np.ndarray:
    """Convert an 8-bit LAB image back to BGR."""
    return cv2.cvtColor(ensure_uint8(lab), cv2.COLOR_LAB2BGR)


def convert_to_hsv(image: np.ndarray) -> np.ndarray:
    """Convert a BGR (or grayscale) image to 8-bit HSV (H in [0, 179])."""
    return cv2.cvtColor(convert_to_bgr(image), cv2.COLOR_BGR2HSV)


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert BGR to RGB for display (grayscale is replicated to RGB)."""
    image = validate_image(image)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2RGB)


def rgb_to_bgr(image: np.ndarray) -> np.ndarray:
    """Convert RGB to BGR (grayscale images are returned unchanged)."""
    image = validate_image(image)
    if image.ndim == 2:
        return image.copy()
    return cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2BGR)


def normalize_image(image: np.ndarray, mode: str = "float") -> np.ndarray:
    """Normalise image intensities.

    Parameters
    ----------
    mode:
        ``"float"``  -> float32 in [0, 1] (I / 255),
        ``"minmax"`` -> uint8 stretched so min -> 0 and max -> 255
        (per image, using cv2.normalize with NORM_MINMAX).
    """
    image = validate_image(image)
    if mode == "float":
        return image.astype(np.float32) / 255.0
    if mode == "minmax":
        return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    raise ValueError(f"Unknown normalisation mode '{mode}'.")


def get_image_dimensions(image: np.ndarray) -> Dict[str, int]:
    """Return height, width and channel count of an image."""
    if image is None or not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
        raise ValueError("Expected a 2-D or 3-D image array.")
    h, w = image.shape[:2]
    channels = 1 if image.ndim == 2 else int(image.shape[2])
    return {"height": int(h), "width": int(w), "channels": channels}


def apply_on_luminance(image: np.ndarray, func) -> np.ndarray:
    """Apply ``func`` (uint8 -> uint8, single channel) to the luminance only.

    For colour images the L channel of LAB is processed and the chroma
    channels (a, b) are left untouched, which avoids hue shifts. For
    grayscale images ``func`` is applied directly.
    """
    image = preprocess_image(image)
    if image.ndim == 2:
        return ensure_uint8(func(image))
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    l_new = ensure_uint8(func(l_channel))
    return cv2.cvtColor(cv2.merge([l_new, a_channel, b_channel]), cv2.COLOR_LAB2BGR)


def resize_to_fit(image: np.ndarray, max_side: int) -> Tuple[np.ndarray, float]:
    """Downscale an image so its longest side is at most ``max_side``.

    Returns the resized image and the applied scale factor (<= 1).
    Used only for *display* (e.g. the mask-editing canvas), never for the
    final result, which always keeps the original resolution.
    """
    h, w = image.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale >= 1.0:
        return image.copy(), 1.0
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA), scale
