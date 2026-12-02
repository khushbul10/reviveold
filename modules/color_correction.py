"""Stage 11 - Colour correction / white balance (FR-09).

Old prints develop yellow, red or magenta casts as dyes fade unevenly.
Both methods estimate the illuminant colour and apply a von Kries
(diagonal) correction, i.e. one gain per channel: c' = g_c · c.

* **Gray World** - assumes the average scene colour is neutral grey, so
  g_c = mean(all channels) / mean(channel c).
* **White Patch (max-RGB / Retinex)** - assumes the brightest surface is
  white, so g_c = 255 / P_c where P_c is a high percentile (default 99)
  of channel c. Using a percentile instead of the maximum ignores specks.

``strength`` blends gains with identity (g = 1 + s·(g − 1)) so the
correction can be applied partially; gains are clamped to avoid blowing
out a channel. Grayscale photographs are returned unchanged.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .preprocessing import is_color, preprocess_image

COLOR_METHODS = ("none", "gray_world", "white_patch")
METHOD_LABELS = {"none": "None", "gray_world": "Gray World", "white_patch": "White Patch"}

MAX_GAIN = 3.0
MIN_GAIN = 1.0 / 3.0


def _apply_gains(image: np.ndarray, gains: np.ndarray, strength: float) -> np.ndarray:
    strength = float(np.clip(strength, 0.0, 1.0))
    gains = 1.0 + strength * (np.clip(gains, MIN_GAIN, MAX_GAIN) - 1.0)
    out = image.astype(np.float32) * gains.reshape(1, 1, 3).astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def gray_world_white_balance(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Gray World white balance; grayscale input is returned unchanged."""
    image = preprocess_image(image)
    if not is_color(image):
        return image
    means = image.reshape(-1, 3).astype(np.float64).mean(axis=0)
    means = np.maximum(means, 1.0)
    gains = means.mean() / means
    return _apply_gains(image, gains, strength)


def white_patch_balance(image: np.ndarray, percentile: float = 99.0, strength: float = 1.0) -> np.ndarray:
    """White Patch (max-RGB) balance using a robust per-channel percentile."""
    image = preprocess_image(image)
    if not is_color(image):
        return image
    percentile = float(percentile)
    if not 50.0 <= percentile <= 100.0:
        raise ValueError(f"White patch percentile must be in [50, 100], got {percentile}.")
    peaks = np.percentile(image.reshape(-1, 3), percentile, axis=0).astype(np.float64)
    peaks = np.maximum(peaks, 1.0)
    gains = 255.0 / peaks
    return _apply_gains(image, gains, strength)


def estimate_color_cast(image: np.ndarray) -> Dict[str, float]:
    """Mean chroma offset in LAB: (a*, b*) relative to neutral and magnitude.

    Positive a* = red/magenta cast, positive b* = yellow cast.
    """
    image = preprocess_image(image)
    if not is_color(image):
        return {"a": 0.0, "b": 0.0, "magnitude": 0.0}
    import cv2

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float64)
    a = float(lab[:, :, 1].mean() - 128.0)
    b = float(lab[:, :, 2].mean() - 128.0)
    return {"a": a, "b": b, "magnitude": float(np.hypot(a, b))}


def correct_color(image: np.ndarray, method: str = "gray_world", params: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Dispatch to a colour-correction method (see ``COLOR_METHODS``)."""
    params = dict(params or {})
    method = (method or "none").lower()
    if method == "none":
        return preprocess_image(image)
    if method == "gray_world":
        return gray_world_white_balance(image, params.get("strength", 1.0))
    if method == "white_patch":
        return white_patch_balance(image, params.get("percentile", 99.0), params.get("strength", 1.0))
    raise ValueError(f"Unknown colour method '{method}'. Choose from {COLOR_METHODS}.")
