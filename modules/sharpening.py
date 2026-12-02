"""Stage 12 - Image sharpening (FR-10).

Both methods add back high-frequency detail. They operate on luminance
only for colour images (prevents colour fringing).

* **Unsharp masking** - detail = I − G_σ * I ;  I' = I + a · detail.
  A ``threshold`` ignores |detail| below a few grey levels so flat areas
  (and grain) are not amplified. Halo control: the result is clamped to
  the local [min, max] of a 3×3 neighbourhood widened by ``halo_margin``.
* **Laplacian sharpening** - I' = I − a · ∇²(G * I), where
  ∇² = ∂²/∂x² + ∂²/∂y² (OpenCV Laplacian, 3×3 aperture). A light Gaussian
  pre-blur keeps the second derivative from exploding on noise.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import cv2
import numpy as np

from .preprocessing import apply_on_luminance, preprocess_image

SHARPEN_METHODS = ("none", "unsharp_mask", "laplacian")
METHOD_LABELS = {"none": "None", "unsharp_mask": "Unsharp Masking", "laplacian": "Laplacian Sharpening"}


def _limit_halos(original: np.ndarray, sharpened: np.ndarray, margin: float) -> np.ndarray:
    """Clamp each pixel to its 3x3 neighbourhood range +/- margin (overshoot control)."""
    if margin < 0:
        return sharpened
    kernel = np.ones((3, 3), np.uint8)
    local_max = cv2.dilate(original, kernel).astype(np.float32) + margin
    local_min = cv2.erode(original, kernel).astype(np.float32) - margin
    return np.clip(sharpened, local_min, local_max)


def unsharp_mask(
    image: np.ndarray,
    sigma: float = 1.5,
    amount: float = 0.8,
    threshold: float = 3.0,
    halo_margin: float = 12.0,
) -> np.ndarray:
    """Unsharp masking on luminance.

    Parameters
    ----------
    sigma: blur radius of the Gaussian used to extract detail.
    amount: sharpening strength (0 = none, ~0.5-1.5 typical).
    threshold: minimum |detail| (grey levels) to sharpen - protects grain.
    halo_margin: allowed overshoot beyond local min/max; negative disables.
    """
    sigma, amount, threshold = float(sigma), float(amount), float(threshold)
    if sigma <= 0:
        raise ValueError(f"Unsharp sigma must be > 0, got {sigma}.")
    if not 0.0 <= amount <= 5.0:
        raise ValueError(f"Unsharp amount must be in [0, 5], got {amount}.")
    if amount == 0:
        return preprocess_image(image)

    def _sharpen(channel: np.ndarray) -> np.ndarray:
        f = channel.astype(np.float32)
        blurred = cv2.GaussianBlur(f, (0, 0), sigma)
        detail = f - blurred
        if threshold > 0:
            # Soft threshold: fade in between threshold and 2*threshold.
            weight = np.clip((np.abs(detail) - threshold) / threshold, 0.0, 1.0)
            detail = detail * weight
        out = f + amount * detail
        out = _limit_halos(channel, out, halo_margin)
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)

    return apply_on_luminance(image, _sharpen)


def laplacian_sharpening(
    image: np.ndarray,
    strength: float = 0.5,
    pre_blur_sigma: float = 0.8,
    halo_margin: float = 12.0,
) -> np.ndarray:
    """Laplacian sharpening on luminance: I' = I − strength · ∇²(G * I)."""
    strength = float(strength)
    if not 0.0 <= strength <= 3.0:
        raise ValueError(f"Laplacian strength must be in [0, 3], got {strength}.")
    if strength == 0:
        return preprocess_image(image)

    def _sharpen(channel: np.ndarray) -> np.ndarray:
        f = channel.astype(np.float32)
        smooth = cv2.GaussianBlur(f, (0, 0), pre_blur_sigma) if pre_blur_sigma > 0 else f
        lap = cv2.Laplacian(smooth, cv2.CV_32F, ksize=3)
        out = f - strength * lap
        out = _limit_halos(channel, out, halo_margin)
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)

    return apply_on_luminance(image, _sharpen)


def sharpen_image(image: np.ndarray, method: str = "unsharp_mask", params: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Dispatch to a sharpening method (see ``SHARPEN_METHODS``)."""
    params = dict(params or {})
    method = (method or "none").lower()
    if method == "none":
        return preprocess_image(image)
    if method == "unsharp_mask":
        return unsharp_mask(
            image,
            sigma=params.get("sigma", 1.5),
            amount=params.get("amount", 0.8),
            threshold=params.get("threshold", 3.0),
            halo_margin=params.get("halo_margin", 12.0),
        )
    if method == "laplacian":
        return laplacian_sharpening(
            image,
            strength=params.get("strength", 0.5),
            pre_blur_sigma=params.get("pre_blur_sigma", 0.8),
            halo_margin=params.get("halo_margin", 12.0),
        )
    raise ValueError(f"Unknown sharpening method '{method}'. Choose from {SHARPEN_METHODS}.")
