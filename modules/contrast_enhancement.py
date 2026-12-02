"""Stage 10 - Contrast enhancement (FR-08).

For colour photographs every operation is applied to the **L channel of
CIE L*a*b*** only (see ``apply_on_luminance``): changing R, G, B
independently would alter hue and saturation, while L carries lightness
and a*, b* carry chroma.

* **Histogram equalisation** - maps intensities through the cumulative
  distribution: s_k = (L − 1) · Σ_{j≤k} p(r_j). Produces an approximately
  uniform histogram (strong, global, may over-enhance).
* **CLAHE** - equalisation computed per tile (grid g×g) with the histogram
  clipped at ``clip_limit`` × average bin height before computing the CDF;
  clipped counts are redistributed. Tiles are blended bilinearly. Limits
  noise amplification and adapts to uneven illumination.
* **Gamma correction** - s = 255 · (r / 255)^γ ; γ < 1 brightens shadows,
  γ > 1 darkens. Implemented with a 256-entry lookup table.
* **Contrast stretching** - linear map of the [p_low, p_high] percentile
  range to [0, 255]: s = (r − a) · 255 / (b − a), clipped. Percentiles make
  it robust to a few outlier pixels (dust).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import cv2
import numpy as np

from .preprocessing import apply_on_luminance, preprocess_image

CONTRAST_METHODS = ("none", "histogram_equalization", "clahe", "gamma", "contrast_stretching")
METHOD_LABELS = {
    "none": "None",
    "histogram_equalization": "Global Histogram Equalization",
    "clahe": "CLAHE",
    "gamma": "Gamma Correction",
    "contrast_stretching": "Contrast Stretching",
}


def histogram_equalization(image: np.ndarray) -> np.ndarray:
    """Global histogram equalisation (luminance only for colour images)."""
    return apply_on_luminance(image, cv2.equalizeHist)


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalisation on luminance.

    Parameters
    ----------
    clip_limit: histogram clip factor (1 = almost no change, 2-4 typical).
    tile_grid_size: number of tiles per side (g -> g x g grid).
    """
    clip_limit = float(clip_limit)
    tile_grid_size = int(tile_grid_size)
    if clip_limit <= 0:
        raise ValueError(f"CLAHE clip limit must be > 0, got {clip_limit}.")
    if not 1 <= tile_grid_size <= 64:
        raise ValueError(f"CLAHE tile grid size must be in [1, 64], got {tile_grid_size}.")
    image = preprocess_image(image)
    # Tiles must not be smaller than ~2 pixels.
    tile_grid_size = max(1, min(tile_grid_size, min(image.shape[:2]) // 2))
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid_size, tile_grid_size))
    return apply_on_luminance(image, clahe.apply)


def gamma_lut(gamma: float) -> np.ndarray:
    """256-entry lookup table for s = 255 (r/255)^gamma."""
    gamma = float(gamma)
    if gamma <= 0:
        raise ValueError(f"Gamma must be > 0, got {gamma}.")
    r = np.arange(256, dtype=np.float64) / 255.0
    return np.clip(np.rint(255.0 * np.power(r, gamma)), 0, 255).astype(np.uint8)


def gamma_correction(image: np.ndarray, gamma: float = 0.8) -> np.ndarray:
    """Power-law (gamma) correction on luminance (gamma < 1 brightens)."""
    lut = gamma_lut(gamma)
    return apply_on_luminance(image, lambda ch: cv2.LUT(ch, lut))


def auto_gamma(image: np.ndarray, target_mean: float = 0.5) -> float:
    """Gamma that maps the current mean luminance to ``target_mean``.

    From  target = mean^γ  =>  γ = log(target) / log(mean).
    """
    from .preprocessing import convert_to_grayscale

    mean = float(convert_to_grayscale(image).mean()) / 255.0
    mean = min(max(mean, 1e-3), 0.999)
    return float(np.clip(np.log(target_mean) / np.log(mean), 0.3, 3.0))


def contrast_stretching(image: np.ndarray, low_percentile: float = 1.0, high_percentile: float = 99.0) -> np.ndarray:
    """Percentile-based linear contrast stretching on luminance."""
    low_percentile, high_percentile = float(low_percentile), float(high_percentile)
    if not 0.0 <= low_percentile < high_percentile <= 100.0:
        raise ValueError("Percentiles must satisfy 0 <= low < high <= 100.")

    def _stretch(channel: np.ndarray) -> np.ndarray:
        a, b = np.percentile(channel, [low_percentile, high_percentile])
        if b - a < 1.0:  # flat image: nothing to stretch
            return channel
        lut = np.clip((np.arange(256, dtype=np.float64) - a) * 255.0 / (b - a), 0, 255)
        return cv2.LUT(channel, np.rint(lut).astype(np.uint8))

    return apply_on_luminance(image, _stretch)


def enhance_contrast(image: np.ndarray, method: str = "clahe", params: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Dispatch to a contrast-enhancement method (see ``CONTRAST_METHODS``)."""
    params = dict(params or {})
    method = (method or "none").lower()
    if method == "none":
        return preprocess_image(image)
    if method == "histogram_equalization":
        return histogram_equalization(image)
    if method == "clahe":
        return apply_clahe(image, params.get("clip_limit", 2.0), params.get("tile_grid_size", 8))
    if method == "gamma":
        gamma = params.get("gamma", 0.8)
        if params.get("auto_gamma"):
            gamma = auto_gamma(image)
        return gamma_correction(image, gamma)
    if method == "contrast_stretching":
        return contrast_stretching(image, params.get("low_percentile", 1.0), params.get("high_percentile", 99.0))
    raise ValueError(f"Unknown contrast method '{method}'. Choose from {CONTRAST_METHODS}.")
