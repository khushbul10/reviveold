"""Stage 3 - Image degradation analysis.

Computes no-reference indicators of the photograph's condition and turns
them into *suggested* restoration settings. The suggestions are simple,
transparent rules (thresholds on classical statistics), not learned models.

Indicators
----------
* brightness       mean of L* (0-255 scale)
* contrast         standard deviation of L*, and 1st-99th percentile range
* noise sigma      Immerkaer's fast noise estimator
* impulse ratio    fraction of saturated (0/255) pixels that differ strongly
                   from their 3x3 median -> salt-and-pepper indicator
* sharpness        variance of the Laplacian
* colour cast      mean (a*, b*) offset from neutral
* saturation       mean HSV saturation (faded colours are desaturated)
* unevenness       std / mean of a heavily blurred L* (uneven exposure)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from .color_correction import estimate_color_cast
from .mask_processing import mask_coverage
from .noise_removal import estimate_noise_sigma
from .preprocessing import convert_to_grayscale, convert_to_hsv, convert_to_lab, is_color, preprocess_image


def _luminance(image: np.ndarray) -> np.ndarray:
    return convert_to_lab(image)[:, :, 0] if is_color(image) else convert_to_grayscale(image)


def impulse_noise_ratio(image: np.ndarray, delta: int = 60) -> float:
    """Fraction of pixels that are extreme (<=10 or >=245) *and* outliers."""
    gray = convert_to_grayscale(image)
    med = cv2.medianBlur(gray, 3)
    extreme = (gray <= 10) | (gray >= 245)
    outlier = cv2.absdiff(gray, med) > delta
    return float(np.count_nonzero(extreme & outlier)) / float(gray.size)


def sharpness_score(image: np.ndarray) -> float:
    """Variance of the Laplacian (higher = more fine detail / sharper)."""
    gray = convert_to_grayscale(image)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def colorfulness(image: np.ndarray) -> float:
    """Hasler & Suesstrunk (2003) colourfulness metric (0 for grayscale)."""
    if not is_color(image):
        return 0.0
    b, g, r = [c.astype(np.float64) for c in cv2.split(image)]
    rg = r - g
    yb = 0.5 * (r + g) - b
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def analyze_degradation(image: np.ndarray, damage_mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Return indicators, human-readable findings and suggested settings."""
    image = preprocess_image(image)
    lum = _luminance(image)
    p1, p99 = np.percentile(lum, [1, 99])
    h, w = lum.shape
    blur_k = max(3, (min(h, w) // 8) | 1)
    illum = cv2.GaussianBlur(lum.astype(np.float32), (blur_k, blur_k), 0)

    stats: Dict[str, float] = {
        "brightness": float(lum.mean()),
        "contrast_std": float(lum.std()),
        "dynamic_range": float(p99 - p1),
        "noise_sigma": estimate_noise_sigma(image),
        "impulse_ratio": impulse_noise_ratio(image),
        "sharpness": sharpness_score(image),
        "unevenness": float(illum.std() / max(illum.mean(), 1.0)),
        "colorfulness": colorfulness(image),
    }
    color = is_color(image)
    if color:
        cast = estimate_color_cast(image)
        stats.update(
            cast_a=cast["a"],
            cast_b=cast["b"],
            cast_magnitude=cast["magnitude"],
            saturation=float(convert_to_hsv(image)[:, :, 1].mean()),
        )
    if damage_mask is not None:
        stats["damage_coverage_percent"] = 100.0 * mask_coverage(damage_mask)

    findings: List[str] = []
    suggestions: Dict[str, Any] = {}

    # --- noise ---
    if stats["impulse_ratio"] > 0.002:
        findings.append("Impulse (salt-and-pepper) noise detected.")
        suggestions["noise"] = {"enabled": True, "method": "median", "params": {"ksize": 3}}
    elif stats["noise_sigma"] > 6.0:
        findings.append(f"Noticeable grain / Gaussian noise (sigma ≈ {stats['noise_sigma']:.1f}).")
        suggestions["noise"] = {
            "enabled": True,
            "method": "bilateral",
            "params": {"diameter": 7, "sigma_color": float(min(100, 6 * stats["noise_sigma"])), "sigma_space": 7.0},
        }
    else:
        findings.append("Noise level is low.")
        suggestions["noise"] = {"enabled": False}

    # --- contrast / brightness ---
    if stats["dynamic_range"] < 150 or stats["contrast_std"] < 40:
        findings.append(f"Low contrast / faded (range {stats['dynamic_range']:.0f}/255).")
        if stats["unevenness"] > 0.15:
            suggestions["contrast"] = {"enabled": True, "method": "clahe", "params": {"clip_limit": 2.0, "tile_grid_size": 8}}
        else:
            suggestions["contrast"] = {"enabled": True, "method": "contrast_stretching",
                                       "params": {"low_percentile": 0.5, "high_percentile": 99.5}}
    elif stats["brightness"] < 85:
        findings.append("Image is dark.")
        suggestions["contrast"] = {"enabled": True, "method": "gamma", "params": {"gamma": 0.75}}
    elif stats["brightness"] > 190:
        findings.append("Image is washed out / too bright.")
        suggestions["contrast"] = {"enabled": True, "method": "gamma", "params": {"gamma": 1.3}}
    else:
        findings.append("Contrast and brightness are acceptable.")
        suggestions["contrast"] = {"enabled": True, "method": "clahe", "params": {"clip_limit": 1.5, "tile_grid_size": 8}}
    if stats["unevenness"] > 0.25:
        findings.append("Uneven brightness across the photograph (CLAHE recommended).")

    # --- colour ---
    if color:
        if stats["cast_magnitude"] > 8.0:
            hue = "yellow" if stats["cast_b"] > abs(stats["cast_a"]) else ("red/magenta" if stats["cast_a"] > 0 else "green/blue")
            findings.append(f"Colour cast detected ({hue}, magnitude {stats['cast_magnitude']:.1f}).")
            suggestions["color"] = {"enabled": True, "method": "gray_world", "params": {"strength": 0.8}}
        else:
            suggestions["color"] = {"enabled": False}
        if stats["saturation"] < 50:
            findings.append("Colours are faded (low saturation).")
    else:
        findings.append("Grayscale photograph - colour correction not needed.")
        suggestions["color"] = {"enabled": False}

    # --- sharpness ---
    if stats["sharpness"] < 100:
        findings.append("Soft / blurred details.")
        suggestions["sharpening"] = {"enabled": True, "method": "unsharp_mask", "params": {"amount": 1.0, "sigma": 1.5}}
    else:
        suggestions["sharpening"] = {"enabled": True, "method": "unsharp_mask", "params": {"amount": 0.5, "sigma": 1.2}}

    if damage_mask is not None:
        cov = stats["damage_coverage_percent"]
        findings.append(f"Automatic detector marked {cov:.2f}% of pixels as damaged.")

    return {"stats": stats, "findings": findings, "suggestions": suggestions, "is_color": color}
