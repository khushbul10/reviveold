"""Stage 4 - Noise removal with classical spatial filters (FR-03).

* **Median filter** - non-linear order-statistic filter. Each pixel is
  replaced by the median of its k x k neighbourhood. Excellent for impulse
  (salt-and-pepper) noise and dust because outliers never reach the median.
* **Gaussian filter** - linear low-pass convolution with
  G(x, y) = 1/(2 pi s^2) exp(-(x^2 + y^2) / (2 s^2)). Suppresses Gaussian
  grain but also blurs edges.
* **Bilateral filter** - edge-preserving: weights combine spatial distance
  *and* intensity difference,
  w = exp(-|p-q|^2 / 2 s_s^2) * exp(-|I_p - I_q|^2 / 2 s_r^2),
  so pixels across an edge (large intensity difference) barely contribute.
"""

from __future__ import annotations

from typing import Any, Dict

import cv2
import numpy as np

from .preprocessing import preprocess_image

NOISE_METHODS = ("none", "median", "gaussian", "bilateral")


def _validate_odd_kernel(ksize: int, name: str = "kernel size", minimum: int = 1, maximum: int = 99) -> int:
    """Validate a kernel size: integer, odd, within [minimum, maximum]."""
    try:
        ksize = int(ksize)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {ksize!r}.") from exc
    if ksize < minimum or ksize > maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}], got {ksize}.")
    if ksize % 2 == 0:
        raise ValueError(f"{name} must be odd, got {ksize}.")
    return ksize


def _clamp_kernel_to_image(ksize: int, image: np.ndarray) -> int:
    """Shrink a kernel so it never exceeds the image size (tiny images)."""
    limit = min(image.shape[:2])
    if ksize > limit:
        ksize = limit if limit % 2 == 1 else limit - 1
    return max(1, ksize)


def median_filter(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Apply a k x k median filter.

    Parameters
    ----------
    ksize: odd integer >= 1 (1 means no filtering).
    """
    image = preprocess_image(image)
    ksize = _validate_odd_kernel(ksize, "Median kernel size")
    ksize = _clamp_kernel_to_image(ksize, image)
    if ksize == 1:
        return image
    return cv2.medianBlur(image, ksize)


def gaussian_filter(image: np.ndarray, ksize: int = 5, sigma: float = 0.0) -> np.ndarray:
    """Apply a Gaussian low-pass filter.

    Parameters
    ----------
    ksize: odd integer kernel size.
    sigma: standard deviation in pixels; 0 lets OpenCV derive it from ksize
        (sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8).
    """
    image = preprocess_image(image)
    ksize = _validate_odd_kernel(ksize, "Gaussian kernel size")
    ksize = _clamp_kernel_to_image(ksize, image)
    sigma = float(sigma)
    if sigma < 0:
        raise ValueError(f"Gaussian sigma must be >= 0, got {sigma}.")
    if ksize == 1 and sigma == 0:
        return image
    return cv2.GaussianBlur(image, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)


def bilateral_filter(
    image: np.ndarray,
    diameter: int = 9,
    sigma_color: float = 50.0,
    sigma_space: float = 50.0,
) -> np.ndarray:
    """Apply an edge-preserving bilateral filter.

    Parameters
    ----------
    diameter: neighbourhood diameter in pixels (1..25 recommended).
    sigma_color: range sigma - how different intensities may be and still mix.
    sigma_space: spatial sigma - how far pixels influence each other.
    """
    image = preprocess_image(image)
    try:
        diameter = int(diameter)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Bilateral diameter must be an integer, got {diameter!r}.") from exc
    if not 1 <= diameter <= 50:
        raise ValueError(f"Bilateral diameter must be in [1, 50], got {diameter}.")
    if sigma_color <= 0 or sigma_space <= 0:
        raise ValueError("Bilateral sigmas must be positive.")
    return cv2.bilateralFilter(image, diameter, float(sigma_color), float(sigma_space))


def remove_noise(image: np.ndarray, method: str = "median", params: Dict[str, Any] | None = None) -> np.ndarray:
    """Dispatch to one of the noise-removal filters.

    ``method`` is one of ``NOISE_METHODS``; ``params`` holds that filter's
    keyword arguments (unknown keys are ignored).
    """
    params = dict(params or {})
    method = (method or "none").lower()
    if method == "none":
        return preprocess_image(image)
    if method == "median":
        return median_filter(image, ksize=params.get("ksize", 3))
    if method == "gaussian":
        return gaussian_filter(image, ksize=params.get("ksize", 5), sigma=params.get("sigma", 0.0))
    if method == "bilateral":
        return bilateral_filter(
            image,
            diameter=params.get("diameter", 9),
            sigma_color=params.get("sigma_color", 50.0),
            sigma_space=params.get("sigma_space", 50.0),
        )
    raise ValueError(f"Unknown noise removal method '{method}'. Choose from {NOISE_METHODS}.")


def estimate_noise_sigma(image: np.ndarray) -> float:
    """Estimate Gaussian noise standard deviation (Immerkaer, 1996).

    Convolves the grayscale image with the Laplacian-difference mask
        [[1, -2, 1], [-2, 4, -2], [1, -2, 1]]
    which cancels smooth image structure, then
        sigma = sqrt(pi/2) / (6 (W-2)(H-2)) * sum |I * N|.
    """
    from .preprocessing import convert_to_grayscale

    gray = convert_to_grayscale(image).astype(np.float64)
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    response = cv2.filter2D(gray, cv2.CV_64F, kernel)[1:-1, 1:-1]
    sigma = np.sqrt(np.pi / 2.0) * np.abs(response).sum() / (6.0 * (w - 2) * (h - 2))
    return float(sigma)
