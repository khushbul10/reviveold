"""Stage 9 - Classical image inpainting (FR-07).

Both methods fill the masked region Ω from its boundary ∂Ω inwards:

* **Telea (2004), Fast Marching Method** - pixels are filled in order of
  their distance to the boundary (computed by FMM, which solves the eikonal
  equation |∇T| = 1). Each new pixel p is a weighted average of first-order
  Taylor estimates from known neighbours q in a radius-ε disc:

      I(p) = Σ w(p,q) [I(q) + ∇I(q)·(p − q)] / Σ w(p,q),

  with w = directional · geometric-distance · level-set-distance factors.

* **Navier-Stokes (Bertalmio, Bertozzi, Sapiro 2001)** - treats image
  intensity as a stream function of an incompressible fluid. Isophotes
  (lines of equal intensity) arriving at ∂Ω are continued into Ω by
  propagating the image smoothness (Laplacian ΔI) along them, i.e. solving
  ∇(ΔI) · ∇⊥I = 0 with anisotropic diffusion.

Both work well for thin scratches and small holes; neither can invent
large missing structures (see README "Limitations").
"""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

from .mask_processing import mask_coverage, validate_mask
from .preprocessing import preprocess_image

INPAINT_METHODS = ("telea", "ns")
METHOD_LABELS = {"telea": "Telea (Fast Marching)", "ns": "Navier-Stokes"}

#: Above this fraction of masked pixels the result is meaningless.
MAX_INPAINT_COVERAGE = 0.6


class InpaintingWarning(UserWarning):
    """Signals that inpainting was skipped or is likely to be poor."""


def _validate_radius(radius: float) -> float:
    try:
        radius = float(radius)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Inpainting radius must be a number, got {radius!r}.") from exc
    if not 1.0 <= radius <= 50.0:
        raise ValueError(f"Inpainting radius must be in [1, 50], got {radius}.")
    return radius


def _inpaint(image: np.ndarray, mask: np.ndarray, radius: float, flag: int) -> Tuple[np.ndarray, Dict]:
    """Shared validation + cv2.inpaint call.

    Returns ``(result, info)`` where ``info`` reports skipped / warning states.
    Never raises for empty or full masks: the input is returned unchanged.
    """
    image = preprocess_image(image)
    mask = validate_mask(mask, image.shape)
    radius = _validate_radius(radius)
    coverage = mask_coverage(mask)
    info = {"coverage": coverage, "skipped": False, "warning": None}

    if coverage == 0.0:
        info.update(skipped=True, warning="Damage mask is empty - nothing to inpaint.")
        return image, info
    if coverage >= 0.999:
        info.update(skipped=True, warning="Damage mask covers the whole image - inpainting is impossible.")
        return image, info
    if coverage > MAX_INPAINT_COVERAGE:
        info["warning"] = (
            f"Damage mask covers {coverage:.0%} of the image. Classical inpainting "
            "only works for small regions; expect blurry results."
        )
    # cv2.inpaint supports 8-bit 1- and 3-channel images.
    result = cv2.inpaint(image, mask, radius, flag)
    return result, info


def telea_inpainting(image: np.ndarray, mask: np.ndarray, radius: float = 3) -> np.ndarray:
    """Inpaint ``mask`` (255 = damaged) using Telea's Fast Marching Method."""
    return _inpaint(image, mask, radius, cv2.INPAINT_TELEA)[0]


def ns_inpainting(image: np.ndarray, mask: np.ndarray, radius: float = 3) -> np.ndarray:
    """Inpaint ``mask`` (255 = damaged) using the Navier-Stokes method."""
    return _inpaint(image, mask, radius, cv2.INPAINT_NS)[0]


def inpaint_image(
    image: np.ndarray,
    mask: np.ndarray,
    method: str = "telea",
    radius: float = 3,
) -> Tuple[np.ndarray, Dict]:
    """Dispatcher returning ``(result, info)`` for the pipeline and the UI."""
    method = (method or "telea").lower()
    if method in ("navier-stokes", "navier_stokes"):
        method = "ns"
    if method not in INPAINT_METHODS:
        raise ValueError(f"Unknown inpainting method '{method}'. Choose from {INPAINT_METHODS}.")
    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    return _inpaint(image, mask, radius, flag)
