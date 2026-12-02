"""Stages 6-8 - Binary damage-mask utilities (FR-05, FR-06).

Mask convention (everywhere in ReviveOld)
-----------------------------------------
* single channel, ``uint8``, same height/width as the image
* 255 = damaged pixel, 0 = undamaged pixel

Morphology refresher
--------------------
* Erosion   (A ⊖ B): keeps a pixel only if B fits entirely inside A -> shrinks.
* Dilation  (A ⊕ B): marks a pixel if B touches A -> grows.
* Opening   (A ∘ B) = (A ⊖ B) ⊕ B: removes specks smaller than B.
* Closing   (A • B) = (A ⊕ B) ⊖ B: fills gaps/holes smaller than B.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate_mask(mask: np.ndarray, shape: Optional[Sequence[int]] = None, threshold: int = 127) -> np.ndarray:
    """Return a valid binary mask (uint8, values {0, 255}, 2-D).

    * bool / float / multi-channel masks are converted,
    * if ``shape`` (H, W[, C]) is given and differs, the mask is resized with
      nearest-neighbour interpolation (no new grey values are introduced).

    Raises ``ValueError`` for ``None`` or non-array input.
    """
    if mask is None or not isinstance(mask, np.ndarray):
        raise ValueError("Mask must be a NumPy array.")
    if mask.size == 0:
        raise ValueError("Mask is empty.")
    m = mask
    if m.ndim == 3:
        # Any non-zero channel counts as damage (e.g. RGBA canvas output).
        m = m.max(axis=2)
    elif m.ndim != 2:
        raise ValueError(f"Mask must be 2-D or 3-D, got shape {mask.shape}.")

    if m.dtype == bool:
        m = m.astype(np.uint8) * 255
    elif np.issubdtype(m.dtype, np.floating):
        m = np.where(m > (0.5 if m.max() <= 1.0 else threshold), 255, 0).astype(np.uint8)
    else:
        m = np.where(m > threshold, 255, 0).astype(np.uint8)

    if shape is not None:
        h, w = int(shape[0]), int(shape[1])
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(m)


def empty_mask(shape: Sequence[int]) -> np.ndarray:
    """Return an all-zero mask for an image of the given shape."""
    return np.zeros((int(shape[0]), int(shape[1])), dtype=np.uint8)


def mask_coverage(mask: np.ndarray) -> float:
    """Fraction of pixels marked as damaged (0..1)."""
    if mask is None or mask.size == 0:
        return 0.0
    return float(np.count_nonzero(mask)) / float(mask.size)


def _structuring_element(size: int, shape: str = "ellipse") -> np.ndarray:
    size = max(1, int(size))
    shapes = {"ellipse": cv2.MORPH_ELLIPSE, "rect": cv2.MORPH_RECT, "cross": cv2.MORPH_CROSS}
    return cv2.getStructuringElement(shapes.get(shape, cv2.MORPH_ELLIPSE), (size, size))


# --------------------------------------------------------------------------- #
# Morphology
# --------------------------------------------------------------------------- #
def dilate_mask(mask: np.ndarray, size: int = 3, iterations: int = 1) -> np.ndarray:
    """Grow the damaged area. Used to cover the soft halo around scratches."""
    mask = validate_mask(mask)
    if size <= 1 or iterations <= 0:
        return mask
    return cv2.dilate(mask, _structuring_element(size), iterations=int(iterations))


def erode_mask(mask: np.ndarray, size: int = 3, iterations: int = 1) -> np.ndarray:
    """Shrink the damaged area (removes thin false responses)."""
    mask = validate_mask(mask)
    if size <= 1 or iterations <= 0:
        return mask
    return cv2.erode(mask, _structuring_element(size), iterations=int(iterations))


def clean_mask(mask: np.ndarray, open_size: int = 0, close_size: int = 3) -> np.ndarray:
    """Morphological clean-up: opening removes specks, closing bridges gaps.

    ``0`` or ``1`` disables the corresponding operation.
    """
    mask = validate_mask(mask)
    if open_size and open_size > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _structuring_element(open_size))
    if close_size and close_size > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _structuring_element(close_size))
    return mask


# --------------------------------------------------------------------------- #
# Connected-component analysis
# --------------------------------------------------------------------------- #
def remove_small_components(mask: np.ndarray, min_area: int = 5, connectivity: int = 8) -> np.ndarray:
    """Remove 8-connected blobs whose pixel area is below ``min_area``."""
    mask = validate_mask(mask)
    if min_area <= 1 or not mask.any():
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=connectivity)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def component_shape(component: np.ndarray) -> Tuple[float, float, float]:
    """Shape descriptors of a single binary blob from its second moments.

    Returns ``(length, elongation, orientation_deg)`` where

    * covariance eigenvalues l1 >= l2 come from the central moments
      mu20, mu02, mu11 (normalised by area),
    * ``length``      ~ sqrt(12 * l1)  (exact for a thin line segment),
    * ``elongation``  = sqrt(l1 / l2)  (1 for a disc, large for a line),
    * ``orientation`` = 0.5 * atan2(2 mu11, mu20 - mu02) in degrees,
      0 deg = horizontal, 90 deg = vertical (image y axis points down, so
      the sign is flipped to give the usual counter-clockwise convention).
    """
    m = cv2.moments(component, binaryImage=True)
    area = m["m00"]
    if area <= 0:
        return 0.0, 0.0, 0.0
    mu20, mu02, mu11 = m["mu20"] / area, m["mu02"] / area, m["mu11"] / area
    common = np.sqrt(((mu20 - mu02) / 2.0) ** 2 + mu11 ** 2)
    l1 = (mu20 + mu02) / 2.0 + common
    l2 = (mu20 + mu02) / 2.0 - common
    l2 = max(l2, 1.0 / 12.0)  # variance of a 1-pixel-wide line across its width
    length = float(np.sqrt(12.0 * max(l1, 0.0)))
    elongation = float(np.sqrt(max(l1, 0.0) / l2))
    orientation = float(np.degrees(-0.5 * np.arctan2(2.0 * mu11, mu20 - mu02))) % 180.0
    return length, elongation, orientation


def _angle_distance(a: float, b: float) -> float:
    """Smallest difference between two undirected line orientations (deg)."""
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def filter_components(
    mask: np.ndarray,
    min_area: int = 1,
    max_area: Optional[int] = None,
    min_length: float = 0.0,
    min_elongation: float = 0.0,
    max_elongation: Optional[float] = None,
    orientations: Optional[Sequence[float]] = None,
    orientation_tolerance: float = 25.0,
    connectivity: int = 8,
) -> np.ndarray:
    """Keep only connected components that satisfy area / shape constraints.

    This is the connected-component analysis step that separates *spots*
    (small compact blobs) from *scratches* (long, thin, oriented blobs) and
    rejects responses that do not look like damage.
    """
    mask = validate_mask(mask)
    if not mask.any():
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=connectivity)
    keep = np.zeros(n, dtype=bool)
    need_shape = min_length > 0 or min_elongation > 0 or max_elongation is not None or orientations is not None

    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area or (max_area is not None and area > max_area):
            continue
        if not need_shape:
            keep[i] = True
            continue
        x, y, w, h = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                      stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
        # Cheap pre-check: the bounding-box diagonal bounds the length.
        if min_length > 0 and np.hypot(w, h) < 0.8 * min_length:
            continue
        roi = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
        length, elongation, angle = component_shape(roi)
        if length < min_length or elongation < min_elongation:
            continue
        if max_elongation is not None and elongation > max_elongation:
            continue
        if orientations is not None and min(
            _angle_distance(angle, o) for o in orientations
        ) > orientation_tolerance:
            continue
        keep[i] = True
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def count_components(mask: np.ndarray) -> int:
    """Number of 8-connected damaged regions in a mask."""
    mask = validate_mask(mask)
    n, _ = cv2.connectedComponents(mask, connectivity=8)
    return int(n - 1)


# --------------------------------------------------------------------------- #
# Combination
# --------------------------------------------------------------------------- #
def combine_masks(*masks: Optional[np.ndarray], shape: Optional[Sequence[int]] = None) -> np.ndarray:
    """Pixel-wise OR of any number of masks: M = M1 OR M2 OR ...

    ``None`` entries are ignored. All masks are mapped to ``shape`` (or to the
    first mask's shape) with nearest-neighbour resizing.
    """
    valid: List[np.ndarray] = [m for m in masks if m is not None]
    if not valid:
        if shape is None:
            raise ValueError("combine_masks needs at least one mask or a shape.")
        return empty_mask(shape)
    target = shape if shape is not None else valid[0].shape[:2]
    out = empty_mask(target)
    for m in valid:
        out = cv2.bitwise_or(out, validate_mask(m, target))
    return out


def subtract_mask(mask: np.ndarray, eraser: Optional[np.ndarray]) -> np.ndarray:
    """Remove the ``eraser`` region from ``mask``: M AND NOT E."""
    mask = validate_mask(mask)
    if eraser is None:
        return mask
    return cv2.bitwise_and(mask, cv2.bitwise_not(validate_mask(eraser, mask.shape)))


def build_final_mask(
    auto_mask: Optional[np.ndarray],
    manual_add: Optional[np.ndarray] = None,
    manual_erase: Optional[np.ndarray] = None,
    shape: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Combine automatic and manual masks.

        M_final = (M_automatic OR M_manual_add) AND NOT M_manual_erase

    The eraser term is an extension of the specification's
    ``M_auto OR M_manual`` that lets the user remove false detections.
    """
    if shape is None:
        for m in (auto_mask, manual_add, manual_erase):
            if m is not None:
                shape = m.shape[:2]
                break
    if shape is None:
        raise ValueError("build_final_mask needs at least one mask or a shape.")
    combined = combine_masks(auto_mask, manual_add, shape=shape)
    return subtract_mask(combined, manual_erase)


# --------------------------------------------------------------------------- #
# Refinement
# --------------------------------------------------------------------------- #
@dataclass
class MaskRefinementConfig:
    """Parameters of the mask-refinement stage."""

    enabled: bool = True
    min_component_area: int = 3
    open_size: int = 0
    close_size: int = 3
    dilation_size: int = 3
    dilation_iterations: int = 1


def refine_mask(mask: np.ndarray, config: Optional[MaskRefinementConfig] = None) -> np.ndarray:
    """Refine a damage mask: small-component removal -> open -> close -> dilate.

    Dilation (mask expansion) is important before inpainting: scratches have
    a blurred border that would otherwise be propagated *into* the hole.
    """
    config = config or MaskRefinementConfig()
    mask = validate_mask(mask)
    if not config.enabled:
        return mask
    mask = remove_small_components(mask, config.min_component_area)
    mask = clean_mask(mask, config.open_size, config.close_size)
    mask = dilate_mask(mask, config.dilation_size, config.dilation_iterations)
    return mask


# --------------------------------------------------------------------------- #
# Visualisation
# --------------------------------------------------------------------------- #
def overlay_mask(
    image: np.ndarray,
    mask: np.ndarray,
    color: Tuple[int, int, int] = (0, 0, 255),
    alpha: float = 0.55,
) -> np.ndarray:
    """Blend a coloured mask over a BGR/grayscale image for inspection."""
    if image.ndim == 2:
        base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        base = image[:, :, :3].copy()
    mask = validate_mask(mask, base.shape)
    sel = mask > 0
    if sel.any():
        colour = np.array(color, dtype=np.float32)
        base_f = base.astype(np.float32)
        base_f[sel] = (1.0 - alpha) * base_f[sel] + alpha * colour
        base = np.clip(base_f, 0, 255).astype(np.uint8)
    return base


def mask_statistics(mask: np.ndarray) -> Dict[str, float]:
    """Summary statistics of a mask for display."""
    mask = validate_mask(mask)
    return {
        "damaged_pixels": int(np.count_nonzero(mask)),
        "coverage_percent": 100.0 * mask_coverage(mask),
        "regions": count_components(mask),
    }
