"""Stage 5 - Automatic damage detection (FR-04).

Detection strategy (all classical morphology)
---------------------------------------------
1. **Spots (dust, specks, small holes)**

   * White top-hat  TH(f) = f - (f ∘ B)  keeps *bright* structures smaller
     than the structuring element B (opening removes them, the difference
     isolates them).
   * Black-hat      BH(f) = (f • B) - f  keeps *dark* structures smaller
     than B.

2. **Scratches (thin elongated lines)**

   * A horizontal scratch is thin in the *vertical* direction. A top-hat
     (or black-hat) with a short **vertical** line element L_v removes
     every bright (dark) structure thinner than |L_v| in y, producing a
     "ridge" response that contains thin horizontal lines.
   * The ridge response is then **opened with long line elements** oriented
     near the horizontal (a small family of angles, so slightly tilted
     scratches survive). Only structures that are long in that direction
     remain; compact spots and short texture are suppressed.
   * The same is done for vertical (and optionally diagonal) scratches.

3. **Adaptive thresholding** - instead of one global fixed threshold:

   * ``local``  : T(x) = c_min + k_t * sigma_local(x), where sigma_local is the
     local standard deviation of a damage-free *background* estimate
     (median filtered image). Textured regions (hair, foliage, fabric)
     therefore need a much stronger response to be called damage, which
     protects legitimate detail.
   * ``sigma``  : T = max(c_min, mean(R) + k * std(R)).
   * ``otsu``   : T = max(c_min, Otsu threshold of R).

4. **Connected-component analysis** with area, length, elongation and
   orientation constraints; components lying mostly on strong natural
   edges of the background are discarded.

The final mask is the OR of the enabled detectors.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from .mask_processing import combine_masks, empty_mask, filter_components, validate_mask
from .preprocessing import convert_to_grayscale

THRESHOLD_METHODS = ("local", "sigma", "otsu")


@dataclass
class DetectionConfig:
    """All tunable parameters of the automatic damage detector."""

    enabled: bool = True
    # Which detectors to run
    detect_bright_spots: bool = True
    detect_dark_spots: bool = True
    detect_horizontal_scratches: bool = True
    detect_vertical_scratches: bool = True
    detect_diagonal_scratches: bool = False
    # Pre-smoothing (odd kernel; 1 = off) to stop grain from triggering
    pre_blur: int = 1
    # Spots
    spot_kernel_size: int = 11      # top-hat / black-hat element diameter
    spot_min_area: int = 3
    spot_max_area: int = 200
    spot_max_elongation: float = 3.0   # dust is compact; edge fragments are not
    spot_threshold_scale: float = 2.0  # spots need stronger evidence than scratches
    # Scratches
    scratch_max_width: int = 5      # thickest scratch to detect (pixels)
    scratch_min_length: int = 40    # shortest scratch to keep (pixels)
    scratch_min_elongation: float = 8.0
    angle_tolerance: float = 15.0   # +/- tilt (deg) still counted as H / V
    hysteresis_ratio: float = 1.0   # <1 enables hysteresis (weak = ratio x strong); off by default
    # Thresholding
    threshold_method: str = "local"
    min_contrast: float = 22.0      # c_min: minimum response in grey levels
    texture_weight: float = 2.5     # k_t for the local method
    sigma_k: float = 3.0            # k for the sigma method
    texture_window: int = 31
    # False-positive control
    protect_edges: bool = True
    edge_overlap_ratio: float = 0.6

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class DetectionResult:
    """Output of :func:`detect_damage`."""

    mask: np.ndarray
    responses: Dict[str, np.ndarray] = field(default_factory=dict)
    masks: Dict[str, np.ndarray] = field(default_factory=dict)
    thresholds: Dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _odd(value: int, minimum: int = 1) -> int:
    value = max(int(value), minimum)
    return value if value % 2 == 1 else value + 1


def line_kernel(length: int, angle_deg: float) -> np.ndarray:
    """Directional (line) structuring element of given length and angle.

    0 deg = horizontal, 90 deg = vertical. The element is cropped
    symmetrically, so its anchor stays at the centre.
    """
    length = _odd(length, 3)
    size = length
    kernel = np.zeros((size, size), dtype=np.uint8)
    c = size // 2
    theta = np.deg2rad(angle_deg)
    half = (length - 1) / 2.0
    dx, dy = np.cos(theta) * half, -np.sin(theta) * half
    p1 = (int(round(c - dx)), int(round(c - dy)))
    p2 = (int(round(c + dx)), int(round(c + dy)))
    cv2.line(kernel, p1, p2, 1, 1)
    rows = np.where(kernel.any(axis=1))[0]
    cols = np.where(kernel.any(axis=0))[0]
    r = max(c - rows.min(), rows.max() - c)
    q = max(c - cols.min(), cols.max() - c)
    return np.ascontiguousarray(kernel[c - r:c + r + 1, c - q:c + q + 1])


def _angle_family(center: float, tolerance: float, step: float = 5.0) -> List[float]:
    """Angles center-tol .. center+tol, used for tilt-tolerant openings."""
    if tolerance <= 0:
        return [center]
    n = int(np.ceil(tolerance / step))
    return [center + i * tolerance / n for i in range(-n, n + 1)]


def _prepare_gray(image: np.ndarray, pre_blur: int) -> np.ndarray:
    gray = convert_to_grayscale(image)
    k = _odd(pre_blur, 1)
    k = min(k, _odd(min(gray.shape) // 2 * 2 - 1, 1))
    if k > 1:
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    return gray


def estimate_background(gray: np.ndarray, config: DetectionConfig) -> np.ndarray:
    """Damage-free background estimate via a median filter.

    The median removes structures narrower than half the window, i.e. dust
    and scratches, while keeping large-scale image content and edges.
    """
    k = _odd(max(config.spot_kernel_size, 2 * config.scratch_max_width + 3, 5))
    k = min(k, _odd(min(gray.shape) - 2 if min(gray.shape) > 3 else 1))
    if k < 3:
        return gray.copy()
    return cv2.medianBlur(gray, k)


def local_std(image: np.ndarray, window: int) -> np.ndarray:
    """Local standard deviation: sqrt(E[x^2] - E[x]^2) over a box window."""
    window = _odd(window, 3)
    f = image.astype(np.float32)
    mean = cv2.boxFilter(f, cv2.CV_32F, (window, window), borderType=cv2.BORDER_REFLECT)
    sq = cv2.boxFilter(f * f, cv2.CV_32F, (window, window), borderType=cv2.BORDER_REFLECT)
    return np.sqrt(np.maximum(sq - mean * mean, 0.0))


def local_texture_scale(gray: np.ndarray, background: np.ndarray, window: int) -> np.ndarray:
    """Robust local texture / noise scale sigma_local(x).

    The high-pass residual r = |f - background| contains fine texture,
    grain *and* damage. Its local **median** (median absolute deviation,
    scaled by 1.4826 to estimate a standard deviation for Gaussian data)
    ignores sparse outliers such as scratches and dust, so damage does not
    raise its own threshold, while genuinely textured regions (hair,
    foliage, fabric) receive a high threshold.
    """
    residual = cv2.absdiff(gray, background)
    window = _odd(window, 3)
    window = min(window, _odd(max(min(gray.shape) - 2, 3), 3))
    mad = cv2.medianBlur(residual, window) if window >= 3 else residual
    # Smooth the blocky median map slightly.
    mad = cv2.blur(mad.astype(np.float32), (window, window))
    return 1.4826 * mad


def response_texture_scale(response: np.ndarray, window: int) -> np.ndarray:
    """Robust local level of a (sparse) detector response.

    1.4826 x local median of the response itself. Directional scratch
    responses are near zero in random texture (texture seldom forms long
    straight lines), so this threshold stays low on grass or fabric where an
    image-texture threshold would hide genuine scratches, yet rises where
    many line-like structures exist (e.g. hair, wood grain).
    """
    window = _odd(window, 3)
    window = min(window, _odd(max(min(response.shape) - 2, 3), 3))
    r8 = np.clip(response, 0, 255).astype(np.uint8)
    med = cv2.medianBlur(r8, window) if window >= 3 else r8
    return 1.4826 * cv2.blur(med.astype(np.float32), (window, window))


def threshold_response(
    response: np.ndarray,
    config: DetectionConfig,
    texture: Optional[np.ndarray] = None,
    scale: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """Binarise a detector response with the configured adaptive method.

    ``scale`` divides the response, i.e. multiplies the effective threshold
    (used to demand stronger evidence for isolated spots).
    Returns the binary mask and a representative (mean) threshold value.
    """
    r = response.astype(np.float32) / max(float(scale), 1e-6)
    method = config.threshold_method if config.threshold_method in THRESHOLD_METHODS else "local"
    if method == "local":
        if texture is None:
            texture = np.zeros_like(r)
        t_map = config.min_contrast + config.texture_weight * texture
        mask = r > t_map
        t_value = float(t_map.mean())
    elif method == "sigma":
        t_value = max(config.min_contrast, float(r.mean() + config.sigma_k * r.std()))
        mask = r > t_value
    else:  # otsu
        r8 = np.clip(r, 0, 255).astype(np.uint8)
        if r8.max() == r8.min():
            t_otsu = 255.0
        else:
            t_otsu, _ = cv2.threshold(r8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        t_value = max(config.min_contrast, float(t_otsu))
        mask = r > t_value
    return np.where(mask, 255, 0).astype(np.uint8), t_value


def hysteresis_threshold(strong: np.ndarray, weak: np.ndarray) -> np.ndarray:
    """Canny-style hysteresis on two binary maps.

    A connected component of ``weak | strong`` is kept only if it contains
    at least one ``strong`` pixel. A scratch that is clearly visible over a
    flat area therefore stays detected where it crosses clutter, while weak
    responses that are not connected to strong evidence are discarded.
    """
    if not strong.any():
        return strong
    candidates = cv2.bitwise_or(weak, strong)
    n, labels = cv2.connectedComponents(candidates, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[np.unique(labels[strong > 0])] = True
    keep[0] = False
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def _edge_protection(mask: np.ndarray, background: np.ndarray, ratio: float) -> np.ndarray:
    """Drop components lying mostly on strong natural edges of the background.

    Edges come from Canny on the (damage-free) background estimate with
    thresholds derived from the median intensity (the usual 0.66/1.33 rule).
    """
    if not mask.any():
        return mask
    med = float(np.median(background))
    lo, hi = int(max(0, 0.66 * med)), int(min(255, 1.33 * med))
    edges = cv2.Canny(background, max(lo, 20), max(hi, 40))
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    on_edge = np.bincount(labels[edges > 0].ravel(), minlength=n).astype(np.float64)
    area = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
    keep = np.ones(n, dtype=bool)
    keep[0] = False
    keep[1:] = (on_edge[1:] / np.maximum(area[1:], 1.0)) < ratio
    return np.where(keep[labels], 255, 0).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Morphological responses
# --------------------------------------------------------------------------- #
def white_tophat(gray: np.ndarray, kernel_size: int) -> np.ndarray:
    """White top-hat: f - opening(f). Highlights small bright details."""
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(kernel_size, 3),) * 2)
    return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, se)


def black_hat(gray: np.ndarray, kernel_size: int) -> np.ndarray:
    """Black-hat: closing(f) - f. Highlights small dark details."""
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(kernel_size, 3),) * 2)
    return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, se)


def directional_scratch_response(
    gray: np.ndarray,
    orientation: float,
    max_width: int,
    min_length: int,
    angle_tolerance: float,
) -> np.ndarray:
    """Response to thin bright *and* dark lines along ``orientation`` (deg).

    1. ridge = max(top-hat, black-hat) with a short line element
       *perpendicular* to the scratch (length = max_width + 2): only
       structures thinner than that across the scratch direction remain.
    2. elongated = max over a family of angles of opening(ridge, long line
       element along the scratch): only structures that are long in the
       scratch direction remain.
    """
    cross_len = _odd(max_width + 2, 3)
    cross_se = line_kernel(cross_len, orientation + 90.0)
    bright = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cross_se)
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cross_se)
    ridge = cv2.max(bright, dark)

    # Opening length: half of the minimum length keeps scratches that are
    # slightly curved or broken; the exact length test is done later on the
    # connected components.
    open_len = _odd(max(min_length // 2, 7), 7)
    open_len = min(open_len, _odd(max(min(gray.shape) - 2, 3), 3))
    response = np.zeros_like(ridge)
    for angle in _angle_family(orientation, angle_tolerance):
        response = cv2.max(response, cv2.morphologyEx(ridge, cv2.MORPH_OPEN, line_kernel(open_len, angle)))
    return response


# --------------------------------------------------------------------------- #
# Individual detectors (public API)
# --------------------------------------------------------------------------- #
def _context(image: np.ndarray, config: DetectionConfig):
    gray = _prepare_gray(image, config.pre_blur)
    background = estimate_background(gray, config)
    texture = local_texture_scale(gray, background, config.texture_window)
    return gray, background, texture


def detect_bright_spots(
    image: np.ndarray,
    config: Optional[DetectionConfig] = None,
    _ctx=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect small bright spots (dust, white specks, small holes).

    Returns ``(mask, white_tophat_response)``.
    """
    config = config or DetectionConfig()
    gray, background, texture = _ctx or _context(image, config)
    response = white_tophat(gray, config.spot_kernel_size)
    binary, _ = threshold_response(response, config, texture, config.spot_threshold_scale)
    mask = filter_components(
        binary,
        min_area=config.spot_min_area,
        max_area=config.spot_max_area,
        max_elongation=config.spot_max_elongation,
    )
    if config.protect_edges:
        mask = _edge_protection(mask, background, config.edge_overlap_ratio)
    return mask, response


def detect_dark_spots(
    image: np.ndarray,
    config: Optional[DetectionConfig] = None,
    _ctx=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect small dark spots (mould, ink, dark specks).

    Returns ``(mask, black_hat_response)``.
    """
    config = config or DetectionConfig()
    gray, background, texture = _ctx or _context(image, config)
    response = black_hat(gray, config.spot_kernel_size)
    binary, _ = threshold_response(response, config, texture, config.spot_threshold_scale)
    mask = filter_components(
        binary,
        min_area=config.spot_min_area,
        max_area=config.spot_max_area,
        max_elongation=config.spot_max_elongation,
    )
    if config.protect_edges:
        mask = _edge_protection(mask, background, config.edge_overlap_ratio)
    return mask, response


def _detect_scratches(image, config, orientations: Iterable[float], _ctx=None):
    gray, background, texture = _ctx or _context(image, config)
    orientations = list(orientations)
    response = np.zeros_like(gray)
    for o in orientations:
        response = cv2.max(
            response,
            directional_scratch_response(
                gray, o, config.scratch_max_width, config.scratch_min_length, config.angle_tolerance
            ),
        )
    scratch_texture = response_texture_scale(response, config.texture_window)
    binary, _ = threshold_response(response, config, scratch_texture)
    if config.hysteresis_ratio < 1.0:
        # weak threshold: R > ratio * T  (threshold_response divides R by scale)
        weak, _ = threshold_response(response, config, scratch_texture, scale=config.hysteresis_ratio)
        binary = hysteresis_threshold(binary, weak)
    mask = filter_components(
        binary,
        min_area=max(config.scratch_min_length // 2, 2),
        min_length=config.scratch_min_length,
        min_elongation=config.scratch_min_elongation,
        orientations=orientations,
        orientation_tolerance=config.angle_tolerance + 10.0,
    )
    if config.protect_edges:
        mask = _edge_protection(mask, background, config.edge_overlap_ratio)
    return mask, response


def detect_horizontal_scratches(
    image: np.ndarray,
    config: Optional[DetectionConfig] = None,
    _ctx=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect thin horizontal (± angle_tolerance) bright or dark scratches.

    Returns ``(mask, horizontal_response)``.
    """
    return _detect_scratches(image, config or DetectionConfig(), [0.0], _ctx)


def detect_vertical_scratches(
    image: np.ndarray,
    config: Optional[DetectionConfig] = None,
    _ctx=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect thin vertical (± angle_tolerance) bright or dark scratches.

    Returns ``(mask, vertical_response)``.
    """
    return _detect_scratches(image, config or DetectionConfig(), [90.0], _ctx)


def detect_diagonal_scratches(
    image: np.ndarray,
    config: Optional[DetectionConfig] = None,
    _ctx=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect thin scratches at roughly 45 deg and 135 deg."""
    return _detect_scratches(image, config or DetectionConfig(), [45.0, 135.0], _ctx)


def _normalise_for_display(response: np.ndarray) -> np.ndarray:
    """Stretch a response map to 0..255 using its 99.5th percentile."""
    r = response.astype(np.float32)
    hi = float(np.percentile(r, 99.5)) if r.size else 0.0
    if hi <= 0:
        return np.zeros(r.shape, dtype=np.uint8)
    return np.clip(r / hi * 255.0, 0, 255).astype(np.uint8)


def detect_damage(image: np.ndarray, config: Optional[DetectionConfig] = None) -> DetectionResult:
    """Run every enabled detector and combine them into one binary mask.

    Returns a :class:`DetectionResult` whose ``mask`` is uint8 {0, 255} with
    the same height/width as ``image``. ``responses`` holds display-ready
    response maps (grayscale, white top-hat, black-hat, horizontal, vertical,
    diagonal, background, texture); ``masks`` holds the per-detector masks.
    """
    config = config or DetectionConfig()
    shape = image.shape[:2]
    gray_raw = convert_to_grayscale(image)
    if not config.enabled:
        return DetectionResult(mask=empty_mask(shape), responses={"grayscale": gray_raw})

    ctx = _context(image, config)
    gray, background, texture = ctx
    masks: Dict[str, np.ndarray] = {}
    raw: Dict[str, np.ndarray] = {}

    # Spot responses are always computed for the analysis view.
    bright_mask, raw["white_tophat"] = detect_bright_spots(image, config, ctx)
    dark_mask, raw["black_hat"] = detect_dark_spots(image, config, ctx)
    if config.detect_bright_spots:
        masks["bright_spots"] = bright_mask
    if config.detect_dark_spots:
        masks["dark_spots"] = dark_mask

    h_mask, raw["horizontal"] = detect_horizontal_scratches(image, config, ctx)
    v_mask, raw["vertical"] = detect_vertical_scratches(image, config, ctx)
    if config.detect_horizontal_scratches:
        masks["horizontal_scratches"] = h_mask
    if config.detect_vertical_scratches:
        masks["vertical_scratches"] = v_mask
    if config.detect_diagonal_scratches:
        masks["diagonal_scratches"], raw["diagonal"] = detect_diagonal_scratches(image, config, ctx)

    final = combine_masks(*masks.values(), shape=shape) if masks else empty_mask(shape)

    responses = {"grayscale": gray_raw, "smoothed": gray, "background": background}
    responses.update({k: _normalise_for_display(v) for k, v in raw.items()})
    responses["texture"] = _normalise_for_display(texture)
    mean_t = float(config.min_contrast + config.texture_weight * texture.mean())
    return DetectionResult(
        mask=validate_mask(final, shape),
        responses=responses,
        masks=masks,
        thresholds={"mean_local_threshold": mean_t, "mean_texture_scale": float(texture.mean())},
    )
