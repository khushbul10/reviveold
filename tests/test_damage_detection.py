"""Tests for automatic damage detection and mask processing."""

import numpy as np
import pytest

from modules.damage_detection import (
    DetectionConfig,
    black_hat,
    detect_bright_spots,
    detect_damage,
    detect_dark_spots,
    detect_horizontal_scratches,
    detect_vertical_scratches,
    line_kernel,
    white_tophat,
)
from modules.mask_processing import (
    MaskRefinementConfig,
    build_final_mask,
    clean_mask,
    combine_masks,
    component_shape,
    dilate_mask,
    erode_mask,
    filter_components,
    refine_mask,
    remove_small_components,
    subtract_mask,
    validate_mask,
)


def _recall(pred, gt, tol=1):
    import cv2

    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    pd = cv2.dilate(pred, k) > 0
    return float((pd & (gt > 0)).sum()) / max(int((gt > 0).sum()), 1)


# ------------------------------ detection --------------------------------- #
def test_line_kernel_orientation():
    h = line_kernel(9, 0)
    v = line_kernel(9, 90)
    assert h.shape == (1, 9) and v.shape == (9, 1)
    d = line_kernel(9, 45)
    # Euclidean length 9 at 45 deg spans ~6.4 px per axis -> 7x7 anti-diagonal
    assert d.shape == (7, 7) and np.array_equal(d, np.fliplr(np.eye(7, dtype=np.uint8)))


def test_tophat_blackhat_isolate_small_structures(gray_image):
    img = gray_image.copy()
    img[50, 50] = 255
    img[80, 80] = 0
    assert white_tophat(img, 7)[50, 50] > 50
    assert black_hat(img, 7)[80, 80] > 50


def test_vertical_and_horizontal_scratches(scratched_gray):
    img, gt = scratched_gray
    v_mask, v_resp = detect_vertical_scratches(img)
    h_mask, h_resp = detect_horizontal_scratches(img)
    assert v_mask.shape == img.shape and v_resp.shape == img.shape
    # vertical detector finds the vertical scratch, not the horizontal one
    assert v_mask[20:80, 55:68].any()
    assert not v_mask[88:95, 100:150].any()
    assert h_mask[88:95, 20:150].any()


def test_detect_damage_finds_scratches(scratched_gray):
    img, gt = scratched_gray
    res = detect_damage(img)
    assert set(np.unique(res.mask)) <= {0, 255}
    assert res.mask.shape == img.shape
    assert _recall(res.mask, gt) > 0.6
    for key in ("grayscale", "white_tophat", "black_hat", "horizontal", "vertical"):
        assert key in res.responses


def test_spot_detection(spotted_gray):
    img, gt = spotted_gray
    cfg = DetectionConfig(spot_threshold_scale=1.0)
    b, _ = detect_bright_spots(img, cfg)
    d, _ = detect_dark_spots(img, cfg)
    assert b[28:33, 28:33].any() and d[38:43, 98:103].any()


def test_no_damage_on_clean_image(gray_image, color_image):
    for img in (gray_image, color_image):
        res = detect_damage(img)
        assert np.count_nonzero(res.mask) / res.mask.size < 0.01


def test_flat_and_tiny_images_do_not_crash():
    flat = np.full((64, 64, 3), 128, np.uint8)
    assert not detect_damage(flat).mask.any()
    tiny = np.random.default_rng(0).integers(0, 255, (9, 9), dtype=np.uint8)
    assert detect_damage(tiny).mask.shape == (9, 9)


@pytest.mark.parametrize("method", ["local", "sigma", "otsu"])
def test_threshold_methods(method, scratched_gray):
    img, gt = scratched_gray
    res = detect_damage(img, DetectionConfig(threshold_method=method))
    assert res.mask.shape == img.shape and _recall(res.mask, gt) > 0.3


def test_disabled_detection_returns_empty(scratched_gray):
    img, _ = scratched_gray
    assert not detect_damage(img, DetectionConfig(enabled=False)).mask.any()


def test_hysteresis_option_runs(scratched_gray):
    img, gt = scratched_gray
    res = detect_damage(img, DetectionConfig(hysteresis_ratio=0.5))
    assert _recall(res.mask, gt) > 0.6


# ---------------------------- mask processing ----------------------------- #
def test_validate_mask_converts_and_resizes():
    m = np.zeros((10, 20), bool)
    m[2:4, 2:4] = True
    v = validate_mask(m, (20, 40))
    assert v.shape == (20, 40) and v.dtype == np.uint8 and set(np.unique(v)) == {0, 255}
    rgba = np.zeros((5, 5, 4), np.uint8)
    rgba[1, 1, 3] = 200
    assert validate_mask(rgba)[1, 1] == 255
    with pytest.raises(ValueError):
        validate_mask(None)


def test_combine_and_subtract_masks():
    a = np.zeros((10, 10), np.uint8)
    b = np.zeros((10, 10), np.uint8)
    a[0:5] = 255
    b[5:] = 255
    assert combine_masks(a, b).all()
    assert combine_masks(None, a, shape=(10, 10)).sum() == a.sum()
    assert not subtract_mask(a, a).any()
    final = build_final_mask(a, b, erase := np.full((10, 10), 255, np.uint8))
    assert not final.any() and erase.all()


def test_combine_masks_maps_manual_mask_to_image_size():
    auto = np.zeros((100, 200), np.uint8)
    manual = np.zeros((50, 100), np.uint8)  # e.g. a smaller canvas
    manual[10:20, 10:20] = 255
    out = combine_masks(auto, manual, shape=(100, 200))
    assert out.shape == (100, 200) and out[30, 30] == 255


def test_morphology_and_components():
    m = np.zeros((50, 50), np.uint8)
    m[10:20, 10:20] = 255
    m[40, 40] = 255  # isolated speck
    assert remove_small_components(m, 5)[40, 40] == 0
    assert remove_small_components(m, 5)[15, 15] == 255
    assert dilate_mask(m, 3).sum() > m.sum()
    assert erode_mask(m, 3).sum() < m.sum()
    assert clean_mask(m, open_size=3, close_size=0)[40, 40] == 0


def test_component_shape_and_filter():
    line = np.zeros((60, 60), np.uint8)
    line[30, 5:55] = 1
    length, elong, angle = component_shape(line)
    assert length > 45 and elong > 10 and (angle < 5 or angle > 175)
    m = np.zeros((60, 60), np.uint8)
    m[30, 5:55] = 255
    m[5:12, 5:12] = 255
    out = filter_components(m, min_length=30, min_elongation=5, orientations=[0])
    assert out[30, 30] == 255 and out[8, 8] == 0
    assert filter_components(m, min_length=30, orientations=[90])[30, 30] == 0


def test_refine_empty_and_full_masks():
    empty = np.zeros((20, 20), np.uint8)
    full = np.full((20, 20), 255, np.uint8)
    assert not refine_mask(empty).any()
    assert refine_mask(full).all()
    assert np.array_equal(refine_mask(full, MaskRefinementConfig(enabled=False)), full)
