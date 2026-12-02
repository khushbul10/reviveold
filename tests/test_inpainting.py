"""Tests for inpainting, enhancement stages and the full restoration pipeline."""

import cv2
import numpy as np
import pytest

from modules.color_correction import correct_color, estimate_color_cast, gray_world_white_balance, white_patch_balance
from modules.contrast_enhancement import (
    apply_clahe,
    contrast_stretching,
    enhance_contrast,
    gamma_correction,
    histogram_equalization,
)
from modules.degradation_analysis import analyze_degradation
from modules.inpainting import inpaint_image, ns_inpainting, telea_inpainting
from modules.restoration_pipeline import RestorationConfig, restore_image
from modules.sharpening import laplacian_sharpening, sharpen_image, unsharp_mask


def _mse(a, b):
    return float(np.mean((a.astype(float) - b.astype(float)) ** 2))


# ------------------------------- inpainting ------------------------------- #
@pytest.mark.parametrize("fn", [telea_inpainting, ns_inpainting])
def test_inpainting_repairs_scratches(fn, gray_image, scratched_gray):
    img, gt = scratched_gray
    mask = cv2.dilate(gt, np.ones((3, 3), np.uint8))
    out = fn(img, mask, 3)
    assert out.shape == img.shape
    assert _mse(out, gray_image) < 0.1 * _mse(img, gray_image)


@pytest.mark.parametrize("fn", [telea_inpainting, ns_inpainting])
def test_inpainting_color(fn, color_image):
    dmg = color_image.copy()
    mask = np.zeros(dmg.shape[:2], np.uint8)
    cv2.line(dmg, (0, 64), (159, 64), (255, 255, 255), 2)
    cv2.line(mask, (0, 64), (159, 64), 255, 4)
    out = fn(dmg, mask, 3)
    assert out.shape == color_image.shape
    assert _mse(out, color_image) < _mse(dmg, color_image)


def test_empty_and_full_masks_do_not_crash(gray_image):
    out, info = inpaint_image(gray_image, np.zeros_like(gray_image), "telea", 3)
    assert np.array_equal(out, gray_image) and info["skipped"]
    out, info = inpaint_image(gray_image, np.full_like(gray_image, 255), "ns", 3)
    assert np.array_equal(out, gray_image) and info["skipped"] and info["warning"]


def test_inpainting_validation(gray_image):
    mask = np.zeros_like(gray_image)
    with pytest.raises(ValueError):
        telea_inpainting(gray_image, mask, 0)
    with pytest.raises(ValueError):
        inpaint_image(gray_image, mask, "patchmatch")
    # mask of a different size is mapped to the image size
    small = np.zeros((10, 10), np.uint8)
    small[5, 5] = 255
    assert telea_inpainting(gray_image, small, 3).shape == gray_image.shape


# -------------------------------- contrast -------------------------------- #
def _faded(img):
    return (img.astype(float) * 0.4 + 70).astype(np.uint8)


@pytest.mark.parametrize("fn", [histogram_equalization, apply_clahe, contrast_stretching])
def test_contrast_methods_increase_spread(fn, gray_image, color_image):
    for img in (gray_image, color_image):
        low = _faded(img)
        out = fn(low)
        assert out.shape == low.shape
        g_out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY) if out.ndim == 3 else out
        g_low = cv2.cvtColor(low, cv2.COLOR_BGR2GRAY) if low.ndim == 3 else low
        assert g_out.std() > g_low.std()


def test_histogram_equalization_flattens_histogram(gray_image):
    eq = histogram_equalization(_faded(gray_image))
    assert eq.min() <= 5 and eq.max() >= 250


def test_gamma_and_validation(gray_image):
    assert gamma_correction(gray_image, 0.5).mean() > gray_image.mean()
    assert gamma_correction(gray_image, 2.0).mean() < gray_image.mean()
    with pytest.raises(ValueError):
        gamma_correction(gray_image, 0)
    with pytest.raises(ValueError):
        apply_clahe(gray_image, -1)
    with pytest.raises(ValueError):
        contrast_stretching(gray_image, 50, 10)


def test_clahe_on_tiny_and_flat_images():
    assert apply_clahe(np.full((4, 4), 100, np.uint8)).shape == (4, 4)
    assert np.array_equal(contrast_stretching(np.full((10, 10), 7, np.uint8)), np.full((10, 10), 7, np.uint8))
    assert enhance_contrast(np.full((10, 10), 7, np.uint8), "none").shape == (10, 10)


def test_color_contrast_preserves_hue(color_image):
    out = apply_clahe(color_image, 3.0, 8)
    lab_in = cv2.cvtColor(color_image, cv2.COLOR_BGR2LAB).astype(int)
    lab_out = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(int)
    assert np.abs(lab_out[:, :, 1:] - lab_in[:, :, 1:]).mean() < 4


# ---------------------------- colour correction --------------------------- #
def test_white_balance_removes_cast(color_image):
    gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
    neutral = cv2.merge([gray, gray, gray])
    cast = np.clip(neutral * np.array([0.7, 1.0, 1.2]), 0, 255).astype(np.uint8)
    assert estimate_color_cast(cast)["magnitude"] > 5
    for fn in (gray_world_white_balance, white_patch_balance):
        out = fn(cast)
        assert estimate_color_cast(out)["magnitude"] < estimate_color_cast(cast)["magnitude"]


def test_color_correction_skips_grayscale(gray_image):
    assert np.array_equal(gray_world_white_balance(gray_image), gray_image)
    assert np.array_equal(white_patch_balance(gray_image), gray_image)
    assert np.array_equal(correct_color(gray_image, "gray_world"), gray_image)
    with pytest.raises(ValueError):
        correct_color(gray_image, "retinex")


def test_partial_strength(color_image):
    assert np.array_equal(gray_world_white_balance(color_image, strength=0.0), color_image)


# -------------------------------- sharpening ------------------------------ #
@pytest.mark.parametrize("fn", [lambda im: unsharp_mask(im, 1.5, 1.5, 0.0),
                                lambda im: laplacian_sharpening(im, 0.8)])
def test_sharpening_restores_detail(fn, gray_image, color_image):
    for img in (gray_image, color_image):
        blurred = cv2.GaussianBlur(img, (0, 0), 1.5)
        out = fn(blurred)
        lap = lambda x: cv2.Laplacian(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) if x.ndim == 3 else x, cv2.CV_64F).var()
        assert out.shape == img.shape and lap(out) > lap(blurred)


def test_sharpening_zero_and_validation(gray_image):
    assert np.array_equal(unsharp_mask(gray_image, amount=0), gray_image)
    with pytest.raises(ValueError):
        unsharp_mask(gray_image, sigma=0)
    with pytest.raises(ValueError):
        laplacian_sharpening(gray_image, 10)
    with pytest.raises(ValueError):
        sharpen_image(gray_image, "deconv")


def test_halo_limit_bounds_overshoot(gray_image):
    step = np.zeros((40, 40), np.uint8)
    step[:, 20:] = 200
    out = unsharp_mask(step, 2.0, 3.0, 0.0, halo_margin=5)
    assert out.max() <= 205 and out.min() == 0


# --------------------------------- pipeline ------------------------------- #
def test_pipeline_returns_all_stages(color_image):
    original = color_image.copy()
    res = restore_image(color_image, RestorationConfig())
    for key in ("original", "denoised", "damage_mask", "inpainted", "enhanced", "final", "timings"):
        assert key in res
    assert res["final"].shape == color_image.shape
    assert np.array_equal(color_image, original)  # input untouched


def test_pipeline_repairs_damage(gray_image, scratched_gray):
    img, gt = scratched_gray
    cfg = {"noise": {"enabled": False}, "contrast": {"enabled": False}, "sharpening": {"enabled": False}}
    res = restore_image(img, cfg)
    assert _mse(res["final"], gray_image) < 0.5 * _mse(img, gray_image)


def test_pipeline_manual_mask_and_eraser(gray_image):
    manual = np.zeros((64, 80), np.uint8)  # half-size canvas mask
    manual[10:20, 10:20] = 255
    erase = np.zeros_like(gray_image)
    erase[25:35, 25:35] = 255
    res = restore_image(gray_image, {"detection": {"enabled": False}}, manual_mask=manual, erase_mask=erase)
    assert res["damage_mask"].shape == gray_image.shape
    # half-size mask rows/cols 10..20 map to 20..40 at full size
    assert res["damage_mask"][22, 22] == 255  # painted damage is kept
    assert res["damage_mask"][25:35, 25:35].max() == 0  # erased stays erased after dilation
    assert res["damage_mask"][30, 30] == 0


def test_pipeline_all_disabled_is_identity(color_image):
    off = {"enabled": False}
    cfg = {k: off for k in ("noise", "detection", "inpainting", "contrast", "color", "sharpening")}
    res = restore_image(color_image, cfg)
    assert np.array_equal(res["final"], color_image)


def test_pipeline_grayscale_color_correction_warning(gray_image):
    res = restore_image(gray_image, {"color": {"enabled": True}})
    assert any("grayscale" in w for w in res["warnings"])
    assert res["final"].ndim == 2


def test_pipeline_full_manual_mask_does_not_crash(gray_image):
    res = restore_image(gray_image, manual_mask=np.full_like(gray_image, 255))
    assert res["final"].shape == gray_image.shape and res["warnings"]


def test_pipeline_tiny_and_invalid_params():
    tiny = np.random.default_rng(0).integers(0, 255, (8, 8, 3), dtype=np.uint8)
    assert restore_image(tiny)["final"].shape == (8, 8, 3)
    res = restore_image(tiny, {"noise": {"method": "median", "params": {"ksize": 4}}})
    assert any("Noise removal skipped" in w for w in res["warnings"])


def test_config_roundtrip():
    cfg = RestorationConfig.from_dict({"inpainting": {"method": "ns", "radius": 5}, "unknown": 1})
    assert cfg.inpainting.method == "ns" and cfg.inpainting.radius == 5
    assert RestorationConfig.from_dict(cfg.to_dict()) == cfg


def test_degradation_analysis(color_image, gray_image):
    faded = (color_image.astype(float) * 0.4 + 80).astype(np.uint8)
    rep = analyze_degradation(faded)
    assert rep["suggestions"]["contrast"]["enabled"]
    assert any("contrast" in f.lower() for f in rep["findings"])
    assert not analyze_degradation(gray_image)["suggestions"]["color"]["enabled"]
