"""Tests for image-quality metrics, detection metrics and the synthetic dataset."""

import math

import numpy as np
import pytest

from evaluation.experiments import (
    add_bright_spots,
    add_dark_spots,
    add_gaussian_noise,
    add_random_scratches,
    add_salt_pepper,
    apply_degradation,
    combined_degradation,
    degrade_brightness,
    degrade_contrast,
    generate_dataset,
    to_markdown_table,
)
from evaluation.metrics import compute_quality_metrics, detection_metrics, format_metric, mae, mse, psnr, ssim


def test_identical_images(color_image):
    m = compute_quality_metrics(color_image, color_image)
    assert m["MSE"] == 0 and m["MAE"] == 0 and math.isinf(m["PSNR"]) and m["SSIM"] == pytest.approx(1.0)


def test_known_values():
    a = np.zeros((10, 10), np.uint8)
    b = np.full((10, 10), 10, np.uint8)
    assert mse(a, b) == 100 and mae(a, b) == 10
    assert psnr(a, b) == pytest.approx(10 * math.log10(255 ** 2 / 100))


def test_metrics_order_with_noise(gray_image):
    rng = np.random.default_rng(0)
    light = np.clip(gray_image + rng.normal(0, 5, gray_image.shape), 0, 255).astype(np.uint8)
    heavy = np.clip(gray_image + rng.normal(0, 25, gray_image.shape), 0, 255).astype(np.uint8)
    assert psnr(gray_image, light) > psnr(gray_image, heavy)
    assert ssim(gray_image, light) > ssim(gray_image, heavy)


def test_shape_mismatch_and_mixed_channels(color_image, gray_image):
    with pytest.raises(ValueError):
        mse(color_image, color_image[:10])
    assert np.isfinite(mse(color_image, gray_image))  # colour vs gray handled


def test_ssim_tiny_images():
    assert math.isnan(ssim(np.zeros((2, 2), np.uint8), np.zeros((2, 2), np.uint8)))
    assert np.isfinite(ssim(np.zeros((5, 5), np.uint8), np.ones((5, 5), np.uint8)))


def test_detection_metrics():
    gt = np.zeros((20, 20), np.uint8)
    gt[5:10, 5:10] = 255
    perfect = detection_metrics(gt, gt)
    assert perfect["precision"] == perfect["recall"] == perfect["f1"] == perfect["iou"] == 1.0
    half = gt.copy()
    half[5:10, 8:10] = 0
    m = detection_metrics(half, gt)
    assert m["precision"] == 1.0 and m["recall"] == pytest.approx(0.6)
    assert m["iou"] == pytest.approx(0.6)
    empty = detection_metrics(np.zeros_like(gt), gt)
    assert empty["recall"] == 0 and empty["f1"] == 0
    both_empty = detection_metrics(np.zeros_like(gt), np.zeros_like(gt))
    assert both_empty["f1"] == 1.0


def test_detection_tolerance():
    gt = np.zeros((20, 20), np.uint8)
    gt[10, 2:18] = 255
    shifted = np.zeros_like(gt)
    shifted[11, 2:18] = 255
    assert detection_metrics(shifted, gt, 0)["f1"] == 0
    assert detection_metrics(shifted, gt, 1)["f1"] == pytest.approx(1.0)


def test_format_metric():
    assert format_metric("PSNR", float("inf")).startswith("∞")
    assert format_metric("SSIM", float("nan")) == "n/a"
    assert format_metric("PSNR", 30.123) == "30.12 dB"


# ------------------------- synthetic degradations -------------------------- #
def test_degradations_reproducible(color_image):
    a, ma = add_random_scratches(color_image, 5, np.random.default_rng(3))
    b, mb = add_random_scratches(color_image, 5, np.random.default_rng(3))
    assert np.array_equal(a, b) and np.array_equal(ma, mb)
    assert ma.any() and set(np.unique(ma)) <= {0, 255}


def test_degradation_types(gray_image, color_image):
    rng = np.random.default_rng(0)
    for img in (gray_image, color_image):
        assert add_gaussian_noise(img, 10, rng).shape == img.shape
        sp, m = add_salt_pepper(img, 0.05, rng)
        assert 0.03 < (m > 0).mean() < 0.07
        for fn in (add_bright_spots, add_dark_spots):
            out, m = fn(img, 10, rng)
            assert m.any() and out.shape == img.shape
        assert degrade_contrast(img, 0.5).std() < img.std()
        assert degrade_brightness(img, -40).mean() < img.mean()
        out, m = combined_degradation(img, rng)
        assert out.shape == img.shape and m.shape == img.shape[:2]
    with pytest.raises(ValueError):
        apply_degradation(gray_image, "fire", rng)


def test_generate_dataset(tmp_path):
    manifest = generate_dataset(tmp_path, seed=1, kinds=("scratches", "contrast"))
    assert (tmp_path / "manifest.csv").exists()
    assert len(manifest) == 2 * 5
    assert (tmp_path / manifest.iloc[0]["damaged"]).exists()
    scratch_rows = manifest[manifest["degradation"] == "scratches"]
    assert all((tmp_path / p).exists() for p in scratch_rows["mask"])
    assert all(manifest[manifest["degradation"] == "contrast"]["mask"].fillna("") == "")


def test_markdown_table():
    import pandas as pd

    md = to_markdown_table(pd.DataFrame({"a": [1.23456], "b": ["x"]}))
    assert md.splitlines()[0] == "| a | b |" and "1.235" in md
