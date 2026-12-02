"""Tests for the three noise filters and the noise estimator."""

import numpy as np
import pytest

from modules.noise_removal import (
    bilateral_filter,
    estimate_noise_sigma,
    gaussian_filter,
    median_filter,
    remove_noise,
)


@pytest.fixture
def noisy(gray_image):
    rng = np.random.default_rng(0)
    return np.clip(gray_image + rng.normal(0, 20, gray_image.shape), 0, 255).astype(np.uint8)


def _err(a, b):
    return float(np.mean((a.astype(float) - b.astype(float)) ** 2))


@pytest.mark.parametrize("fn", [
    lambda im: median_filter(im, 5),
    lambda im: gaussian_filter(im, 5, 1.2),
    lambda im: bilateral_filter(im, 9, 60, 9),
])
def test_filters_reduce_gaussian_noise(fn, gray_image, noisy):
    out = fn(noisy)
    assert out.shape == noisy.shape and out.dtype == np.uint8
    assert _err(out, gray_image) < _err(noisy, gray_image)


def test_median_removes_salt_and_pepper(gray_image):
    rng = np.random.default_rng(1)
    sp = gray_image.copy()
    m = rng.random(sp.shape)
    sp[m < 0.02] = 0
    sp[m > 0.98] = 255
    out = median_filter(sp, 3)
    assert _err(out, gray_image) < 0.2 * _err(sp, gray_image)


@pytest.mark.parametrize("fn", [median_filter, gaussian_filter, bilateral_filter])
def test_filters_on_color(fn, color_image):
    out = fn(color_image)
    assert out.shape == color_image.shape


def test_filters_do_not_modify_input(color_image):
    before = color_image.copy()
    median_filter(color_image, 5)
    gaussian_filter(color_image, 5)
    bilateral_filter(color_image)
    assert np.array_equal(before, color_image)


@pytest.mark.parametrize("bad", [0, 4, -3, 101, "x"])
def test_invalid_kernel_sizes(bad, gray_image):
    with pytest.raises(ValueError):
        median_filter(gray_image, bad)


def test_invalid_bilateral_and_sigma(gray_image):
    with pytest.raises(ValueError):
        bilateral_filter(gray_image, 0)
    with pytest.raises(ValueError):
        bilateral_filter(gray_image, 9, -1, 5)
    with pytest.raises(ValueError):
        gaussian_filter(gray_image, 5, -1.0)


def test_kernel_clamped_on_tiny_image():
    tiny = np.random.default_rng(0).integers(0, 255, (5, 5), dtype=np.uint8)
    assert median_filter(tiny, 15).shape == (5, 5)
    assert gaussian_filter(tiny, 15).shape == (5, 5)


def test_dispatcher(gray_image):
    assert np.array_equal(remove_noise(gray_image, "none"), gray_image)
    assert remove_noise(gray_image, "median", {"ksize": 3}).shape == gray_image.shape
    with pytest.raises(ValueError):
        remove_noise(gray_image, "wavelet")


def test_noise_estimator(gray_image, noisy):
    assert estimate_noise_sigma(gray_image) < 3.0
    assert 12.0 < estimate_noise_sigma(noisy) < 28.0
