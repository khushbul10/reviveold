"""Tests for image loading (utils) and preprocessing / colour-space helpers."""

import io

import cv2
import numpy as np
import pytest
from PIL import Image

from modules.preprocessing import (
    apply_on_luminance,
    convert_to_grayscale,
    convert_to_hsv,
    convert_to_lab,
    get_image_dimensions,
    is_color,
    normalize_image,
    preprocess_image,
    resize_to_fit,
)
from utils.image_export import build_download_name, encode_image, to_display_rgb
from utils.image_loader import ImageLoadError, load_image_from_bytes, validate_extension


def _png_bytes(arr, mode=None):
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


# ----------------------------- loading ------------------------------------ #
def test_validate_extension():
    assert validate_extension("a.JPG") and validate_extension("b.jpeg") and validate_extension("c.png")
    assert not validate_extension("d.gif") and not validate_extension("") and not validate_extension("noext")


def test_load_color_png_returns_bgr():
    rgb = np.zeros((20, 30, 3), np.uint8)
    rgb[:, :, 0] = 200  # red in RGB
    img = load_image_from_bytes(_png_bytes(rgb), "x.png")
    assert img.shape == (20, 30, 3)
    assert img[0, 0, 2] == 200 and img[0, 0, 0] == 0  # red ends up in BGR channel 2


def test_load_grayscale_png_stays_2d():
    gray = np.tile(np.arange(30, dtype=np.uint8), (20, 1))
    img = load_image_from_bytes(_png_bytes(gray), "g.png")
    assert img.ndim == 2 and img.shape == (20, 30)


def test_rgb_with_equal_channels_is_treated_as_gray():
    gray = np.random.default_rng(0).integers(0, 255, (16, 16), dtype=np.uint8)
    rgb = np.dstack([gray] * 3)
    assert load_image_from_bytes(_png_bytes(rgb), "g.png").ndim == 2


def test_alpha_is_composited_on_white():
    rgba = np.zeros((10, 10, 4), np.uint8)  # fully transparent black
    img = load_image_from_bytes(_png_bytes(rgba, "RGBA"), "a.png")
    assert img.min() == 255


def test_jpeg_loading_preserves_dimensions():
    rgb = np.random.default_rng(1).integers(0, 255, (37, 53, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG")
    img = load_image_from_bytes(buf.getvalue(), "p.jpg")
    assert img.shape[:2] == (37, 53)


@pytest.mark.parametrize("data,name", [
    (b"", "empty.png"),
    (b"\x89PNG\r\n\x1a\nnot really", "corrupt.png"),
    (b"GIF89a....", "bad.gif"),
    (b"hello world", "text.jpg"),
])
def test_invalid_files_raise(data, name):
    with pytest.raises(ImageLoadError):
        load_image_from_bytes(data, name)


def test_too_small_image_rejected():
    with pytest.raises(ImageLoadError):
        load_image_from_bytes(_png_bytes(np.zeros((4, 4), np.uint8)), "tiny.png")


# --------------------------- preprocessing -------------------------------- #
def test_preprocess_returns_copy(color_image):
    work = preprocess_image(color_image)
    work[0, 0] = 0
    assert not np.shares_memory(work, color_image)
    assert color_image[0, 0].any()


def test_preprocess_handles_float_and_bgra():
    f = np.full((8, 8, 3), 0.5, np.float32)
    assert preprocess_image(f).dtype == np.uint8 and preprocess_image(f).max() == 128
    bgra = np.zeros((8, 8, 4), np.uint8)
    assert preprocess_image(bgra).shape == (8, 8, 3)


def test_grayscale_conversion(color_image, gray_image):
    g = convert_to_grayscale(color_image)
    assert g.ndim == 2 and g.shape == color_image.shape[:2]
    assert np.array_equal(convert_to_grayscale(gray_image), gray_image)


def test_lab_and_hsv_for_gray_and_color(color_image, gray_image):
    for img in (color_image, gray_image):
        assert convert_to_lab(img).shape == img.shape[:2] + (3,)
        assert convert_to_hsv(img).shape == img.shape[:2] + (3,)
    lab = convert_to_lab(np.full((4, 4), 128, np.uint8))
    assert abs(int(lab[0, 0, 1]) - 128) <= 1 and abs(int(lab[0, 0, 2]) - 128) <= 1  # neutral


def test_normalize_image(gray_image):
    f = normalize_image(gray_image, "float")
    assert f.dtype == np.float32 and 0 <= f.min() and f.max() <= 1
    mm = normalize_image(gray_image, "minmax")
    assert mm.min() == 0 and mm.max() == 255
    with pytest.raises(ValueError):
        normalize_image(gray_image, "bogus")


def test_dimensions(color_image, gray_image):
    assert get_image_dimensions(color_image) == {"height": 128, "width": 160, "channels": 3}
    assert get_image_dimensions(gray_image)["channels"] == 1
    with pytest.raises(ValueError):
        get_image_dimensions(np.zeros(5))


def test_apply_on_luminance_preserves_chroma(color_image):
    out = apply_on_luminance(color_image, lambda l: l)  # identity
    assert np.abs(out.astype(int) - color_image.astype(int)).max() <= 3


def test_resize_to_fit():
    img = np.zeros((1000, 500, 3), np.uint8)
    small, scale = resize_to_fit(img, 200)
    assert max(small.shape[:2]) == 200 and scale == pytest.approx(0.2)
    same, s1 = resize_to_fit(img, 2000)
    assert same.shape == img.shape and s1 == 1.0


def test_large_image_preprocessing():
    big = np.zeros((3000, 4000, 3), np.uint8)
    assert preprocess_image(big).shape == big.shape and is_color(big)


# ------------------------------ export ------------------------------------ #
def test_encode_png_roundtrip(color_image):
    data = encode_image(color_image, "PNG")
    back = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(back, color_image)


def test_encode_jpeg_and_names(gray_image):
    data = encode_image(gray_image, "JPEG", 90)
    assert data[:2] == b"\xff\xd8"
    assert build_download_name("dir/grandpa.png", "restored", "JPEG") == "grandpa_restored.jpg"
    assert to_display_rgb(gray_image).shape == gray_image.shape + (3,)
    with pytest.raises(ValueError):
        encode_image(gray_image, "BMP")
