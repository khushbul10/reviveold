"""Image acquisition: safe loading and validation of uploaded photographs.

All loaders return images in OpenCV convention:
    * colour images  -> ``uint8`` array of shape (H, W, 3) in **BGR** order
    * grayscale      -> ``uint8`` array of shape (H, W)

Alpha channels are composited onto a white background (old photographs have
no transparency, and a white matte is the least surprising choice).
16-bit images are rescaled to 8 bits. EXIF orientation is honoured so that
photographs taken with phones appear upright.
"""

from __future__ import annotations

import io
import os
from typing import Union

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

#: File extensions accepted by the application (FR-01).
ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png")

#: Maximum accepted file size in bytes (protects against huge uploads).
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024

#: Maximum accepted pixel count (about 80 megapixels).
MAX_PIXELS = 80_000_000

#: Smallest side length that the pipeline can process meaningfully.
MIN_SIDE = 8

#: Mean absolute channel difference below which an RGB image is treated as
#: grayscale content (e.g. a black-and-white scan saved as RGB).
GRAYSCALE_TOLERANCE = 2.0


class ImageLoadError(ValueError):
    """Raised when a file is not a valid, supported photograph."""


def validate_extension(filename: str) -> bool:
    """Return True if ``filename`` has an allowed photograph extension."""
    if not filename:
        return False
    return os.path.splitext(filename)[1].lower() in ALLOWED_EXTENSIONS


def _pil_to_numpy(img: Image.Image, keep_gray: bool = True) -> np.ndarray:
    """Convert a PIL image of any mode into an OpenCV-style uint8 array."""
    mode = img.mode

    # 16-bit / 32-bit integer grayscale -> scale to 8 bit.
    if mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(img, dtype=np.float64)
        max_val = 65535.0 if arr.max() > 255 else 255.0
        arr = np.clip(arr / max_val * 255.0, 0, 255).astype(np.uint8)
        return arr
    if mode == "F":
        arr = np.asarray(img, dtype=np.float64)
        lo, hi = float(arr.min()), float(arr.max())
        scale = (hi - lo) if hi > lo else 1.0
        return ((arr - lo) / scale * 255.0).astype(np.uint8)

    if mode in ("1", "L"):
        return np.asarray(img.convert("L"), dtype=np.uint8).copy()

    if mode in ("LA", "PA") or (mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        mode = "RGBA"

    if mode == "RGBA":
        # Composite on white: out = alpha * fg + (1 - alpha) * white
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img).convert("RGB")
    elif mode != "RGB":
        img = img.convert("RGB")

    rgb = np.asarray(img, dtype=np.uint8)
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])

    if keep_gray and is_grayscale_content(bgr):
        return np.ascontiguousarray(bgr[:, :, 0])
    return bgr


def is_grayscale_content(image: np.ndarray, tolerance: float = GRAYSCALE_TOLERANCE) -> bool:
    """Return True if a 3-channel image carries (almost) no colour information."""
    if image.ndim == 2:
        return True
    if image.ndim != 3 or image.shape[2] < 3:
        return False
    sample = image
    # Subsample very large images to keep this check cheap.
    step = max(1, int(np.sqrt(image.shape[0] * image.shape[1] / 250_000)))
    sample = image[::step, ::step, :3].astype(np.int16)
    diff_bg = np.abs(sample[:, :, 0] - sample[:, :, 1]).mean()
    diff_gr = np.abs(sample[:, :, 1] - sample[:, :, 2]).mean()
    return bool(diff_bg < tolerance and diff_gr < tolerance)


def load_image_from_bytes(
    data: bytes,
    filename: str = "upload.png",
    keep_gray: bool = True,
) -> np.ndarray:
    """Decode an uploaded file into an OpenCV image.

    Parameters
    ----------
    data:
        Raw file bytes.
    filename:
        Original file name, used for extension validation.
    keep_gray:
        If True, images whose colour channels are identical are returned as
        single-channel grayscale arrays so that colour operations are skipped.

    Raises
    ------
    ImageLoadError
        If the extension is unsupported, the file is empty, too large,
        corrupted, or not decodable as an image.
    """
    if not validate_extension(filename):
        raise ImageLoadError(
            f"Unsupported file type '{os.path.splitext(filename)[1] or filename}'. "
            f"Please upload one of: {', '.join(ALLOWED_EXTENSIONS)}."
        )
    if data is None or len(data) == 0:
        raise ImageLoadError("The uploaded file is empty.")
    if len(data) > MAX_FILE_SIZE_BYTES:
        raise ImageLoadError(
            f"File is too large ({len(data) / 1e6:.1f} MB). "
            f"Maximum is {MAX_FILE_SIZE_BYTES / 1e6:.0f} MB."
        )

    try:
        # First pass: integrity check (verify() invalidates the object).
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
        # Second pass: actual decode.
        with Image.open(io.BytesIO(data)) as img:
            if img.format not in ("JPEG", "PNG", "MPO"):
                raise ImageLoadError(
                    f"File content is {img.format}, not a JPEG or PNG image."
                )
            if img.width * img.height > MAX_PIXELS:
                raise ImageLoadError(
                    f"Image is too large ({img.width}x{img.height}). "
                    f"Maximum is {MAX_PIXELS / 1e6:.0f} megapixels."
                )
            img.load()
            img = ImageOps.exif_transpose(img)
            array = _pil_to_numpy(img, keep_gray=keep_gray)
    except ImageLoadError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageLoadError(
            f"The file could not be decoded as an image (it may be corrupted): {exc}"
        ) from exc

    if min(array.shape[:2]) < MIN_SIDE:
        raise ImageLoadError(
            f"Image is too small ({array.shape[1]}x{array.shape[0]}). "
            f"Minimum side length is {MIN_SIDE} pixels."
        )
    return array


def load_image_from_path(path: Union[str, os.PathLike], keep_gray: bool = True) -> np.ndarray:
    """Load a photograph from disk (same rules as :func:`load_image_from_bytes`)."""
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise ImageLoadError(f"File not found: {path}")
    with open(path, "rb") as fh:
        data = fh.read()
    return load_image_from_bytes(data, os.path.basename(path), keep_gray=keep_gray)


def load_mask_from_path(path: Union[str, os.PathLike]) -> np.ndarray:
    """Load a binary mask image as a single-channel uint8 array (0/255)."""
    img = load_image_from_path(path, keep_gray=True)
    if img.ndim == 3:
        img = img.max(axis=2)
    return np.where(img > 127, 255, 0).astype(np.uint8)
