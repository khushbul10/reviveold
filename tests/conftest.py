"""Shared pytest fixtures for ReviveOld."""

import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _smooth_scene(h=128, w=160, seed=0):
    """Smooth synthetic 'photo': gradients + soft blobs (no thin lines)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 90 + 60 * np.sin(x / 37.0) * np.cos(y / 29.0) + 0.3 * x
    blobs = np.zeros_like(base)
    for _ in range(4):
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(15, 35)
        blobs += 40 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * r * r))
    return np.clip(base + blobs, 0, 255).astype(np.uint8)


@pytest.fixture
def gray_image():
    return _smooth_scene()


@pytest.fixture
def color_image():
    g = _smooth_scene()
    b = np.clip(g.astype(np.int16) - 20, 0, 255).astype(np.uint8)
    r = np.clip(g.astype(np.int16) + 25, 0, 255).astype(np.uint8)
    return cv2.merge([b, g, r])


@pytest.fixture
def scratched_gray(gray_image):
    """Gray image with one bright vertical and one dark horizontal scratch + GT mask."""
    img = gray_image.copy()
    mask = np.zeros_like(img)
    cv2.line(img, (60, 10), (62, 118), 250, 2)
    cv2.line(mask, (60, 10), (62, 118), 255, 2)
    cv2.line(img, (10, 90), (150, 92), 10, 2)
    cv2.line(mask, (10, 90), (150, 92), 255, 2)
    return img, mask


@pytest.fixture
def spotted_gray(gray_image):
    img = gray_image.copy()
    mask = np.zeros_like(img)
    for (cx, cy), v in zip([(30, 30), (100, 40), (130, 100), (40, 110)], [255, 0, 255, 0]):
        cv2.circle(img, (cx, cy), 2, int(v), -1)
        cv2.circle(mask, (cx, cy), 2, 255, -1)
    return img, mask
