"""Stage 14 - Image-quality and damage-detection metrics (FR-14).

Reference-based quality metrics (need a *clean* reference R and a test T,
both H×W[×C], 8-bit, N values in total):

* MSE  = (1/N) Σ (R − T)²
* MAE  = (1/N) Σ |R − T|
* PSNR = 10 · log10(MAX² / MSE)  dB, MAX = 255   (∞ when MSE = 0)
* SSIM (Wang et al. 2004) = mean over windows of
      ((2 μ_x μ_y + C1)(2 σ_xy + C2)) / ((μ_x² + μ_y² + C1)(σ_x² + σ_y² + C2))
  with C1 = (0.01·255)², C2 = (0.03·255)²; computed by scikit-image with
  Gaussian weighting, per channel for colour images.

These metrics are only meaningful when the reference is the *clean
original* of the same scene. Real historical photographs have no such
reference; for them only no-reference indicators and visual assessment
are valid.

Detection metrics (binary masks, positive = damaged):

* Precision = TP / (TP + FP)
* Recall    = TP / (TP + FN)
* F1        = 2 P R / (P + R)
* IoU       = TP / (TP + FP + FN)

An optional pixel ``tolerance`` counts a detection as correct if it lies
within ``tolerance`` pixels of a ground-truth pixel (and vice versa),
which is fairer for thin 1–2 px scratches.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity


def _check_pair(reference: np.ndarray, test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if reference is None or test is None:
        raise ValueError("Both reference and test images are required.")
    if reference.shape[:2] != test.shape[:2]:
        raise ValueError(
            f"Image dimensions differ: reference {reference.shape[:2]} vs test {test.shape[:2]}."
        )
    # Bring grayscale vs colour to a common representation.
    if reference.ndim != test.ndim:
        if reference.ndim == 3:
            reference = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        else:
            test = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY)
    return reference.astype(np.float64), test.astype(np.float64)


def mse(reference: np.ndarray, test: np.ndarray) -> float:
    """Mean squared error."""
    r, t = _check_pair(reference, test)
    return float(np.mean((r - t) ** 2))


def mae(reference: np.ndarray, test: np.ndarray) -> float:
    """Mean absolute error."""
    r, t = _check_pair(reference, test)
    return float(np.mean(np.abs(r - t)))


def psnr(reference: np.ndarray, test: np.ndarray, data_range: float = 255.0) -> float:
    """Peak signal-to-noise ratio in dB (``inf`` for identical images)."""
    err = mse(reference, test)
    if err == 0:
        return float("inf")
    return float(10.0 * math.log10((data_range ** 2) / err))


def ssim(reference: np.ndarray, test: np.ndarray, data_range: float = 255.0) -> float:
    """Structural similarity index in [-1, 1] (1 = identical structure).

    Returns ``nan`` for images smaller than 7×7 pixels (SSIM undefined).
    """
    r, t = _check_pair(reference, test)
    min_side = min(r.shape[:2])
    if min_side < 7:
        win = min_side if min_side % 2 == 1 else min_side - 1
        if win < 3:
            return float("nan")
    else:
        win = 7
    kwargs = dict(data_range=data_range, win_size=win)
    if r.ndim == 3:
        kwargs["channel_axis"] = 2
    return float(structural_similarity(r, t, **kwargs))


def compute_quality_metrics(reference: np.ndarray, test: np.ndarray) -> Dict[str, float]:
    """MSE, MAE, PSNR and SSIM of ``test`` against a clean ``reference``."""
    return {
        "MSE": mse(reference, test),
        "MAE": mae(reference, test),
        "PSNR": psnr(reference, test),
        "SSIM": ssim(reference, test),
    }


def match_reference_size(reference: np.ndarray, target_shape) -> np.ndarray:
    """Resize a reference to ``target_shape`` (H, W) with area interpolation."""
    h, w = int(target_shape[0]), int(target_shape[1])
    if reference.shape[:2] == (h, w):
        return reference
    return cv2.resize(reference, (w, h), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------- #
# Detection metrics
# --------------------------------------------------------------------------- #
def _binary(mask: np.ndarray) -> np.ndarray:
    if mask is None:
        raise ValueError("Mask is None.")
    if mask.ndim == 3:
        mask = mask.max(axis=2)
    return mask > 0


def detection_metrics(
    predicted: np.ndarray,
    ground_truth: np.ndarray,
    tolerance: int = 0,
) -> Dict[str, float]:
    """Precision, recall, F1 and IoU of a predicted damage mask.

    With ``tolerance`` > 0, a predicted pixel is a true positive if a ground
    truth pixel lies within ``tolerance`` px, and a ground-truth pixel is
    recalled if a prediction lies within ``tolerance`` px.
    Conventions for empty masks: if both are empty all scores are 1.
    """
    pred = _binary(predicted)
    gt = _binary(ground_truth)
    if pred.shape != gt.shape:
        raise ValueError(f"Mask shapes differ: {pred.shape} vs {gt.shape}.")

    if not pred.any() and not gt.any():
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "iou": 1.0, "tp": 0, "fp": 0, "fn": 0}

    if tolerance > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tolerance + 1,) * 2)
        gt_d = cv2.dilate(gt.astype(np.uint8), k) > 0
        pred_d = cv2.dilate(pred.astype(np.uint8), k) > 0
        tp_p = int(np.count_nonzero(pred & gt_d))   # precision side
        fp = int(np.count_nonzero(pred & ~gt_d))
        tp_r = int(np.count_nonzero(gt & pred_d))   # recall side
        fn = int(np.count_nonzero(gt & ~pred_d))
    else:
        tp_p = tp_r = int(np.count_nonzero(pred & gt))
        fp = int(np.count_nonzero(pred & ~gt))
        fn = int(np.count_nonzero(~pred & gt))

    precision = tp_p / (tp_p + fp) if (tp_p + fp) else 0.0
    recall = tp_r / (tp_r + fn) if (tp_r + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    # IoU uses the strict / tolerance-matched counts symmetrically.
    tp = min(tp_p, tp_r) if tolerance > 0 else tp_p
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou, "tp": tp, "fp": fp, "fn": fn}


def format_metric(name: str, value: Optional[float]) -> str:
    """Pretty-print a metric value for the UI."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    if isinstance(value, float) and math.isinf(value):
        return "∞ (identical)"
    if name == "PSNR":
        return f"{value:.2f} dB"
    if name == "SSIM":
        return f"{value:.4f}"
    if name in ("MSE", "MAE"):
        return f"{value:.2f}"
    return f"{value:.3f}"


METRIC_EXPLANATIONS = {
    "MSE": "Mean Squared Error - average squared pixel difference to the clean reference. Lower is better; 0 = identical.",
    "MAE": "Mean Absolute Error - average absolute pixel difference (grey levels). Lower is better and less sensitive to outliers than MSE.",
    "PSNR": "Peak Signal-to-Noise Ratio = 10·log10(255²/MSE) in dB. Higher is better; >30 dB is usually good, >40 dB nearly indistinguishable.",
    "SSIM": "Structural Similarity - compares local luminance, contrast and structure. Range −1..1; closer to 1 means more similar structure. Correlates better with perception than PSNR.",
    "Time": "Wall-clock processing time of the restoration pipeline (seconds).",
}
