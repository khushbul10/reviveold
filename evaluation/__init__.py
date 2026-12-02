"""Evaluation package: quality metrics, synthetic dataset and experiments."""

from .metrics import (
    compute_quality_metrics,
    detection_metrics,
    mae,
    mse,
    psnr,
    ssim,
)

__all__ = ["compute_quality_metrics", "detection_metrics", "mae", "mse", "psnr", "ssim"]
