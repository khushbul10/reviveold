"""Synthetic damage dataset and experimental evaluation (sections 9-10).

Usage
-----
    python -m evaluation.experiments --generate          # build dataset/
    python -m evaluation.experiments --run               # run E1-E7
    python -m evaluation.experiments --generate --run    # both

Clean source photographs are the public sample images that ship with
scikit-image (``astronaut``, ``camera``, ``coffee``, ``chelsea``,
``rocket``), so the dataset can be rebuilt anywhere without downloads.
Any extra PNG/JPEG files placed in ``dataset/test/`` are used as
additional clean sources.

Every damaged image keeps its clean reference (``dataset/original``) and,
where the degradation is localised, its ground-truth binary mask
(``dataset/masks``). All randomness uses ``numpy.random.default_rng``
with fixed seeds, so the dataset is reproducible.

Quality metrics always compare the restored image against the **clean
original**, never against the damaged input.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from evaluation.metrics import compute_quality_metrics, detection_metrics
from modules.contrast_enhancement import apply_clahe, contrast_stretching, gamma_correction, histogram_equalization
from modules.damage_detection import DetectionConfig, detect_damage
from modules.inpainting import ns_inpainting, telea_inpainting
from modules.mask_processing import dilate_mask
from modules.noise_removal import bilateral_filter, gaussian_filter, median_filter
from modules.restoration_pipeline import restore_image
from modules.sharpening import laplacian_sharpening, unsharp_mask

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "experiments"
DEFAULT_SEED = 2026

SAMPLE_IMAGES = ("astronaut", "camera", "coffee", "chelsea", "rocket")
DEGRADATION_TYPES = (
    "gaussian_noise", "salt_pepper", "scratches", "bright_spots",
    "dark_spots", "contrast", "brightness", "combined",
)


# --------------------------------------------------------------------------- #
# Source images
# --------------------------------------------------------------------------- #
def load_sample_images(names=SAMPLE_IMAGES, extra_dir: Optional[Path] = None) -> Dict[str, np.ndarray]:
    """Load clean scikit-image samples as BGR/gray uint8 (+ optional extras)."""
    from skimage import data

    images: Dict[str, np.ndarray] = {}
    for name in names:
        img = getattr(data, name)()
        if img.ndim == 3:
            img = cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2BGR)
        images[name] = np.ascontiguousarray(img.astype(np.uint8))
    if extra_dir and Path(extra_dir).is_dir():
        from utils.image_loader import ImageLoadError, load_image_from_path

        for p in sorted(Path(extra_dir).iterdir()):
            if p.suffix.lower() in (".png", ".jpg", ".jpeg"):
                try:
                    images[p.stem] = load_image_from_path(p)
                except ImageLoadError:
                    continue
    return images


# --------------------------------------------------------------------------- #
# Synthetic degradations
# --------------------------------------------------------------------------- #
def _value(img: np.ndarray, v: int):
    return (int(v),) * 3 if img.ndim == 3 else int(v)


def add_gaussian_noise(image: np.ndarray, sigma: float = 15.0, rng=None) -> np.ndarray:
    """Additive zero-mean Gaussian noise N(0, sigma^2) (film grain model)."""
    rng = rng or np.random.default_rng(DEFAULT_SEED)
    noise = rng.normal(0.0, sigma, image.shape)
    return np.clip(image.astype(np.float64) + noise, 0, 255).astype(np.uint8)


def add_salt_pepper(image: np.ndarray, amount: float = 0.02, rng=None) -> Tuple[np.ndarray, np.ndarray]:
    """Impulse noise: ``amount`` fraction of pixels set to 0 or 255."""
    rng = rng or np.random.default_rng(DEFAULT_SEED)
    out = image.copy()
    h, w = image.shape[:2]
    m = rng.random((h, w))
    pepper, salt = m < amount / 2, (m >= amount / 2) & (m < amount)
    out[pepper] = 0
    out[salt] = 255
    mask = np.where(pepper | salt, 255, 0).astype(np.uint8)
    return out, mask


def add_random_scratches(
    image: np.ndarray, count: int = 8, rng=None, max_width: int = 3, oblique_fraction: float = 0.2
) -> Tuple[np.ndarray, np.ndarray]:
    """Draw thin bright/dark, slightly wavy scratches; return (image, GT mask).

    Most scratches are near-vertical or near-horizontal (typical of film
    transport and print abrasion); ``oblique_fraction`` are at random angles.
    """
    rng = rng or np.random.default_rng(DEFAULT_SEED)
    out = image.copy()
    mask = np.zeros(image.shape[:2], np.uint8)
    h, w = mask.shape
    for _ in range(count):
        r = rng.random()
        length = rng.uniform(0.35, 0.9) * (h if r < 0.5 else w)
        if r < oblique_fraction:
            angle = rng.uniform(0, 180)
        elif r < 0.5 + oblique_fraction / 2:
            angle = 90 + rng.uniform(-8, 8)
        else:
            angle = rng.uniform(-8, 8)
        cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
        t = np.deg2rad(angle)
        n_pts = 12
        s = np.linspace(-length / 2, length / 2, n_pts)
        wobble = np.cumsum(rng.normal(0, 0.6, n_pts))
        xs = cx + s * np.cos(t) - wobble * np.sin(t)
        ys = cy - s * np.sin(t) - wobble * np.cos(t)
        pts = np.stack([xs, ys], axis=1).round().astype(np.int32).reshape(-1, 1, 2)
        width = int(rng.integers(1, max_width + 1))
        value = int(rng.integers(215, 256)) if rng.random() < 0.6 else int(rng.integers(0, 40))
        cv2.polylines(out, [pts], False, _value(image, value), width, lineType=cv2.LINE_8)
        cv2.polylines(mask, [pts], False, 255, width, lineType=cv2.LINE_8)
    return out, mask


def _add_spots(image, count, rng, bright: bool, radius_range=(1, 4)):
    rng = rng or np.random.default_rng(DEFAULT_SEED)
    out = image.copy()
    mask = np.zeros(image.shape[:2], np.uint8)
    h, w = mask.shape
    for _ in range(count):
        center = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        axes = (int(rng.integers(*radius_range, endpoint=True)), int(rng.integers(*radius_range, endpoint=True)))
        angle = float(rng.uniform(0, 180))
        value = int(rng.integers(225, 256)) if bright else int(rng.integers(0, 30))
        cv2.ellipse(out, center, axes, angle, 0, 360, _value(image, value), -1)
        cv2.ellipse(mask, center, axes, angle, 0, 360, 255, -1)
    return out, mask


def add_bright_spots(image: np.ndarray, count: int = 40, rng=None) -> Tuple[np.ndarray, np.ndarray]:
    """Small bright dust specks (irregular ellipses); returns (image, GT mask)."""
    return _add_spots(image, count, rng, bright=True)


def add_dark_spots(image: np.ndarray, count: int = 40, rng=None) -> Tuple[np.ndarray, np.ndarray]:
    """Small dark specks (mould/ink); returns (image, GT mask)."""
    return _add_spots(image, count, rng, bright=False)


def degrade_contrast(image: np.ndarray, factor: float = 0.5) -> np.ndarray:
    """Fading: compress intensities towards the mean, I' = mu + f (I - mu)."""
    f = image.astype(np.float64)
    mu = f.mean()
    return np.clip(mu + factor * (f - mu), 0, 255).astype(np.uint8)


def degrade_brightness(image: np.ndarray, delta: float = -45.0, gamma: float = 1.0) -> np.ndarray:
    """Under/over-exposure: additive offset followed by optional gamma."""
    f = np.clip(image.astype(np.float64) + delta, 0, 255) / 255.0
    return np.clip(255.0 * np.power(f, gamma), 0, 255).astype(np.uint8)


def add_color_cast(image: np.ndarray, strength: float = 0.25) -> np.ndarray:
    """Yellowing of aged prints: boost R/G, reduce B (no-op for grayscale)."""
    if image.ndim == 2:
        return image.copy()
    gains = np.array([1.0 - strength, 1.0 + 0.3 * strength, 1.0 + 0.5 * strength])  # B, G, R
    return np.clip(image.astype(np.float64) * gains, 0, 255).astype(np.uint8)


def combined_degradation(image: np.ndarray, rng=None) -> Tuple[np.ndarray, np.ndarray]:
    """Fading + colour cast + grain + scratches + dust (realistic old print)."""
    rng = rng or np.random.default_rng(DEFAULT_SEED)
    out = degrade_contrast(image, 0.65)
    out = add_color_cast(out, 0.2)
    out = add_gaussian_noise(out, 6.0, rng)
    out, m1 = add_random_scratches(out, 6, rng)
    out, m2 = add_bright_spots(out, 25, rng)
    out, m3 = add_dark_spots(out, 25, rng)
    return out, cv2.bitwise_or(cv2.bitwise_or(m1, m2), m3)


def apply_degradation(image: np.ndarray, kind: str, rng) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Apply one named degradation; returns (damaged, mask_or_None)."""
    if kind == "gaussian_noise":
        return add_gaussian_noise(image, 15.0, rng), None
    if kind == "salt_pepper":
        return add_salt_pepper(image, 0.03, rng)
    if kind == "scratches":
        return add_random_scratches(image, 8, rng)
    if kind == "bright_spots":
        return add_bright_spots(image, 40, rng)
    if kind == "dark_spots":
        return add_dark_spots(image, 40, rng)
    if kind == "contrast":
        return degrade_contrast(image, 0.45), None
    if kind == "brightness":
        return degrade_brightness(image, -50.0, 1.2), None
    if kind == "combined":
        return combined_degradation(image, rng)
    raise ValueError(f"Unknown degradation '{kind}'.")


# --------------------------------------------------------------------------- #
# Dataset generation
# --------------------------------------------------------------------------- #
def generate_dataset(out_dir: Path = DATASET_DIR, seed: int = DEFAULT_SEED, kinds=DEGRADATION_TYPES) -> pd.DataFrame:
    """Create dataset/original, dataset/damaged, dataset/masks + manifest.csv."""
    out_dir = Path(out_dir)
    for sub in ("original", "damaged", "masks"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    rows = []
    sources = load_sample_images(extra_dir=out_dir / "test")
    for img_idx, (name, clean) in enumerate(sources.items()):
        orig_path = out_dir / "original" / f"{name}.png"
        cv2.imwrite(str(orig_path), clean)
        for k_idx, kind in enumerate(kinds):
            # Independent, reproducible stream per (image, degradation).
            rng = np.random.default_rng([seed, img_idx, k_idx])
            damaged, mask = apply_degradation(clean, kind, rng)
            dmg_path = out_dir / "damaged" / f"{name}__{kind}.png"
            cv2.imwrite(str(dmg_path), damaged)
            mask_path = ""
            if mask is not None:
                mp = out_dir / "masks" / f"{name}__{kind}.png"
                cv2.imwrite(str(mp), mask)
                mask_path = str(mp.relative_to(out_dir))
            rows.append({
                "image": name, "degradation": kind,
                "original": str(orig_path.relative_to(out_dir)),
                "damaged": str(dmg_path.relative_to(out_dir)),
                "mask": mask_path,
            })
    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    return manifest


@dataclass
class Sample:
    image: str
    degradation: str
    clean: np.ndarray
    damaged: np.ndarray
    mask: Optional[np.ndarray]


def build_samples(seed: int = DEFAULT_SEED, kinds=DEGRADATION_TYPES) -> List[Sample]:
    """In-memory equivalent of the dataset (identical seeds, no disk I/O)."""
    samples = []
    for img_idx, (name, clean) in enumerate(load_sample_images().items()):
        for k_idx, kind in enumerate(DEGRADATION_TYPES):
            if kind not in kinds:
                continue
            rng = np.random.default_rng([seed, img_idx, k_idx])
            damaged, mask = apply_degradation(clean, kind, rng)
            samples.append(Sample(name, kind, clean, damaged, mask))
    return samples


# --------------------------------------------------------------------------- #
# Experiment helpers
# --------------------------------------------------------------------------- #
def _measure(func: Callable[[], np.ndarray]) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    out = func()
    return out, time.perf_counter() - t0


def _row(sample: Sample, method: str, restored: np.ndarray, seconds: float, **extra) -> Dict:
    m = compute_quality_metrics(sample.clean, restored)
    return {"image": sample.image, "degradation": sample.degradation, "method": method,
            **m, "time_s": seconds, **extra}


def _summary(df: pd.DataFrame, by: List[str]) -> pd.DataFrame:
    cols = [c for c in ("MSE", "MAE", "PSNR", "SSIM", "time_s", "precision", "recall", "f1", "iou") if c in df]
    return df.groupby(by, sort=False)[cols].mean().reset_index()


def to_markdown_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """Render a DataFrame as a GitHub Markdown table (no extra dependency)."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "inf" if np.isinf(v) else ("" if np.isnan(v) else format(float(v), floatfmt))
        return str(v)

    header = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *body])


def _save(df: pd.DataFrame, name: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False, float_format="%.4f")


def _save_fig(fig, name: str, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #
def experiment_e1_noise(samples: List[Sample]) -> pd.DataFrame:
    """E1: Median vs Gaussian vs Bilateral on Gaussian and impulse noise."""
    rows = []
    for s in samples:
        if s.degradation not in ("gaussian_noise", "salt_pepper"):
            continue
        rows.append(_row(s, "No filter", s.damaged, 0.0))
        for label, fn in (
            ("Median 3x3", lambda: median_filter(s.damaged, 3)),
            ("Gaussian 5x5", lambda: gaussian_filter(s.damaged, 5, 1.0)),
            ("Bilateral d=9", lambda: bilateral_filter(s.damaged, 9, 50, 7)),
        ):
            out, t = _measure(fn)
            rows.append(_row(s, label, out, t))
    return pd.DataFrame(rows)


def experiment_e2_contrast(samples: List[Sample]) -> pd.DataFrame:
    """E2: Histogram equalisation vs CLAHE (plus gamma / stretching) on fading."""
    rows = []
    for s in samples:
        if s.degradation not in ("contrast", "brightness"):
            continue
        rows.append(_row(s, "No enhancement", s.damaged, 0.0))
        for label, fn in (
            ("Global HE", lambda: histogram_equalization(s.damaged)),
            ("CLAHE (2.0, 8x8)", lambda: apply_clahe(s.damaged, 2.0, 8)),
            ("Contrast stretch", lambda: contrast_stretching(s.damaged, 0.5, 99.5)),
            ("Gamma 0.7", lambda: gamma_correction(s.damaged, 0.7)),
        ):
            out, t = _measure(fn)
            rows.append(_row(s, label, out, t))
    return pd.DataFrame(rows)


def experiment_e3_inpainting(samples: List[Sample]) -> pd.DataFrame:
    """E3: Telea vs Navier-Stokes using the ground-truth masks (dilated 1 px).

    Using the GT mask isolates inpainting quality from detection errors.
    """
    rows = []
    for s in samples:
        if s.degradation not in ("scratches", "bright_spots", "dark_spots") or s.mask is None:
            continue
        mask = dilate_mask(s.mask, 3)
        rows.append(_row(s, "Damaged input", s.damaged, 0.0))
        for label, fn in (("Telea", lambda: telea_inpainting(s.damaged, mask, 3)),
                          ("Navier-Stokes", lambda: ns_inpainting(s.damaged, mask, 3))):
            out, t = _measure(fn)
            rows.append(_row(s, label, out, t))
    return pd.DataFrame(rows)


def experiment_e4_sharpening(samples: List[Sample]) -> pd.DataFrame:
    """E4: Unsharp masking vs Laplacian sharpening on Gaussian-blurred images."""
    rows = []
    seen = set()
    for s in samples:
        if s.image in seen:
            continue
        seen.add(s.image)
        blurred = cv2.GaussianBlur(s.clean, (0, 0), 1.5)
        bs = Sample(s.image, "blur_sigma1.5", s.clean, blurred, None)
        rows.append(_row(bs, "No sharpening", blurred, 0.0))
        for label, fn in (
            ("Unsharp a=1.0", lambda: unsharp_mask(blurred, 1.5, 1.0, 0.0, 12)),
            ("Unsharp a=2.0", lambda: unsharp_mask(blurred, 1.5, 2.0, 0.0, 12)),
            ("Laplacian 0.5", lambda: laplacian_sharpening(blurred, 0.5, 0.8, 12)),
            ("Laplacian 1.0", lambda: laplacian_sharpening(blurred, 1.0, 0.8, 12)),
        ):
            out, t = _measure(fn)
            rows.append(_row(bs, label, out, t))
    return pd.DataFrame(rows)


def experiment_e5_detection(samples: List[Sample], config: Optional[DetectionConfig] = None) -> pd.DataFrame:
    """E5: automatic damage-detection accuracy against ground-truth masks.

    Reports strict pixel metrics and metrics with a 1-pixel tolerance, plus
    the false-positive coverage on the *clean* image (no damage at all).
    """
    config = config or DetectionConfig()
    rows = []
    clean_done = set()
    for s in samples:
        if s.degradation not in ("scratches", "bright_spots", "dark_spots", "combined") or s.mask is None:
            continue
        res, t = _measure(lambda: detect_damage(s.damaged, config).mask)
        strict = detection_metrics(res, s.mask, tolerance=0)
        tol = detection_metrics(res, s.mask, tolerance=1)
        rows.append({
            "image": s.image, "degradation": s.degradation,
            "precision": strict["precision"], "recall": strict["recall"], "f1": strict["f1"], "iou": strict["iou"],
            "precision_tol1": tol["precision"], "recall_tol1": tol["recall"], "f1_tol1": tol["f1"],
            "time_s": t,
        })
        if s.image not in clean_done:
            clean_done.add(s.image)
            fp = detect_damage(s.clean, config).mask
            rows.append({"image": s.image, "degradation": "clean (false positives)",
                         "fp_coverage_percent": 100.0 * np.count_nonzero(fp) / fp.size, "time_s": t})
    return pd.DataFrame(rows)


def experiment_e6_pipeline(samples: List[Sample]) -> pd.DataFrame:
    """E6: complete pipeline vs individual operations on combined degradation."""
    rows = []
    off = {"enabled": False}
    variants = {
        "Damaged input": None,
        "Denoise only": {"detection": off, "inpainting": off, "contrast": off, "sharpening": off},
        "Inpaint only (auto mask)": {"noise": off, "contrast": off, "sharpening": off},
        "Contrast only (stretch)": {"noise": off, "detection": off, "inpainting": off, "sharpening": off,
                                    "contrast": {"method": "contrast_stretching",
                                                 "params": {"low_percentile": 0.5, "high_percentile": 99.5}}},
        "Full pipeline (auto mask)": {"contrast": {"method": "contrast_stretching",
                                                   "params": {"low_percentile": 0.5, "high_percentile": 99.5}},
                                      "color": {"enabled": True, "method": "gray_world"},
                                      "sharpening": {"params": {"amount": 0.4}}},
        "Full pipeline, no colour correction": {"contrast": {"method": "contrast_stretching",
                                                             "params": {"low_percentile": 0.5, "high_percentile": 99.5}},
                                                "sharpening": {"params": {"amount": 0.4}}},
        "Full pipeline (CLAHE)": {"color": {"enabled": True, "method": "gray_world"},
                                  "sharpening": {"params": {"amount": 0.4}}},
    }
    for s in samples:
        if s.degradation != "combined":
            continue
        for label, cfg in variants.items():
            if cfg is None:
                rows.append(_row(s, label, s.damaged, 0.0))
                continue
            res, t = _measure(lambda: restore_image(s.damaged, cfg)["final"])
            rows.append(_row(s, label, res, t))
        # Oracle: same full pipeline but with the ground-truth mask.
        cfg = dict(variants["Full pipeline, no colour correction"])
        cfg["detection"] = off
        res, t = _measure(lambda: restore_image(s.damaged, cfg, manual_mask=s.mask)["final"])
        rows.append(_row(s, "Full pipeline (GT mask)", res, t))
    return pd.DataFrame(rows)


def experiment_e7_parameters(samples: List[Sample]) -> Dict[str, pd.DataFrame]:
    """E7: effect of key parameters (median k, CLAHE clip, inpaint radius, c_min)."""
    out: Dict[str, pd.DataFrame] = {}
    rows = []
    for s in samples:
        if s.degradation == "salt_pepper":
            for k in (3, 5, 7, 9):
                r, t = _measure(lambda: median_filter(s.damaged, k))
                rows.append(_row(s, "median", r, t, param=k))
    out["median_ksize"] = pd.DataFrame(rows)

    rows = []
    for s in samples:
        if s.degradation == "contrast":
            for clip in (1.0, 2.0, 3.0, 4.0, 6.0):
                r, t = _measure(lambda: apply_clahe(s.damaged, clip, 8))
                rows.append(_row(s, "clahe", r, t, param=clip))
    out["clahe_clip"] = pd.DataFrame(rows)

    rows = []
    for s in samples:
        if s.degradation == "scratches" and s.mask is not None:
            mask = dilate_mask(s.mask, 3)
            for rad in (1, 3, 5, 9, 15):
                for label, fn in (("Telea", telea_inpainting), ("Navier-Stokes", ns_inpainting)):
                    r, t = _measure(lambda: fn(s.damaged, mask, rad))
                    rows.append(_row(s, label, r, t, param=rad))
    out["inpaint_radius"] = pd.DataFrame(rows)

    rows = []
    for s in samples:
        if s.degradation in ("scratches", "combined") and s.mask is not None:
            for cmin in (10, 16, 22, 30, 40):
                cfg = DetectionConfig(min_contrast=float(cmin))
                m = detect_damage(s.damaged, cfg).mask
                d = detection_metrics(m, s.mask, tolerance=1)
                rows.append({"image": s.image, "degradation": s.degradation, "param": cmin,
                             "precision": d["precision"], "recall": d["recall"], "f1": d["f1"]})
    out["detection_min_contrast"] = pd.DataFrame(rows)
    return out


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def run_all_experiments(out_dir: Path = RESULTS_DIR, seed: int = DEFAULT_SEED) -> Dict[str, pd.DataFrame]:
    """Run E1-E7, save CSV tables, PNG charts and a Markdown summary."""
    from evaluation.plotting import grouped_bar_chart, line_chart

    out_dir = Path(out_dir)
    samples = build_samples(seed)
    results: Dict[str, pd.DataFrame] = {}
    md: List[str] = [
        "# ReviveOld - measured experiment results",
        "",
        f"Generated by `python -m evaluation.experiments --run` (seed {seed}).",
        f"Sources: scikit-image samples {', '.join(SAMPLE_IMAGES)}. "
        "All quality metrics compare against the clean original.",
        "",
    ]

    def section(title: str, df: pd.DataFrame, by: List[str], key: str, cols=None):
        summ = _summary(df, by)
        if cols:
            summ = summ[by + [c for c in cols if c in summ]]
        _save(df, f"{key}_raw", out_dir)
        _save(summ, key, out_dir)
        results[key] = summ
        md.extend([f"## {title}", "", to_markdown_table(summ), ""])
        return summ

    print("E1 noise removal ...")
    e1 = experiment_e1_noise(samples)
    section("E1 - Noise removal (mean over images)", e1, ["degradation", "method"], "e1_noise")
    _save_fig(grouped_bar_chart(_summary(e1, ["degradation", "method"]), "degradation", "method", "PSNR",
                                "E1 - Noise removal: PSNR vs clean reference", "PSNR (dB)"), "e1_noise_psnr", out_dir)

    print("E2 contrast ...")
    e2 = experiment_e2_contrast(samples)
    section("E2 - Contrast enhancement", e2, ["degradation", "method"], "e2_contrast")
    _save_fig(grouped_bar_chart(_summary(e2, ["degradation", "method"]), "degradation", "method", "SSIM",
                                "E2 - Contrast enhancement: SSIM vs clean reference", "SSIM", "{:.3f}"),
              "e2_contrast_ssim", out_dir)

    print("E3 inpainting ...")
    e3 = experiment_e3_inpainting(samples)
    section("E3 - Inpainting with ground-truth masks", e3, ["degradation", "method"], "e3_inpainting")
    _save_fig(grouped_bar_chart(_summary(e3, ["degradation", "method"]), "degradation", "method", "PSNR",
                                "E3 - Telea vs Navier-Stokes: PSNR", "PSNR (dB)"), "e3_inpainting_psnr", out_dir)

    print("E4 sharpening ...")
    e4 = experiment_e4_sharpening(samples)
    section("E4 - Sharpening of Gaussian-blurred images (sigma 1.5)", e4, ["method"], "e4_sharpening")
    s4 = _summary(e4, ["degradation", "method"])
    _save_fig(grouped_bar_chart(s4, "degradation", "method", "SSIM",
                                "E4 - Sharpening: SSIM vs sharp original", "SSIM", "{:.3f}"), "e4_sharpening_ssim", out_dir)

    print("E5 detection ...")
    e5 = experiment_e5_detection(samples)
    _save(e5, "e5_detection_raw", out_dir)
    det = e5[e5["degradation"] != "clean (false positives)"]
    det_sum = det.groupby("degradation", sort=False)[
        ["precision", "recall", "f1", "iou", "precision_tol1", "recall_tol1", "f1_tol1", "time_s"]].mean().reset_index()
    fp_sum = e5[e5["degradation"] == "clean (false positives)"][["image", "fp_coverage_percent"]]
    _save(det_sum, "e5_detection", out_dir)
    _save(fp_sum, "e5_false_positives", out_dir)
    results["e5_detection"] = det_sum
    results["e5_false_positives"] = fp_sum
    md.extend(["## E5 - Automatic damage detection (default parameters)", "",
               to_markdown_table(det_sum), "",
               "False-positive coverage on clean (undamaged) images:", "",
               to_markdown_table(fp_sum), ""])
    long = det_sum.melt(id_vars="degradation", value_vars=["precision_tol1", "recall_tol1", "f1_tol1"],
                        var_name="metric", value_name="value")
    long["metric"] = long["metric"].str.replace("_tol1", "", regex=False)
    _save_fig(grouped_bar_chart(long, "degradation", "metric", "value",
                                "E5 - Detection accuracy (1 px tolerance)", "Score", "{:.2f}"), "e5_detection", out_dir)

    print("E6 pipeline ...")
    e6 = experiment_e6_pipeline(samples)
    s6 = section("E6 - Complete pipeline vs individual operations (combined degradation)", e6, ["method"], "e6_pipeline")
    s6c = s6.copy()
    s6c["set"] = "combined"
    _save_fig(grouped_bar_chart(s6c, "method", "set", "PSNR", "E6 - Pipeline variants: PSNR vs clean reference",
                                "PSNR (dB)", figsize=(10, 4.2)), "e6_pipeline_psnr", out_dir)

    print("E7 parameters ...")
    e7 = experiment_e7_parameters(samples)
    for key, df in e7.items():
        if df.empty:
            continue
        group = ["method", "param"] if "method" in df else ["param"]
        section(f"E7 - Parameter sweep: {key}", df, group, f"e7_{key}")
    _save_fig(line_chart(e7["median_ksize"], "param", "PSNR", None, "E7 - Median kernel size (salt & pepper 3%)",
                         "PSNR (dB)", "kernel size k"), "e7_median_ksize", out_dir)
    _save_fig(line_chart(e7["clahe_clip"], "param", "SSIM", None, "E7 - CLAHE clip limit (faded images)",
                         "SSIM", "clip limit"), "e7_clahe_clip", out_dir)
    _save_fig(line_chart(e7["inpaint_radius"], "param", "PSNR", "method", "E7 - Inpainting radius (scratches)",
                         "PSNR (dB)", "radius (px)"), "e7_inpaint_radius", out_dir)
    dm = e7["detection_min_contrast"].melt(id_vars=["param"], value_vars=["precision", "recall", "f1"],
                                           var_name="metric", value_name="value")
    _save_fig(line_chart(dm, "param", "value", "metric", "E7 - Detector minimum contrast c_min",
                         "Score (1 px tolerance)", "c_min (grey levels)"), "e7_detection_min_contrast", out_dir)

    (out_dir / "results.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Results written to {out_dir}")
    return results


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="ReviveOld synthetic dataset and experiments")
    parser.add_argument("--generate", action="store_true", help="generate the synthetic dataset in dataset/")
    parser.add_argument("--run", action="store_true", help="run experiments E1-E7")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    if not (args.generate or args.run):
        parser.print_help()
        return
    if args.generate:
        manifest = generate_dataset(DATASET_DIR, args.seed)
        print(f"Generated {len(manifest)} damaged images in {DATASET_DIR}")
    if args.run:
        run_all_experiments(args.out, args.seed)


if __name__ == "__main__":
    main()
