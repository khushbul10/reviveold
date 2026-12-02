"""Stage 13 - The configurable restoration engine (FR-11).

``restore_image(image, config, manual_mask=None)`` is the central
controller. Execution order:

 1. preserve the original (never modified)
 2. prepare a working copy (uint8, alpha removed)
 3. noise removal                               [optional]
 4. automatic damage detection on the *working* (un-denoised) image -
    denoising first would erase the thin scratches we want to find
 5. combine automatic + manual masks: (M_auto OR M_add) AND NOT M_erase
 6. refine the mask (small components, open/close, dilation)
 7. inpainting of the denoised image             [optional]
 8. contrast enhancement                          [optional]
 9. colour correction (colour photos only)        [optional]
10. sharpening                                    [optional]
11. return every intermediate result + per-stage timings + warnings

Every stage can be disabled independently; a disabled stage passes its
input through unchanged so intermediate keys are always present.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, Optional, Union

import numpy as np

from .color_correction import correct_color
from .contrast_enhancement import enhance_contrast
from .damage_detection import DetectionConfig, detect_damage
from .inpainting import inpaint_image
from .mask_processing import MaskRefinementConfig, build_final_mask, empty_mask, mask_coverage, refine_mask
from .noise_removal import remove_noise
from .preprocessing import is_color, preprocess_image
from .sharpening import sharpen_image


@dataclass
class StageConfig:
    """Generic on/off + method + parameters for a processing stage."""

    enabled: bool = True
    method: str = "none"
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class InpaintingConfig:
    enabled: bool = True
    method: str = "telea"
    radius: float = 3.0


def _default_noise() -> StageConfig:
    return StageConfig(enabled=True, method="median", params={"ksize": 3})


def _default_contrast() -> StageConfig:
    return StageConfig(enabled=True, method="clahe", params={"clip_limit": 2.0, "tile_grid_size": 8})


def _default_color() -> StageConfig:
    return StageConfig(enabled=False, method="gray_world", params={"strength": 1.0})


def _default_sharpen() -> StageConfig:
    return StageConfig(enabled=True, method="unsharp_mask", params={"sigma": 1.5, "amount": 0.7, "threshold": 3.0})


@dataclass
class RestorationConfig:
    """Complete configuration of the restoration pipeline."""

    noise: StageConfig = field(default_factory=_default_noise)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    refinement: MaskRefinementConfig = field(default_factory=MaskRefinementConfig)
    inpainting: InpaintingConfig = field(default_factory=InpaintingConfig)
    contrast: StageConfig = field(default_factory=_default_contrast)
    color: StageConfig = field(default_factory=_default_color)
    sharpening: StageConfig = field(default_factory=_default_sharpen)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "RestorationConfig":
        """Build a config from a (possibly partial) nested dictionary."""
        cfg = cls()
        if not data:
            return cfg
        section_types = {
            "noise": StageConfig, "contrast": StageConfig, "color": StageConfig,
            "sharpening": StageConfig, "detection": DetectionConfig,
            "refinement": MaskRefinementConfig, "inpainting": InpaintingConfig,
        }
        for name, typ in section_types.items():
            if name not in data or data[name] is None:
                continue
            value = data[name]
            current = getattr(cfg, name)
            if isinstance(value, typ):
                setattr(cfg, name, value)
                continue
            allowed = {f.name for f in fields(typ)}
            merged = {**asdict(current), **{k: v for k, v in dict(value).items() if k in allowed}}
            setattr(cfg, name, typ(**merged))
        return cfg


def _coerce_config(config: Union[RestorationConfig, Dict[str, Any], None]) -> RestorationConfig:
    if config is None:
        return RestorationConfig()
    if isinstance(config, RestorationConfig):
        return config
    if isinstance(config, dict):
        return RestorationConfig.from_dict(config)
    raise TypeError("config must be a RestorationConfig, a dict or None.")


def restore_image(
    image: np.ndarray,
    config: Union[RestorationConfig, Dict[str, Any], None] = None,
    manual_mask: Optional[np.ndarray] = None,
    erase_mask: Optional[np.ndarray] = None,
    auto_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Run the full restoration pipeline.

    Parameters
    ----------
    image: original photograph (BGR or grayscale uint8). Not modified.
    config: :class:`RestorationConfig` or nested dict.
    manual_mask: user-painted damage (255 = damaged), any size - it is
        mapped to the image size with nearest-neighbour resizing.
    erase_mask: user-painted "not damage" region removed from the mask.
    auto_mask: optional precomputed automatic mask (skips re-detection,
        e.g. when the UI already ran the detector with the same settings).

    Returns
    -------
    dict with keys ``original, working, denoised, damage_mask_auto,
    damage_mask_combined, damage_mask, inpainted, enhanced, color_corrected,
    final, detection, timings, warnings, config, is_color``.
    """
    cfg = _coerce_config(config)
    timings: Dict[str, float] = {}
    warnings: list = []
    t_total = time.perf_counter()

    def timed(name, func, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            timings[name] = time.perf_counter() - t0

    # 1-2. Preserve original, build working copy.
    if image is None:
        raise ValueError("No image supplied to restore_image().")
    original = np.array(image, copy=True)
    working = timed("preprocessing", preprocess_image, original)
    shape = working.shape[:2]
    color = is_color(working)

    # 3. Noise removal.
    if cfg.noise.enabled and cfg.noise.method != "none":
        try:
            denoised = timed("noise_removal", remove_noise, working, cfg.noise.method, cfg.noise.params)
        except ValueError as exc:
            warnings.append(f"Noise removal skipped: {exc}")
            denoised = working.copy()
    else:
        denoised = working.copy()

    # 4. Automatic damage detection (on the working image, not the denoised one).
    detection = None
    if auto_mask is not None:
        m_auto = build_final_mask(auto_mask, shape=shape)
    elif cfg.detection.enabled:
        detection = timed("damage_detection", detect_damage, working, cfg.detection)
        m_auto = detection.mask
    else:
        m_auto = empty_mask(shape)

    # 5. Combine with manual corrections.
    combined = build_final_mask(m_auto, manual_mask, erase_mask, shape=shape)

    # 6. Refine.
    final_mask = timed("mask_refinement", refine_mask, combined, cfg.refinement)
    # Manual strokes are deliberate: refinement must neither delete painted
    # damage nor let dilation grow back into erased regions.
    if manual_mask is not None or erase_mask is not None:
        final_mask = build_final_mask(final_mask, manual_mask, erase_mask, shape=shape)

    # 7. Inpainting.
    inpaint_info: Dict[str, Any] = {"skipped": True}
    if cfg.inpainting.enabled:
        try:
            inpainted, inpaint_info = timed(
                "inpainting", inpaint_image, denoised, final_mask, cfg.inpainting.method, cfg.inpainting.radius
            )
            if inpaint_info.get("warning"):
                warnings.append(inpaint_info["warning"])
        except ValueError as exc:
            warnings.append(f"Inpainting skipped: {exc}")
            inpainted = denoised.copy()
    else:
        inpainted = denoised.copy()

    # 8. Contrast.
    if cfg.contrast.enabled and cfg.contrast.method != "none":
        try:
            enhanced = timed("contrast_enhancement", enhance_contrast, inpainted, cfg.contrast.method, cfg.contrast.params)
        except ValueError as exc:
            warnings.append(f"Contrast enhancement skipped: {exc}")
            enhanced = inpainted.copy()
    else:
        enhanced = inpainted.copy()

    # 9. Colour correction (only meaningful for colour photographs).
    if cfg.color.enabled and cfg.color.method != "none" and color:
        try:
            color_corrected = timed("color_correction", correct_color, enhanced, cfg.color.method, cfg.color.params)
        except ValueError as exc:
            warnings.append(f"Colour correction skipped: {exc}")
            color_corrected = enhanced.copy()
    else:
        if cfg.color.enabled and not color:
            warnings.append("Colour correction skipped: the photograph is grayscale.")
        color_corrected = enhanced.copy()

    # 10. Sharpening.
    if cfg.sharpening.enabled and cfg.sharpening.method != "none":
        try:
            final = timed("sharpening", sharpen_image, color_corrected, cfg.sharpening.method, cfg.sharpening.params)
        except ValueError as exc:
            warnings.append(f"Sharpening skipped: {exc}")
            final = color_corrected.copy()
    else:
        final = color_corrected.copy()

    timings["total"] = time.perf_counter() - t_total
    assert final.shape[:2] == original.shape[:2], "Resolution must be preserved."

    return {
        "original": original,
        "working": working,
        "denoised": denoised,
        "damage_mask_auto": m_auto,
        "damage_mask_combined": combined,
        "damage_mask": final_mask,
        "inpainted": inpainted,
        "enhanced": enhanced,
        "color_corrected": color_corrected,
        "final": final,
        "detection": detection,
        "inpaint_info": inpaint_info,
        "mask_coverage": mask_coverage(final_mask),
        "timings": timings,
        "warnings": warnings,
        "config": cfg.to_dict(),
        "is_color": color,
    }
