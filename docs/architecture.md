# ReviveOld – System Architecture

## 1. Design principles

| Principle | How it is implemented |
|---|---|
| Classical DIP only | OpenCV, NumPy, scikit-image (metrics only). No neural networks, no learned models, no external APIs. |
| Never modify the original | `original` is stored once in Streamlit session state. Every function copies its input (`preprocess_image` returns a contiguous copy); the pipeline asserts the output keeps the original resolution. |
| Separate representations | `original` → `working` (uint8, alpha removed) → stage outputs → `final`. All intermediate images are returned for inspection. |
| Configurable stages | Each stage has an `enabled` flag, a `method` and `params` (`RestorationConfig`). A disabled stage passes its input through unchanged. |
| One colour convention | BGR (OpenCV) inside the engine, 2-D arrays for grayscale photos, RGB only at display time (`utils.image_export.to_display_rgb`). |
| One mask convention | `uint8`, 2-D, same H×W as the image, 255 = damaged, 0 = intact (`mask_processing.validate_mask` enforces it and resizes with nearest-neighbour interpolation). |
| Robustness | Invalid parameters raise `ValueError` inside modules; the pipeline catches them per stage, skips that stage and records a warning so the app never crashes on unsuitable input. |

## 2. Processing stages

```
 ┌──────────────┐   ┌───────────────┐   ┌────────────────────┐
 │ 1 Acquisition│──▶│2 Preprocessing│──▶│3 Degradation       │──▶ suggested settings
 │ image_loader │   │ preprocessing │   │  analysis          │
 └──────────────┘   └──────┬────────┘   └────────────────────┘
                           │ working image
            ┌──────────────┴───────────────┐
            ▼                              ▼
 ┌────────────────────┐        ┌──────────────────────────┐
 │4 Noise removal     │        │5 Automatic damage        │
 │ median/gauss/bilat.│        │  detection (on working   │
 └─────────┬──────────┘        │  image, NOT denoised)    │
           │ denoised          └────────────┬─────────────┘
           │                                ▼  M_auto
           │                   ┌──────────────────────────┐
           │                   │6-7 Mask generation +     │◀── brush / eraser
           │                   │ manual correction        │    (Streamlit canvas)
           │                   │ (M_auto ∪ M_add) \ M_erase│
           │                   └────────────┬─────────────┘
           │                                ▼
           │                   ┌──────────────────────────┐
           │                   │8 Mask refinement          │
           │                   │ CCA, open/close, dilate   │
           │                   └────────────┬─────────────┘
           ▼                                ▼ M_final
 ┌─────────────────────────────────────────────────────────┐
 │9 Inpainting (Telea / Navier-Stokes) on denoised image    │
 └─────────────────────────────┬───────────────────────────┘
                               ▼
   10 Contrast (L* of LAB) → 11 Colour correction → 12 Sharpening (L*)
                               ▼
   13 Final image → 14 Evaluation (only with clean reference) → 15 Export PNG/JPEG
```

**Why detection runs on the un-denoised image:** a median filter removes
1–2 px scratches and specks. Detecting after denoising would hide exactly the
damage we want to find. The mask is then applied to the denoised image, and
the mask dilation covers any slight smearing caused by the filter.

## 3. Module responsibilities

| File | Responsibility | Main public functions |
|---|---|---|
| `utils/image_loader.py` | Upload validation, decoding (PIL), EXIF orientation, alpha compositing, 16-bit scaling, grayscale detection | `load_image_from_bytes`, `load_image_from_path`, `validate_extension` |
| `utils/image_export.py` | PNG/JPEG encoding at full resolution, RGB conversion for display | `encode_image`, `save_image`, `to_display_rgb` |
| `modules/preprocessing.py` | Working copies, colour spaces, normalisation, luminance-only processing | `preprocess_image`, `convert_to_grayscale`, `convert_to_lab`, `convert_to_hsv`, `normalize_image`, `get_image_dimensions`, `apply_on_luminance` |
| `modules/degradation_analysis.py` | No-reference condition indicators + rule-based suggestions | `analyze_degradation` |
| `modules/noise_removal.py` | Median, Gaussian, bilateral filters, noise estimate | `median_filter`, `gaussian_filter`, `bilateral_filter`, `estimate_noise_sigma` |
| `modules/damage_detection.py` | Top-hat/black-hat spots, directional scratch responses, adaptive thresholds, CCA | `detect_bright_spots`, `detect_dark_spots`, `detect_horizontal_scratches`, `detect_vertical_scratches`, `detect_damage` |
| `modules/mask_processing.py` | Validation, morphology, connected components, combination, refinement, overlays | `validate_mask`, `clean_mask`, `remove_small_components`, `dilate_mask`, `erode_mask`, `combine_masks`, `build_final_mask`, `refine_mask` |
| `modules/inpainting.py` | Telea and Navier-Stokes inpainting with safe handling of empty/full masks | `telea_inpainting`, `ns_inpainting`, `inpaint_image` |
| `modules/contrast_enhancement.py` | HE, CLAHE, gamma, contrast stretching on L* | `histogram_equalization`, `apply_clahe`, `gamma_correction`, `contrast_stretching` |
| `modules/color_correction.py` | Gray World and White Patch white balance | `gray_world_white_balance`, `white_patch_balance` |
| `modules/sharpening.py` | Unsharp masking and Laplacian sharpening with noise threshold and halo limiting | `unsharp_mask`, `laplacian_sharpening` |
| `modules/restoration_pipeline.py` | Central controller, configuration dataclasses | `restore_image`, `RestorationConfig` |
| `evaluation/metrics.py` | MSE, MAE, PSNR, SSIM; precision, recall, F1, IoU | `compute_quality_metrics`, `detection_metrics` |
| `evaluation/experiments.py` | Synthetic degradations, dataset generator, experiments E1–E7 | `generate_dataset`, `run_all_experiments` |
| `evaluation/plotting.py` | Consistent Matplotlib charts | `grouped_bar_chart`, `bar_chart`, `line_chart`, `histogram_figure` |
| `ui/state.py`, `ui/sidebar.py`, `ui/components.py` | Session state, sidebar controls, image grids, before/after slider, canvas ↔ mask conversion | – |
| `app.py` | Streamlit application (4 tabs) | – |

## 4. `restore_image` contract

```python
restore_image(image, config=None, manual_mask=None, erase_mask=None, auto_mask=None) -> dict
```

Returned keys: `original, working, denoised, damage_mask_auto,
damage_mask_combined, damage_mask, inpainted, enhanced, color_corrected,
final, detection, inpaint_info, mask_coverage, timings, warnings, config,
is_color`.

`config` may be a `RestorationConfig` or a partial nested `dict`; missing
keys keep their defaults (`RestorationConfig.from_dict`).

## 5. Streamlit application

* **Session state** keeps the uploaded original, the file hash, the optional
  reference, the manual add/erase masks (full resolution), the canvas version,
  the restoration results and a *signature* of the configuration that produced
  them. If settings change after a run, the app warns that the result is stale
  instead of silently re-running.
* **Caching:** `st.cache_data` caches damage detection and degradation analysis.
  The cache key is the photo's SHA-1 hash plus the detection parameters, not a
  hash of the pixel array, so cache lookups are cheap even for large images.
* **Mask editor:** `streamlit-drawable-canvas` (≥ 0.13, which needs Streamlit ≥ 1.53) shows a downscaled
  copy of the photo (longest side 760 px) with the automatic mask in amber.
  Red strokes add damage, blue strokes erase it. The canvas renders strokes
  in drawing order, so each pixel's visible colour already reflects the last
  stroke over it. Red-dominant and blue-dominant pixels become the add and
  erase masks, which are resized to the original resolution with
  nearest-neighbour interpolation.
* **Before/after slider:** a small self-contained HTML/JS component
  (`ui/components.comparison_slider`), so no extra dependency is needed.
* **Upload handling:** an upload is processed once per file hash, so reruns
  never reset the user's mask, and loading a demo photo is not overridden by
  a file still sitting in the uploader.
