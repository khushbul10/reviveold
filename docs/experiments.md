# ReviveOld – Experimental Evaluation

All numbers below were **measured** by running

```bash
python -m evaluation.experiments --generate --run
```

(seed 2026). The full tables, including per-image raw CSVs, are in
`outputs/experiments/` (`results.md`, `*.csv`, `*.png`). Timings come from a
cloud Linux container (CPU only) on 300×451 to 512×640 images, so they are
indicative only.

## 1. Methodology

### 1.1 Dataset

* **Clean sources:** five public sample photographs shipped with
  scikit-image: `astronaut` (colour), `camera` (grayscale), `coffee`,
  `chelsea`, `rocket` (colour). Any PNG/JPEG placed in `dataset/test/` is
  added as an extra source.
* **Synthetic degradations** (`evaluation/experiments.py`):

| Type | Model | GT mask |
|---|---|---|
| Gaussian noise | *I + N(0, 15²)* | – |
| Salt-and-pepper | 3 % of pixels set to 0/255 | ✓ |
| Random scratches | 8 slightly wavy polylines, 1–3 px, bright (60 %) or dark; 80 % near-H/V (±8°), 20 % random angle | ✓ |
| Bright spots / dark spots | 40 irregular ellipses, radius 1–4 px | ✓ |
| Contrast degradation | *μ + 0.45 (I − μ)* | – |
| Brightness degradation | offset −50 followed by γ = 1.2 | – |
| Combined | contrast 0.65 + yellow cast + noise σ=6 + 6 scratches + 25 bright + 25 dark spots | ✓ |

* Every (image, degradation) pair uses an independent, reproducible stream
  `np.random.default_rng([seed, image_idx, degradation_idx])`.
* Output: `dataset/original/`, `dataset/damaged/`, `dataset/masks/`,
  `dataset/manifest.csv` (40 damaged images). These are not committed and can
  be regenerated at any time. The application does not need them.

### 1.2 Protocol

* Restored images are always compared with the **clean original**, never with
  the damaged input.
* Each experiment changes **one** stage. E3 uses the ground-truth mask
  (dilated by 1 px) to isolate inpainting quality from detection errors.
* Values are means over the five images.

### 1.3 Caveat on parameter tuning

The detector's default parameters (`min_contrast`, `texture_weight`,
`spot_threshold_scale`, `pre_blur`, `scratch_min_elongation`) were chosen with
small sweeps on **other** synthetic damage instances (seeds 0 and 99) of
the **same five source photos**. E5 uses seed 2026, so the damage is new but
the scenes are not. The detection scores are therefore somewhat optimistic for
unseen photographs. Real historical photos would need their own annotated
masks for a fair estimate.

## 2. Results

### E1 – Median vs Gaussian vs Bilateral

| Noise | Method | PSNR (dB) | SSIM | Time (s) |
|---|---|---|---|---|
| Gaussian σ=15 | none | 24.86 | 0.474 | – |
| | Median 3×3 | 28.49 | 0.704 | 0.001 |
| | Gaussian 5×5 | 29.05 | 0.774 | 0.001 |
| | **Bilateral d=9** | **31.50** | **0.823** | 0.006 |
| Salt & pepper 3 % | none | 20.11 | 0.511 | – |
| | **Median 3×3** | **31.14** | **0.904** | <0.001 |
| | Gaussian 5×5 | 27.32 | 0.691 | <0.001 |
| | Bilateral d=9 | 20.15 | 0.470 | 0.005 |

**Findings.** The bilateral filter is best for Gaussian grain because it
smooths without crossing edges. The median filter is clearly best for impulse
noise. The bilateral filter does almost nothing against impulse noise: an
outlier has no photometrically similar neighbours, so its range weight keeps
it in place. Chart: `e1_noise_psnr.png`.

### E2 – Histogram equalisation vs CLAHE

| Degradation | Method | PSNR | SSIM |
|---|---|---|---|
| Contrast (×0.45) | none | 18.06 | 0.773 |
| | Global HE | 16.65 | 0.766 |
| | CLAHE (2.0, 8×8) | 18.89 | 0.851 |
| | **Contrast stretching** | **23.02** | **0.929** |
| | Gamma 0.7 | 15.02 | 0.713 |
| Brightness (−50, γ1.2) | none | 13.14 | 0.547 |
| | Global HE | 15.55 | 0.626 |
| | CLAHE | 16.40 | 0.672 |
| | Contrast stretching | 17.81 | 0.676 |
| | **Gamma 0.7** | 17.53 | **0.738** |

**Findings.** CLAHE beats global HE on both degradations. Global HE forces a
flat histogram that the original photographs never had, and on the
contrast-faded set it is even worse than doing nothing. Fading here is a
linear compression, so linear contrast stretching inverts it almost exactly
and scores best. These metrics reward *fidelity to the original*, not
perceived pleasantness. CLAHE often *looks* better on real photographs with
uneven exposure, a case this synthetic test does not model. Chart:
`e2_contrast_ssim.png`.

### E3 – Telea vs Navier-Stokes (ground-truth masks, radius 3)

| Damage | Damaged PSNR | Telea PSNR | NS PSNR | Telea time | NS time |
|---|---|---|---|---|---|
| Scratches | 21.41 | **38.09** | 37.99 | 0.015 s | 0.012 s |
| Bright spots | 27.59 | 47.85 | **48.73** | 0.006 s | 0.004 s |
| Dark spots | 31.39 | 46.35 | **46.60** | 0.005 s | 0.004 s |

**Findings.** With a correct mask, both methods remove thin damage almost
perfectly (+16 to +20 dB). The differences between them are within 1 dB. E7
shows Telea degrades as the radius grows (38.1 dB at r=3 → 36.8 dB at r=15),
while Navier-Stokes is nearly radius-independent (≈37.9–38.0 dB). The radius
mostly affects run time (0.01 s → 0.2–0.27 s).

### E4 – Unsharp masking vs Laplacian sharpening (blur σ=1.5)

| Method | PSNR | SSIM |
|---|---|---|
| No sharpening | 28.05 | 0.834 |
| Unsharp a=1.0 | 29.22 | 0.863 |
| Unsharp a=2.0 | 29.62 | 0.872 |
| **Laplacian 0.5** | **29.64** | **0.874** |
| Laplacian 1.0 | 29.22 | 0.869 |

**Findings.** Both recover part of the lost detail (+1.2 to +1.6 dB).
Laplacian sharpening has a sweet spot. At strength 1.0 it begins to overshoot,
even with halo limiting.

### E5 – Automatic damage detection (default parameters)

| Damage | Precision | Recall | F1 | IoU | F1 (1 px tol.) |
|---|---|---|---|---|---|
| Scratches | 0.765 | 0.607 | 0.667 | 0.515 | 0.692 |
| Bright spots | 0.425 | 0.657 | 0.493 | 0.369 | 0.502 |
| Dark spots | 0.366 | 0.455 | 0.378 | 0.255 | 0.386 |
| Combined | 0.836 | 0.694 | 0.757 | 0.617 | 0.782 |

False-positive coverage on the *clean* photographs: 0.00 % (chelsea) to
0.73 % (rocket) of pixels; the mean is about 0.48 %.

**Findings.**

* Scratches are detected with good precision. Recall is limited by (a)
  oblique scratches (20 % of the synthetic set, while only H/V detection is
  enabled by default), (b) scratches whose intensity is close to the local
  background (a bright scratch on bright sky has no contrast to detect), and
  (c) scratches crossing cluttered regions.
* **Spots are the hardest case.** Precision is low because many natural
  details (catch-lights in eyes, stars on the flag, rivets, buttons) look
  exactly like dust at the pixel level. This is the main motivation for the
  manual eraser.
* The optional hysteresis threshold raised recall on a cluttered example
  but *lowered* scratch F1 on the tuning set (0.694 → 0.648 at ratio 0.6),
  because weak pixels connected scratches to clutter and the merged blobs
  failed the straightness test. It is therefore off by default.

### E6 – Complete pipeline vs individual operations (combined degradation)

| Variant | PSNR | SSIM | Time (s) |
|---|---|---|---|
| Damaged input | 17.68 | 0.625 | – |
| Denoise only (median 3) | 17.73 | 0.673 | 0.003 |
| Inpaint only (auto mask) | 19.92 | 0.654 | 0.074 |
| Contrast only (stretch) | 17.48 | 0.639 | 0.006 |
| Full pipeline + Gray World | 17.83 | 0.712 | 0.097 |
| **Full pipeline, no colour correction** | **19.52** | **0.736** | 0.084 |
| Full pipeline with CLAHE | 17.03 | 0.608 | 0.093 |
| Full pipeline with **ground-truth mask** | **22.62** | **0.762** | 0.029 |

**Findings.**

* No single operation fixes a multiply-degraded photo. The best full
  configuration improves SSIM from 0.625 to 0.736 and PSNR by +1.8 dB.
* **Gray World hurts fidelity** on these photos (17.8 vs 19.5 dB). Its
  assumption that the scene averages to grey is false for an orange spacesuit
  or a brown coffee cup, so it "corrects" real colours. White balance should
  only be enabled when a cast is clearly visible; the app leaves it off by
  default.
* With a perfect mask the same pipeline reaches 22.6 dB. **Detection quality,
  not inpainting, is the bottleneck**, which is why the manual mask editor
  matters.

### E7 – Effect of parameters

| Parameter sweep | Observation |
|---|---|
| Median kernel *k* on 3 % salt-and-pepper | 3 → 31.1 dB, 5 → 28.2, 7 → 26.7, 9 → 25.7. Use the smallest kernel that removes the noise; larger kernels erase detail. |
| CLAHE clip limit (faded images) | SSIM 0.849 (1.0), 0.851 (2.0), 0.821 (3.0), 0.784 (4.0), 0.714 (6.0). About 2 is a good default. |
| Inpainting radius (scratches) | Telea 37.5 / 38.1 / 37.9 / 37.4 / 36.8 dB for r = 1/3/5/9/15; NS stays at ≈37.7–38.0 dB. Run time grows with r. |
| Detector minimum contrast *c_min* | Precision 0.75 → 0.90 and recall 0.73 → 0.56 as *c_min* goes 10 → 40. F1 is flat (0.72–0.74) between 10 and 30 and drops at 40. |

Charts: `e7_median_ksize.png`, `e7_clahe_clip.png`,
`e7_inpaint_radius.png`, `e7_detection_min_contrast.png`.

## 3. Real historical photographs

For a real damaged photograph there is no clean original, so **MSE, MAE,
PSNR and SSIM cannot be computed**. Comparing the restored image with the
damaged input would only measure how much the image was changed. The
application therefore:

* hides reference-based metrics unless the user uploads a clean reference,
* shows no-reference indicators (noise σ, Laplacian-variance sharpness,
  contrast, dynamic range, colourfulness), explicitly labelled as
  descriptive rather than quality scores,
* offers a **synthetic self-test**: the current photo is treated as clean,
  damaged synthetically, restored, and measured,
* relies on **visual assessment**: the before/after slider, intermediate
  stages and histograms.

For a project report, a small **human evaluation** is recommended: show
several evaluators the original and restored versions (randomised order),
ask them to rate artefact removal, naturalness and detail preservation on a
1–5 scale, and report mean opinion scores. This was not carried out as part
of this implementation.
