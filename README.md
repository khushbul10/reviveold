# ReviveOld

**Automated Old Photograph Restoration System Using Classical Digital Image Processing Techniques**

ReviveOld is an interactive Streamlit application that restores old, scratched,
dusty, noisy, faded and colour-cast photographs using **only classical digital
image processing**: filtering, mathematical morphology, thresholding,
connected-component analysis, histogram processing, white balance, PDE and
fast-marching inpainting, and sharpening. It uses no deep learning, no
machine-learning models and no external AI services.

---

## 1. Overview

Upload a photograph and ReviveOld will:

1. analyse its condition (noise, contrast, colour cast, sharpness),
2. detect scratches and dust automatically with morphological operators,
3. let you correct the damage mask with a brush and an eraser,
4. repair the damage with Telea or Navier-Stokes inpainting,
5. enhance contrast, correct colour and sharpen details,
6. compare before/after, evaluate quality when a clean reference exists, and
   export PNG/JPEG at the original resolution.

## 2. Problem statement

Old photographs deteriorate through physical damage, ageing and poor storage:
dust and spots, scratches and thin lines, small tears, film grain, low
contrast, faded colours, yellow or red casts, uneven brightness and soft
detail. ReviveOld provides an automated *and* user-adjustable pipeline that
addresses each of these problems with a dedicated classical algorithm, and
lets the user fix what the automatic detector gets wrong.

## 3. Objectives

* Implement a complete, modular, configurable classical restoration pipeline.
* Detect damage automatically without a single fixed threshold, while
  limiting false positives on faces, hair and clothing.
* Allow manual mask correction.
* Evaluate every algorithm quantitatively on a reproducible synthetic dataset,
  and report the limitations honestly.

## 4. Key features

| Feature | Details |
|---|---|
| Upload & validation | JPG/JPEG/PNG; corrupted, empty, oversized or tiny files are rejected with a clear message; EXIF orientation, alpha and 16-bit handled; grayscale kept as grayscale |
| Degradation analysis | Brightness, dynamic range, noise σ (Immerkær), impulse ratio, sharpness, colour cast, saturation, unevenness, plus **one-click suggested settings** |
| Noise removal | Median, Gaussian, bilateral (configurable) |
| Automatic damage detection | White top-hat, black-hat, directional line-element scratch detectors (H/V/diagonal), texture-aware local adaptive / σ / Otsu thresholds, connected-component shape analysis, edge protection |
| Mask processing | Small-component removal, opening, closing, dilation (expansion), combination |
| Manual mask editor | Brush to add damage, eraser to remove false detections, adjustable size; full-resolution mapping |
| Inpainting | Telea (FMM) and Navier-Stokes, adjustable radius; safe for empty and full masks |
| Contrast | Global HE, CLAHE, gamma (manual/auto), percentile stretching, all on L* of LAB |
| Colour | Gray World, White Patch, adjustable strength; grayscale photos untouched |
| Sharpening | Unsharp masking (noise threshold) and Laplacian, with halo limiting |
| Comparison | Interactive before/after slider, side-by-side view, all intermediate stages, histograms |
| Evaluation | MSE, MAE, PSNR, SSIM and time, **only with a clean reference**; method-comparison charts; no-reference indicators; synthetic self-test |
| Experiments | Synthetic dataset generator (8 degradation types, ground-truth masks, fixed seeds) and experiments E1–E7 with tables and charts |
| Export | PNG (lossless) and JPEG at the original resolution; damage mask download |

## 5. Technology stack

Python 3.10+ · OpenCV · NumPy · scikit-image (SSIM, sample images) · Matplotlib ·
pandas · Pillow · Streamlit (≥ 1.53) · streamlit-drawable-canvas (≥ 0.13) · pytest.

## 6. System architecture

```
Acquisition → Preprocessing → Degradation analysis
   → Noise removal ─────────────────────────────┐
   → Automatic detection (on un-denoised image)  │
   → (M_auto ∪ M_brush) \ M_eraser → Refinement  │
   → Inpainting (of the denoised image) ◀────────┘
   → Contrast (L*) → Colour correction → Sharpening (L*)
   → Final image → Evaluation → Export
```

The original upload is never modified. The engine keeps `original`,
`working`, every intermediate result and `final` separately, so you can
re-run with new settings without uploading again. See
[`docs/architecture.md`](docs/architecture.md).

## 7. Restoration pipeline

`modules/restoration_pipeline.py::restore_image(image, config, manual_mask=None, erase_mask=None)`

1. Preserve the original, prepare a working copy.
2. Noise removal (optional).
3. Automatic damage detection on the *working* image. Detecting after
   denoising would erase the thin scratches.
4. Combine with manual strokes: `M_final = (M_auto OR M_add) AND NOT M_erase`.
5. Refine the mask (CCA, closing, dilation).
6. Inpaint the denoised image.
7. Contrast enhancement → colour correction → sharpening (each optional).
8. Return all intermediate images, timings and warnings.

## 8. Algorithms used

Median, Gaussian and bilateral filtering · morphological top-hat and black-hat ·
directional line structuring elements · local MAD-based adaptive, global
mean+kσ and Otsu thresholding · connected-component analysis with
moment-based length, elongation and orientation · Canny-based edge protection ·
opening, closing, dilation, erosion · Telea and Navier-Stokes inpainting ·
global histogram equalisation, CLAHE, gamma correction, contrast stretching ·
Gray World and White Patch white balance · unsharp masking and Laplacian
sharpening.

The mathematical foundations are in [`docs/algorithms.md`](docs/algorithms.md).

## 9. Project structure

```
ReviveOld/
├── app.py                      # Streamlit application (4 tabs)
├── requirements.txt
├── modules/                    # classical DIP engine
│   ├── preprocessing.py        noise_removal.py      damage_detection.py
│   ├── mask_processing.py      inpainting.py         contrast_enhancement.py
│   ├── color_correction.py     sharpening.py         degradation_analysis.py
│   └── restoration_pipeline.py
├── evaluation/
│   ├── metrics.py              # MSE, MAE, PSNR, SSIM, P/R/F1/IoU
│   ├── experiments.py          # synthetic dataset + experiments E1–E7
│   └── plotting.py             # shared Matplotlib charts
├── utils/                      # image_loader.py, image_export.py
├── ui/                         # Streamlit state, sidebar and components
├── dataset/{original,damaged,masks,test}/   # generated, not committed
├── outputs/experiments/        # measured results (CSV, PNG, results.md)
├── tests/                      # pytest suite
└── docs/                       # architecture.md, algorithms.md, experiments.md
```

## 10. Installation

```bash
git clone https://github.com/khushbul10/reviveold.git
cd reviveold
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 11. Running the application

```bash
streamlit run app.py
```

Streamlit opens `http://localhost:8501`. Run the tests with:

```bash
python -m pytest -q
```

Regenerate the synthetic dataset and the experiment results with:

```bash
python -m evaluation.experiments --generate --run
```

## 12. How to use

1. **Restoration Studio:** upload a photo, or click *Colour demo* or
   *Grayscale demo* for a synthetic damaged photo that comes with its clean
   reference.
2. **Sidebar:** enable or disable the seven stages and tune their parameters
   (hover ⓘ for explanations).
3. **Damage Analysis:** read the degradation report (optionally *Apply
   suggested settings*), inspect the top-hat, black-hat and scratch responses
   and the automatic mask, then paint **red** to add missed damage or **blue**
   to erase false detections. Check the final refined mask.
4. Back in **Restoration Studio**, click **Restore Photograph**, then download
   PNG or JPEG. *Reset* discards results and edits; *Start over* forgets the
   photo.
5. **Comparison:** slider, side-by-side view, every intermediate stage,
   histograms.
6. **Evaluation:** upload a clean reference, if you have one, to see
   MSE/MAE/PSNR/SSIM and method-comparison charts. Without a reference you get
   no-reference indicators, timings and the synthetic self-test.

## 13. Experimental evaluation (measured)

Full methodology, tables and discussion: [`docs/experiments.md`](docs/experiments.md).
Raw outputs: `outputs/experiments/`. Highlights:

| Experiment | Result |
|---|---|
| E1 Noise | Bilateral best on Gaussian grain (31.5 dB vs 24.9 noisy); median best on salt-and-pepper (31.1 dB vs 20.1); bilateral fails on impulse noise (20.1 dB) |
| E2 Contrast | CLAHE > global HE on both fading tests; linear stretching inverts linear fading best (SSIM 0.929) |
| E3 Inpainting | With exact masks: scratches 21.4 → 38.1 dB (Telea) / 38.0 dB (NS); NS is more robust to large radii |
| E4 Sharpening | Laplacian 0.5 and unsharp a=2.0 both improve a σ=1.5 blur by ≈1.6 dB |
| E5 Detection | Scratches F1 0.69, combined damage F1 0.78, spots F1 0.39–0.50 (1 px tolerance); 0–0.73 % false-positive pixels on clean photos |
| E6 Pipeline | Best full pipeline: SSIM 0.625 → 0.736. With the ground-truth mask 22.6 dB vs 19.5 dB with the automatic mask, so detection is the bottleneck |

The detector defaults were tuned on other synthetic damage instances of the
same source photos, so the detection scores are somewhat optimistic (see
docs).

## 14. Limitations

* Classical inpainting propagates surrounding pixels. It works for **thin
  scratches, dust and small holes**. It **cannot** reconstruct missing faces,
  large torn regions, destroyed objects or detail that no longer exists.
* Automatic detection produces **false positives**: catch-lights in eyes,
  buttons, stars and fine text look like dust. It also **misses** damage
  that has little contrast with its surroundings, oblique scratches (unless
  diagonal detection is enabled) and scratches crossing cluttered areas.
  Always inspect and correct the mask.
* Detection parameters are in pixels. Very high-resolution scans may need
  larger spot elements and minimum scratch lengths.
* Gray World white balance assumes a grey-averaging scene and can distort
  photos dominated by one colour (measured in E6). It is off by default.
* Strong CLAHE or sharpening amplifies grain.
* Reference-based metrics are only valid for synthetic tests or when a clean
  original exists. Real historical photos need visual or human assessment.

## 15. Future improvements

* Exemplar-based (Criminisi) inpainting for larger textured holes.
* Frequency-domain removal of periodic patterns (halftone screens, paper
  texture) with notch filters.
* Retinex / homomorphic filtering for strongly uneven illumination.
* Scale-aware default parameters derived from image resolution.
* Rotation-invariant path openings for curved scratches.
* A small annotated set of real damaged photographs for unbiased detection
  scores, plus a structured human evaluation (mean opinion score).
