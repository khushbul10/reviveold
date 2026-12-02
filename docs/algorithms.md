# ReviveOld – Algorithms and Mathematical Foundations

Notation: *f(x, y)* is the input intensity image, *B* a structuring element,
⊕ dilation, ⊖ erosion, * convolution. 8-bit images have values in [0, 255].

---

## 1. Colour spaces

* **Grayscale** (ITU-R BT.601): *Y = 0.299 R + 0.587 G + 0.114 B*.
* **CIE L\*a\*b\*** separates lightness *L\** from chroma (*a\**: green–red,
  *b\**: blue–yellow). OpenCV's 8-bit LAB stores *L\*·255/100* and offsets
  *a\**, *b\** by 128, so neutral grey has *a = b = 128*.
  **All contrast and sharpening operations on colour photos modify only L\***
  (`apply_on_luminance`). Changing R, G, B independently would shift hue and
  saturation.
* **HSV** is used for the saturation statistic in the degradation analysis.

## 2. Noise removal

| Filter | Definition | Strength | Weakness |
|---|---|---|---|
| Median | *g(p) = median{f(q) : q ∈ N_k(p)}* | Impulse noise and dust: outliers never reach the median | Erases fine lines when *k* is large |
| Gaussian | *g = G_σ * f*, *G_σ(x,y) = (1/2πσ²) e^{−(x²+y²)/2σ²}* | Gaussian grain (optimal linear smoother for white noise) | Blurs edges |
| Bilateral | *g(p) = (1/W_p) Σ_q G_σs(‖p−q‖) G_σr(|f(p)−f(q)|) f(q)* | Smooths grain but keeps edges (the range kernel suppresses averaging across edges) | Cannot remove impulse noise (outliers have no similar neighbours) – confirmed in E1 |

**Noise estimate** (Immerkær 1996): convolve with the mask
*N = [[1,−2,1],[−2,4,−2],[1,−2,1]]*, which cancels locally linear structure, then
*σ̂ = √(π/2) · Σ|f * N| / (6 (W−2)(H−2))*.

## 3. Mathematical morphology

* Erosion: *(f ⊖ B)(x) = min_{b∈B} f(x+b)*; dilation: *(f ⊕ B)(x) = max_{b∈B} f(x−b)*.
* Opening *f ∘ B = (f ⊖ B) ⊕ B* removes bright structures that *B* does not fit into.
* Closing *f • B = (f ⊕ B) ⊖ B* removes dark structures that *B* does not fit into.
* **White top-hat** *TH(f) = f − (f ∘ B)* keeps bright details smaller than *B*.
* **Black-hat** *BH(f) = (f • B) − f* keeps dark details smaller than *B*.

## 4. Automatic damage detection

### 4.1 Spots (dust, specks, small holes)

1. *R_bright = TH(f)* and *R_dark = BH(f)* with an elliptical *B* of diameter
   `spot_kernel_size` (default 11 px).
2. Adaptive threshold (§4.3), with the threshold multiplied by
   `spot_threshold_scale` (default 2.0). An isolated speck is inherently
   ambiguous (it could be a catch-light in an eye or a star on a flag), so
   spots need stronger evidence than scratches.
3. Connected-component analysis: keep blobs with
   `spot_min_area ≤ area ≤ spot_max_area` and elongation ≤ 3. Dust is compact;
   fragments of natural edges are elongated.

### 4.2 Scratches (thin, long, roughly straight lines)

For an orientation θ (0° = horizontal, 90° = vertical):

1. **Ridge response.** Top-hat and black-hat with a *short line element L_⊥
   perpendicular to θ*, of length `scratch_max_width + 2`:
   *R_ridge = max(f − f∘L_⊥, f•L_⊥ − f)*. Only structures thinner than |L_⊥|
   across the scratch direction survive. Step edges give no response, because
   opening and closing preserve a step.
2. **Elongation.** Open the ridge response with *long line elements L_θ'*
   for a family of angles θ' ∈ [θ − tol, θ + tol] (step about 5°) and take the
   maximum: *R_θ = max_θ' (R_ridge ∘ L_θ')*. Only structures that are long in
   the scratch direction remain. Using several angles keeps slightly tilted
   scratches.
3. Threshold (§4.3), using a texture scale computed from *R_θ itself*.
4. Connected-component shape filter based on second-order central moments
   *μ20, μ02, μ11* (normalised by area). The covariance eigenvalues are
   *λ1,2 = (μ20+μ02)/2 ± √(((μ20−μ02)/2)² + μ11²)*, and from them:
   * length ≈ √(12 λ1) (exact for a thin segment, since the variance of a
     uniform segment of length *L* is *L²/12*),
   * elongation = √(λ1/λ2), with λ2 floored at 1/12 for 1-px-wide lines,
   * orientation = ½·atan2(2μ11, μ20 − μ02).
   A component is kept if length ≥ `scratch_min_length`, elongation ≥ 8 and
   its orientation is within tolerance of θ.
5. Optional **hysteresis** (Canny-style): weak pixels with *R > r·T* are kept
   if they are connected to strong pixels. It is off by default; see E5 and
   the limitations section.

Directional *line* structuring elements are built by rasterising a segment of
the given Euclidean length and angle (`line_kernel`).

### 4.3 Adaptive thresholding (no single fixed threshold)

| Method | Threshold |
|---|---|
| `local` (default) | *T(x) = c_min + k_t · σ_local(x)* |
| `sigma` | *T = max(c_min, mean(R) + k·std(R))* |
| `otsu` | *T = max(c_min, Otsu(R))*, where Otsu maximises the between-class variance |

For spots, *σ_local* is a **robust local texture scale**. A median filter
gives a damage-free background *b = median_w(f)*. The residual is
*r = |f − b|*, and *σ_local = 1.4826 · median_31×31(r)* (smoothed). This is the
median absolute deviation, scaled to estimate σ for Gaussian data. Sparse
damage barely moves a median, so a scratch does not raise its own threshold.
Textured regions (hair, fabric, foliage) do get a high threshold, which
protects legitimate detail.

For scratches, *σ_local = 1.4826 · median(R_θ)*. Random texture rarely forms
long straight lines, so *R_θ* stays low on grass or fabric, and scratches
crossing such regions remain detectable.

### 4.4 Edge protection

Components lying mostly (≥ 60 %) on strong edges of the background estimate
*b* (Canny with thresholds 0.66·median and 1.33·median, dilated 5×5) are
discarded. These are typically outlines of real objects.

The final automatic mask is the OR of all enabled detectors.

## 5. Mask processing

* Combination: **M_final = (M_auto ∪ M_add) \ M_erase**. The eraser term
  extends the specification's *M_auto ∪ M_manual* so that users can remove
  false detections.
* Refinement: small-component removal (CCA), then optional opening (removes
  specks), closing (bridges gaps along broken scratches), and dilation (mask
  expansion). Expansion matters because scratches have a blurred border. If
  that border stays outside the mask, inpainting propagates the bright or dark
  border colour back into the hole.
* Manual strokes are re-applied after refinement: painted damage is never
  removed, and dilation cannot grow back into erased areas.

## 6. Inpainting

Both methods fill the masked region Ω from its boundary ∂Ω.

**Telea (2004) – Fast Marching Method.** The distance *T* of each pixel to
∂Ω is computed by solving the eikonal equation *|∇T| = 1* with FMM. Pixels
are filled in increasing *T*, each as a weighted first-order Taylor estimate
from known neighbours *q* within radius ε:

*I(p) = Σ_q w(p,q)·[I(q) + ∇I(q)·(p − q)] / Σ_q w(p,q)*,  *w = dir · dst · lev*

The three weights favour neighbours along the normal direction, near *p*, and
on the same level set.

**Navier-Stokes (Bertalmio, Bertozzi & Sapiro 2001).** Image intensity is
treated as the stream function of a 2-D incompressible fluid. The smoothness
*ΔI* (vorticity) is transported along isophotes (direction ∇⊥I), i.e. the
method solves *∇(ΔI)·∇⊥I = 0* with anisotropic diffusion. Isophotes arriving
at ∂Ω are continued into the hole.

Both methods suit thin scratches and small holes (E3: about +17 dB PSNR on
scratches with exact masks). Neither can synthesise texture or structure that
does not exist at the boundary.

## 7. Contrast enhancement (on L*)

* **Histogram equalisation:** *s_k = (L−1) Σ_{j≤k} p(r_j)*. The CDF becomes
  the mapping, giving an approximately uniform histogram.
* **CLAHE:** the image is divided into g×g tiles. In each tile the histogram
  is clipped at `clip_limit` × the mean bin height, the excess is
  redistributed, and the tile is equalised. Neighbouring mappings are blended
  bilinearly. This limits noise amplification and adapts to uneven exposure.
* **Gamma:** *s = 255 (r/255)^γ*, implemented as a lookup table. Automatic
  gamma uses *γ = ln(0.5) / ln(mean/255)*.
* **Contrast stretching:** *s = 255 (r − a)/(b − a)*, clipped, where *a, b*
  are the low and high percentiles (robust to dust and outliers).

## 8. Colour correction (von Kries diagonal model)

Each channel is scaled by a gain: *c' = g_c c*, with
*g = 1 + s·(g_est − 1)* and gains clamped to [1/3, 3].

* **Gray World:** *g_c = mean(R,G,B) / mean(c)*. Assumes the average
  reflectance is achromatic.
* **White Patch:** *g_c = 255 / P99(c)*. Assumes the brightest surface is
  white; the percentile ignores specks.

Grayscale photographs are returned unchanged. The colour-cast estimate is the
mean *(a\*, b\*)* offset from neutral.

## 9. Sharpening (on L*)

* **Unsharp masking:** *d = f − G_σ * f*, *g = f + a·d*. A soft threshold
  attenuates |d| below *t* grey levels, so grain is not amplified.
* **Laplacian:** *g = f − a·∇²(G_0.8 * f)*, where
  *∇² = ∂²/∂x² + ∂²/∂y²* (3×3 aperture). The light pre-blur keeps the second
  derivative from amplifying noise.
* **Halo control** (both methods): the output is clamped to
  [local min − m, local max + m] over a 3×3 neighbourhood, limiting the
  overshoot that produces halos.

## 10. Quality and detection metrics

* *MSE = (1/N) Σ (R − T)²*, *MAE = (1/N) Σ |R − T|*,
  *PSNR = 10 log10(255² / MSE)* dB.
* *SSIM(x,y) = ((2μxμy + C1)(2σxy + C2)) / ((μx² + μy² + C1)(σx² + σy² + C2))*,
  averaged over Gaussian-weighted 7×7 windows and per channel, with
  *C1 = (0.01·255)²* and *C2 = (0.03·255)²*.
* Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2PR/(P+R),
  IoU = TP/(TP+FP+FN). An optional 1-px tolerance counts near-misses on
  1–2 px scratches as matches.

These reference-based metrics require the **clean original** of the same
scene. They cannot be computed for real historical photographs.
