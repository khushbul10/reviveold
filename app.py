"""ReviveOld - Old Photograph Restoration Studio (Streamlit frontend).

Run with:  streamlit run app.py

Image arrays are kept in OpenCV convention (BGR / 2-D gray) everywhere and
converted to RGB only for display. The uploaded photograph is stored once
as ``original`` in session state and never modified; every restoration
run works on copies, so users can re-run with new settings without
uploading again.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="ReviveOld - Old Photograph Restoration Studio",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from evaluation.experiments import combined_degradation, load_sample_images  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    METRIC_EXPLANATIONS,
    compute_quality_metrics,
    detection_metrics,
    format_metric,
    match_reference_size,
)
from evaluation.plotting import bar_chart, grouped_bar_chart, histogram_figure  # noqa: E402
from modules.damage_detection import DetectionConfig, detect_damage  # noqa: E402
from modules.degradation_analysis import analyze_degradation, colorfulness, sharpness_score  # noqa: E402
from modules.mask_processing import (  # noqa: E402
    MaskRefinementConfig,
    build_final_mask,
    mask_statistics,
    overlay_mask,
    refine_mask,
)
from modules.noise_removal import estimate_noise_sigma  # noqa: E402
from modules.preprocessing import convert_to_grayscale, get_image_dimensions, is_color  # noqa: E402
from modules.restoration_pipeline import RestorationConfig, restore_image  # noqa: E402
from ui.components import (  # noqa: E402
    ADD_COLOR,
    ERASE_COLOR,
    canvas_background,
    comparison_slider,
    header,
    image_grid,
    inject_css,
    masks_from_canvas,
    metric_cards,
    show_image,
)
from ui.sidebar import detection_config_from_state, refinement_config_from_state, render_sidebar  # noqa: E402
from ui.state import apply_suggestions, clear_restoration, init_state  # noqa: E402
from utils.image_export import build_download_name, encode_image  # noqa: E402
from utils.image_loader import ImageLoadError, load_image_from_bytes  # noqa: E402

try:
    from streamlit_drawable_canvas import st_canvas

    CANVAS_AVAILABLE = True
    CANVAS_ERROR = ""
except Exception as _exc:  # pragma: no cover - missing package or incompatible Streamlit
    CANVAS_AVAILABLE = False
    CANVAS_ERROR = f"{type(_exc).__name__}: {_exc}"

EXPERIMENTS_DIR = Path(__file__).parent / "outputs" / "experiments"
STAGE_LABELS = {
    "preprocessing": "Preprocessing",
    "noise_removal": "Noise removal",
    "damage_detection": "Damage detection",
    "mask_refinement": "Mask refinement",
    "inpainting": "Inpainting",
    "contrast_enhancement": "Contrast",
    "color_correction": "Colour",
    "sharpening": "Sharpening",
}


# --------------------------------------------------------------------------- #
# Cached computations (keyed by the photo's hash, not by hashing the array)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False, max_entries=12)
def cached_detection(image_key: str, _image: np.ndarray, det_items: tuple):
    t0 = time.perf_counter()
    result = detect_damage(_image, DetectionConfig(**dict(det_items)))
    return result.mask, result.responses, result.masks, time.perf_counter() - t0


@st.cache_data(show_spinner=False, max_entries=12)
def cached_analysis(image_key: str, _image: np.ndarray, _mask: Optional[np.ndarray], mask_key: str):
    return analyze_degradation(_image, _mask)


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:16]


def _mask_key(mask: Optional[np.ndarray]) -> str:
    return "none" if mask is None else _hash_bytes(np.packbits(mask > 0).tobytes())


def get_detection(det_cfg: Dict[str, Any]):
    ss = st.session_state
    return cached_detection(ss["file_hash"], ss["original"], tuple(sorted(det_cfg.items())))


def run_signature(config: Dict[str, Any]) -> str:
    ss = st.session_state
    payload = json.dumps(config, sort_keys=True, default=str)
    return _hash_bytes(f"{ss['file_hash']}|{payload}|{_mask_key(ss['manual_add'])}|{_mask_key(ss['manual_erase'])}".encode())


# --------------------------------------------------------------------------- #
# Image acquisition
# --------------------------------------------------------------------------- #
def set_photo(image: np.ndarray, name: str, key: str, reference: Optional[np.ndarray] = None) -> None:
    ss = st.session_state
    clear_restoration(keep_image=True)
    ss["original"] = image
    ss["file_name"] = name
    ss["file_hash"] = key
    ss["reference"] = reference
    ss["reference_name"] = "clean original (demo)" if reference is not None else None
    ss["upload_error"] = None


def load_demo(kind: str) -> None:
    """Callback: synthetic damaged demo photo with its clean reference."""
    name = "astronaut" if kind == "color" else "camera"
    clean = load_sample_images([name])[name]
    damaged, _ = combined_degradation(clean, np.random.default_rng(7))
    set_photo(damaged, f"demo_{name}.png", f"demo-{name}-7", reference=clean)


def handle_upload(uploaded) -> None:
    ss = st.session_state
    if uploaded is None:
        return
    data = uploaded.getvalue()
    key = _hash_bytes(data)
    if key == ss.get("last_upload_hash"):
        return  # already processed - do not override a demo photo or reset masks
    ss["last_upload_hash"] = key
    try:
        image = load_image_from_bytes(data, uploaded.name)
    except ImageLoadError as exc:
        ss["upload_error"] = str(exc)
        return
    set_photo(image, uploaded.name, key)


# --------------------------------------------------------------------------- #
# Restoration
# --------------------------------------------------------------------------- #
def run_restoration(config: Dict[str, Any]) -> None:
    ss = st.session_state
    auto_mask = None
    det_time = 0.0
    if config["detection"]["enabled"]:
        auto_mask, _, _, det_time = get_detection(config["detection"])
    result = restore_image(
        ss["original"], config,
        manual_mask=ss["manual_add"], erase_mask=ss["manual_erase"], auto_mask=auto_mask,
    )
    if auto_mask is not None:
        result["timings"]["damage_detection"] = det_time
        result["timings"]["total"] += det_time
    ss["results"] = result
    ss["results_signature"] = run_signature(config)
    ss["method_comparison"] = None


def download_buttons(image: np.ndarray, key_prefix: str) -> None:
    ss = st.session_state
    c1, c2 = st.columns(2)
    c1.download_button(
        "⬇ Download PNG (lossless)", encode_image(image, "PNG"),
        file_name=build_download_name(ss["file_name"], "restored", "PNG"),
        mime="image/png", key=f"{key_prefix}_png", width="stretch", type="primary",
    )
    c2.download_button(
        "⬇ Download JPEG (q=95)", encode_image(image, "JPEG", 95),
        file_name=build_download_name(ss["file_name"], "restored", "JPEG"),
        mime="image/jpeg", key=f"{key_prefix}_jpg", width="stretch",
    )


def stage_summary(config: Dict[str, Any], color: bool) -> str:
    parts = []
    if config["noise"]["enabled"]:
        parts.append(f"Noise: {config['noise']['method']}")
    if config["detection"]["enabled"]:
        parts.append("Auto-detect")
    if st.session_state["manual_add"] is not None or st.session_state["manual_erase"] is not None:
        parts.append("Manual mask")
    if config["inpainting"]["enabled"]:
        parts.append(f"Inpaint: {config['inpainting']['method'].upper()}")
    if config["contrast"]["enabled"]:
        parts.append(f"Contrast: {config['contrast']['method']}")
    if config["color"]["enabled"] and color:
        parts.append(f"Colour: {config['color']['method']}")
    if config["sharpening"]["enabled"]:
        parts.append(f"Sharpen: {config['sharpening']['method']}")
    return " → ".join(parts) if parts else "No stages enabled"


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
def tab_studio(config: Dict[str, Any]) -> None:
    ss = st.session_state
    up_col, demo_col = st.columns([3, 2])
    with up_col:
        uploaded = st.file_uploader(
            "Upload an old photograph (JPG, JPEG or PNG)", type=["jpg", "jpeg", "png"],
            key=f"uploader_{ss.get('uploader_version', 0)}",
            help="Grayscale and colour photos are supported. The original is never modified.",
        )
        handle_upload(uploaded)
    with demo_col:
        st.markdown("**No photo at hand?** Try a synthetic damaged demo (includes a clean reference):")
        d1, d2 = st.columns(2)
        d1.button("🎨 Colour demo", on_click=load_demo, args=("color",), width="stretch")
        d2.button("⬛ Grayscale demo", on_click=load_demo, args=("gray",), width="stretch")

    if ss["upload_error"]:
        st.error(f"Could not load the file: {ss['upload_error']}")
    if ss["original"] is None:
        st.info(
            "**How it works**\n\n"
            "1. Upload a photograph (or load a demo).\n"
            "2. Choose the processing stages in the sidebar.\n"
            "3. Inspect and correct the damage mask in **Damage Analysis**.\n"
            "4. Click **Restore Photograph**, then compare and download."
        )
        return

    original = ss["original"]
    dims = get_image_dimensions(original)
    color = is_color(original)
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Original")
        show_image(original)
        st.caption(
            f"{ss['file_name']} · {dims['width']}×{dims['height']} px · "
            f"{'colour (BGR)' if color else 'grayscale'}"
        )
    with right:
        st.subheader("Restored")
        st.markdown(f"<div class='ro-step'>Pipeline: {stage_summary(config, color)}</div>", unsafe_allow_html=True)
        b1, b2, b3 = st.columns([2, 1, 1])
        restore_clicked = b1.button("✨ Restore Photograph", type="primary", width="stretch")
        b2.button("↺ Reset", on_click=clear_restoration, kwargs={"keep_image": True}, width="stretch",
                  help="Discard results and manual mask edits; keep the photograph.")
        b3.button("🗑 Start over", on_click=clear_restoration, kwargs={"keep_image": False}, width="stretch",
                  help="Forget the photograph and start from scratch.")
        if restore_clicked:
            with st.spinner("Restoring photograph with classical DIP operations…"):
                try:
                    run_restoration(config)
                    st.toast("Restoration complete", icon="✅")
                except Exception as exc:  # keep the app alive on unexpected input
                    st.error(f"Restoration failed: {exc}")
        res = ss["results"]
        if res is None:
            st.info("Configure the stages in the sidebar, then click **Restore Photograph**.")
            return
        show_image(res["final"])
        if ss["results_signature"] != run_signature(config):
            st.warning("Settings or mask changed since this result was produced - click **Restore Photograph** to update.")
        for w in res["warnings"]:
            st.warning(w)
        st.caption(
            f"Processed in {res['timings']['total']:.2f} s · damage mask covers "
            f"{100 * res['mask_coverage']:.2f}% of the image · resolution preserved "
            f"({res['final'].shape[1]}×{res['final'].shape[0]})"
        )
        download_buttons(res["final"], "studio")


def tab_analysis(config: Dict[str, Any]) -> None:
    ss = st.session_state
    if ss["original"] is None:
        st.info("Upload a photograph in the **Restoration Studio** tab first.")
        return
    original = ss["original"]
    det_cfg = detection_config_from_state()
    with st.spinner("Analysing damage…"):
        auto_mask, responses, per_masks, det_time = get_detection(det_cfg)
        analysis = cached_analysis(ss["file_hash"], original, auto_mask, _mask_key(auto_mask))

    # ---- Degradation report --------------------------------------------- #
    st.subheader("Degradation analysis")
    rep_l, rep_r = st.columns([3, 2])
    with rep_l:
        for f in analysis["findings"]:
            st.markdown(f"- {f}")
        st.button("🪄 Apply suggested settings", on_click=apply_suggestions, args=(analysis["suggestions"],),
                  help="Copies the rule-based suggestions into the sidebar controls (you can still edit them).")
    with rep_r:
        s = analysis["stats"]
        metric_cards({
            "Brightness": f"{s['brightness']:.0f}/255",
            "Dynamic range": f"{s['dynamic_range']:.0f}",
            "Noise σ": f"{s['noise_sigma']:.1f}",
            "Sharpness": f"{s['sharpness']:.0f}",
        }, columns=2)

    # ---- Morphological responses ---------------------------------------- #
    st.subheader("Morphological damage responses")
    st.caption(
        "Top-hat = f − opening(f) (bright details); Black-hat = closing(f) − f (dark details). "
        "Scratch responses use thin line elements across, then long line elements along the scratch direction. "
        f"Detection time: {det_time:.2f} s."
    )
    items = [
        ("Original", original),
        ("Grayscale", responses.get("grayscale")),
        ("White top-hat response", responses.get("white_tophat")),
        ("Black-hat response", responses.get("black_hat")),
        ("Horizontal scratch response", responses.get("horizontal")),
        ("Vertical scratch response", responses.get("vertical")),
    ]
    if "diagonal" in responses:
        items.append(("Diagonal scratch response", responses["diagonal"]))
    items += [
        ("Local texture scale σ_local (threshold map)", responses.get("texture")),
        ("Automatic damage mask", auto_mask),
    ]
    image_grid(items, columns=3)
    if per_masks:
        st.caption(" · ".join(f"{k.replace('_', ' ')}: {int(np.count_nonzero(v))} px" for k, v in per_masks.items()))

    # ---- Manual editor ---------------------------------------------------- #
    st.subheader("Manual mask correction")
    st.caption(
        "Amber = automatically detected damage. Paint **red** to add damage the detector missed, "
        "or **blue** to erase false detections (e.g. eyes, hair, buttons). "
        "Final mask = (automatic OR painted) AND NOT erased."
    )
    ed_l, ed_r = st.columns([3, 1])
    with ed_r:
        mode = st.radio("Tool", ["🖌 Mark damage", "🧽 Eraser"], key="brush_mode")
        brush = st.slider("Brush size (px on screen)", 2, 60, 12, key="brush_size")
        if st.button("Clear manual edits", width="stretch"):
            ss["manual_add"] = None
            ss["manual_erase"] = None
            ss["canvas_version"] += 1
            st.rerun()
    with ed_l:
        if not CANVAS_AVAILABLE:
            st.error("The mask editor needs streamlit-drawable-canvas >= 0.13 with Streamlit >= 1.53 "
                     f"(`pip install -r requirements.txt`). Details: {CANVAS_ERROR}")
        else:
            bg, scale = canvas_background(original, auto_mask if det_cfg["enabled"] else None)
            canvas = st_canvas(
                fill_color="rgba(0,0,0,0)",
                stroke_width=int(brush),
                stroke_color=ADD_COLOR if mode.endswith("Mark damage") else ERASE_COLOR,
                background_image=bg,
                width=bg.width,
                height=bg.height,
                drawing_mode="freedraw",
                return_image_data=True,
                update_streamlit=True,
                key=f"canvas_{ss['file_hash']}_{ss['canvas_version']}",
            )
            if canvas is not None and canvas.json_data is not None:
                add, erase = masks_from_canvas(canvas.image_data, original.shape[:2])
                ss["manual_add"], ss["manual_erase"] = add, erase

    combined = build_final_mask(auto_mask if det_cfg["enabled"] else None, ss["manual_add"], ss["manual_erase"],
                                shape=original.shape[:2])
    refined = refine_mask(combined, MaskRefinementConfig(**refinement_config_from_state()))
    if ss["manual_add"] is not None or ss["manual_erase"] is not None:
        refined = build_final_mask(refined, ss["manual_add"], ss["manual_erase"])
    stats = mask_statistics(refined)
    c1, c2, c3 = st.columns(3)
    show_image(combined, "Combined mask (auto + manual)", c1)
    show_image(refined, "Final refined mask used for inpainting", c2)
    show_image(overlay_mask(original, refined), "Final mask over the photograph", c3)
    st.caption(f"{stats['regions']} damaged regions · {stats['damaged_pixels']} px · "
               f"{stats['coverage_percent']:.2f}% of the image")
    if stats["coverage_percent"] > 20:
        st.warning("The mask covers a large area. Classical inpainting only works well for small regions - "
                   "consider raising the minimum contrast or erasing false detections.")


def tab_comparison() -> None:
    ss = st.session_state
    res = ss["results"]
    if res is None:
        st.info("Restore a photograph first (Restoration Studio tab).")
        return
    st.subheader("Before / after")
    comparison_slider(res["original"], res["final"], labels=("Original", "Restored"))
    c1, c2 = st.columns(2)
    show_image(res["original"], "Original", c1)
    show_image(res["final"], "Restored", c2)

    st.subheader("Intermediate processing stages")
    image_grid([
        ("1 · Working copy", res["working"]),
        ("2 · Denoised", res["denoised"]),
        ("3 · Damage mask overlay", overlay_mask(res["working"], res["damage_mask"])),
        ("4 · Inpainted", res["inpainted"]),
        ("5 · Contrast enhanced", res["enhanced"]),
        ("6 · Colour corrected", res["color_corrected"] if res["is_color"] else None),
        ("7 · Final (sharpened)", res["final"]),
    ], columns=4)

    st.subheader("Luminance histograms")
    st.pyplot(histogram_figure({"Original": res["original"], "Restored": res["final"]}), width="stretch")

    st.subheader("Downloads")
    download_buttons(res["final"], "compare")
    st.download_button("⬇ Download damage mask (PNG)", encode_image(res["damage_mask"], "PNG"),
                       file_name=build_download_name(ss["file_name"], "mask", "PNG"), mime="image/png")


def _no_reference_table(original: np.ndarray, final: np.ndarray) -> pd.DataFrame:
    def ind(img):
        gray = convert_to_grayscale(img)
        p1, p99 = np.percentile(gray, [1, 99])
        return {
            "Noise σ (Immerkær)": estimate_noise_sigma(img),
            "Sharpness (Laplacian var.)": sharpness_score(img),
            "Contrast (std of gray)": float(gray.std()),
            "Dynamic range (p1–p99)": float(p99 - p1),
            "Colourfulness": colorfulness(img),
        }
    a, b = ind(original), ind(final)
    return pd.DataFrame({"Indicator": list(a), "Original": list(a.values()), "Restored": list(b.values())})


def _comparison_variants(config: Dict[str, Any]):
    variants = []
    for m in ("median", "gaussian", "bilateral"):
        variants.append(("Noise removal", m, {"noise": {"enabled": True, "method": m}}))
    for m in ("telea", "ns"):
        variants.append(("Inpainting", m.upper(), {"inpainting": {"enabled": True, "method": m}}))
    for m, label in (("none", "none"), ("histogram_equalization", "HE"), ("clahe", "CLAHE"),
                     ("gamma", "gamma"), ("contrast_stretching", "stretch")):
        variants.append(("Contrast", label, {"contrast": {"enabled": m != "none", "method": m if m != "none" else "clahe"}}))
    for m, label in (("none", "none"), ("unsharp_mask", "unsharp"), ("laplacian", "laplacian")):
        variants.append(("Sharpening", label, {"sharpening": {"enabled": m != "none",
                                                              "method": m if m != "none" else "unsharp_mask"}}))
    out = []
    for group, label, override in variants:
        cfg = json.loads(json.dumps(config))
        for section, values in override.items():
            cfg[section].update(values)
            if section == "noise":
                cfg["noise"]["params"] = {"median": {"ksize": 3}, "gaussian": {"ksize": 5, "sigma": 1.0},
                                          "bilateral": {"diameter": 7, "sigma_color": 40, "sigma_space": 7}}[values["method"]]
        out.append((group, label, cfg))
    return out


def tab_evaluation(config: Dict[str, Any]) -> None:
    ss = st.session_state
    st.subheader("Image quality evaluation")
    with st.expander("ℹ️ What do the metrics mean?", expanded=False):
        for k, v in METRIC_EXPLANATIONS.items():
            st.markdown(f"**{k}** - {v}")
        st.markdown(
            "**Important:** MSE, MAE, PSNR and SSIM compare an image with a *clean reference of the same scene*. "
            "A real historical photograph has no clean original, so these numbers cannot be computed for it - "
            "comparing the restored image with the damaged input would only measure *how much was changed*, "
            "not quality. For real photographs use visual assessment (Comparison tab) and the no-reference "
            "indicators below."
        )

    if ss["original"] is None:
        st.info("Upload a photograph first.")
    else:
        ref_file = st.file_uploader("Optional: upload the clean reference photograph (same scene)",
                                    type=["jpg", "jpeg", "png"], key=f"ref_uploader_{ss.get('uploader_version', 0)}")
        if ref_file is not None and ss["reference_name"] != ref_file.name:
            try:
                ss["reference"] = load_image_from_bytes(ref_file.getvalue(), ref_file.name)
                ss["reference_name"] = ref_file.name
                ss["method_comparison"] = None
            except ImageLoadError as exc:
                st.error(f"Reference could not be loaded: {exc}")

        res = ss["results"]
        reference = ss["reference"]
        if res is None:
            st.info("Restore the photograph to evaluate it.")
        elif reference is None:
            st.warning("No clean reference available - PSNR/SSIM/MSE/MAE are **not shown** because they would be "
                       "misleading. Showing no-reference indicators and processing time instead.")
        else:
            if reference.shape[:2] != res["final"].shape[:2]:
                st.info(f"Reference size {reference.shape[1]}×{reference.shape[0]} differs from the photo; "
                        "it was resized to match for evaluation.")
                reference = match_reference_size(reference, res["final"].shape)
            before = compute_quality_metrics(reference, res["original"])
            after = compute_quality_metrics(reference, res["final"])
            st.markdown(f"Reference: *{ss['reference_name']}*")
            cols = st.columns(5)
            for col, k in zip(cols, ("MSE", "MAE", "PSNR", "SSIM")):
                delta = after[k] - before[k]
                col.metric(k, format_metric(k, after[k]),
                           delta=f"{delta:+.3f} vs damaged" if np.isfinite(delta) else None,
                           # lower MSE/MAE is better -> a negative delta is shown green
                           delta_color="inverse" if k in ("MSE", "MAE") else "normal",
                           help=METRIC_EXPLANATIONS[k])
            cols[4].metric("Time", f"{res['timings']['total']:.2f} s", help=METRIC_EXPLANATIONS["Time"])
            table = pd.DataFrame([{"Image": "Damaged input", **before}, {"Image": "Restored", **after}])
            st.dataframe(table.style.format({"MSE": "{:.2f}", "MAE": "{:.2f}", "PSNR": "{:.2f}", "SSIM": "{:.4f}"}),
                         hide_index=True)

            st.markdown("#### Compare restoration methods on this photograph")
            st.caption("Each variant changes one stage of the current configuration and is scored against the reference.")
            if st.button("Run method comparison"):
                rows = []
                progress = st.progress(0.0, text="Running variants…")
                auto = get_detection(config["detection"])[0] if config["detection"]["enabled"] else None
                variants = _comparison_variants(config)
                for i, (group, label, cfg) in enumerate(variants):
                    t0 = time.perf_counter()
                    out = restore_image(ss["original"], cfg, ss["manual_add"], ss["manual_erase"], auto_mask=auto)["final"]
                    rows.append({"stage": group, "method": label, **compute_quality_metrics(reference, out),
                                 "time_s": time.perf_counter() - t0})
                    progress.progress((i + 1) / len(variants), text=f"{group}: {label}")
                progress.empty()
                ss["method_comparison"] = pd.DataFrame(rows)
            mc = ss["method_comparison"]
            if mc is not None:
                for group in mc["stage"].unique():
                    d = mc[mc["stage"] == group]
                    g1, g2 = st.columns(2)
                    g1.pyplot(bar_chart(d["method"].tolist(), d["PSNR"].tolist(), f"{group}: PSNR", "PSNR (dB)"))
                    g2.pyplot(bar_chart(d["method"].tolist(), d["SSIM"].tolist(), f"{group}: SSIM", "SSIM", "{:.3f}"))
                st.dataframe(mc, hide_index=True)

        if res is not None:
            st.markdown("#### No-reference indicators")
            st.caption("These describe image properties, not fidelity. Higher sharpness or contrast is not "
                       "automatically better (sharpening also amplifies noise).")
            st.dataframe(_no_reference_table(res["original"], res["final"]).style.format(
                {"Original": "{:.2f}", "Restored": "{:.2f}"}), hide_index=True)
            t = {STAGE_LABELS.get(k, k): v for k, v in res["timings"].items() if k != "total" and v > 0}
            if t:
                st.pyplot(bar_chart(list(t), list(t.values()), "Processing time per stage", "seconds", "{:.3f}",
                                    figsize=(8, 3.4)))

        st.markdown("#### Synthetic self-test")
        st.caption("Treats the current photograph as *clean*, adds synthetic scratches, dust, grain, fading and a "
                   "colour cast (fixed seed), restores it with the current settings and measures the result against "
                   "the clean version. This yields honest PSNR/SSIM and detection scores.")
        if st.button("Run synthetic self-test"):
            with st.spinner("Damaging and restoring…"):
                clean = ss["original"]
                damaged, gt = combined_degradation(clean, np.random.default_rng(123))
                t0 = time.perf_counter()
                out = restore_image(damaged, config)
                elapsed = time.perf_counter() - t0
                ss["self_test"] = {
                    "clean": clean, "damaged": damaged, "restored": out["final"],
                    "before": compute_quality_metrics(clean, damaged),
                    "after": compute_quality_metrics(clean, out["final"]),
                    "detection": detection_metrics(out["damage_mask_auto"], gt, tolerance=1),
                    "time": elapsed,
                }
        stt = ss["self_test"]
        if stt is not None:
            image_grid([("Clean (reference)", stt["clean"]), ("Synthetically damaged", stt["damaged"]),
                        ("Restored", stt["restored"])], columns=3)
            df = pd.DataFrame([{"Image": "Damaged", **stt["before"]}, {"Image": "Restored", **stt["after"]}])
            st.dataframe(df.style.format({"MSE": "{:.2f}", "MAE": "{:.2f}", "PSNR": "{:.2f}", "SSIM": "{:.4f}"}),
                         hide_index=True)
            d = stt["detection"]
            st.caption(f"Automatic detection vs ground truth (1 px tolerance): precision {d['precision']:.2f}, "
                       f"recall {d['recall']:.2f}, F1 {d['f1']:.2f}, IoU {d['iou']:.2f} · time {stt['time']:.2f} s")

    # Offline experiments
    results_md = EXPERIMENTS_DIR / "results.md"
    with st.expander("📊 Offline experiment results (E1–E7, synthetic dataset)", expanded=False):
        if not results_md.exists():
            st.info("Run `python -m evaluation.experiments --generate --run` to produce the experiment results.")
        else:
            charts = sorted(EXPERIMENTS_DIR.glob("*.png"))
            for i in range(0, len(charts), 2):
                cols = st.columns(2)
                for col, p in zip(cols, charts[i:i + 2]):
                    col.image(str(p), width="stretch")
            st.markdown(results_md.read_text(encoding="utf-8"))


def limitations_note() -> None:
    with st.expander("⚠️ Limitations of classical restoration", expanded=False):
        st.markdown(
            "- Classical inpainting (Telea, Navier-Stokes) propagates surrounding pixels; it works for **thin "
            "scratches, dust and small holes** only.\n"
            "- It **cannot** reconstruct missing faces, large torn regions, destroyed objects or detail that no "
            "longer exists in the photograph.\n"
            "- Automatic detection can produce **false positives** (eyes, hair strands, buttons, text) and miss "
            "low-contrast damage - always inspect the mask and correct it manually.\n"
            "- Strong contrast enhancement and sharpening amplify noise and grain.\n"
            "- Gray World colour correction assumes the scene averages to grey; it can shift colours of scenes "
            "dominated by one colour."
        )


def main() -> None:
    init_state()
    inject_css()
    header()
    config = render_sidebar()
    studio, analysis, comparison, evaluation = st.tabs(
        ["🖼️ Restoration Studio", "🔍 Damage Analysis", "↔️ Comparison", "📈 Evaluation"]
    )
    with studio:
        tab_studio(config)
        limitations_note()
    with analysis:
        tab_analysis(config)
    with comparison:
        tab_comparison()
    with evaluation:
        tab_evaluation(config)


main()
