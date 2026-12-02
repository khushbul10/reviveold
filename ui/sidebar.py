"""Sidebar controls -> RestorationConfig dictionary."""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from modules.color_correction import METHOD_LABELS as COLOR_LABELS
from modules.contrast_enhancement import METHOD_LABELS as CONTRAST_LABELS
from modules.inpainting import METHOD_LABELS as INPAINT_LABELS
from modules.sharpening import METHOD_LABELS as SHARPEN_LABELS

from .state import reset_settings

NOISE_LABELS = {"median": "Median filter", "gaussian": "Gaussian filter", "bilateral": "Bilateral filter"}
THRESHOLD_LABELS = {
    "local": "Local adaptive (texture-aware)",
    "sigma": "Global mean + k·σ",
    "otsu": "Otsu",
}


def _select(label: str, options: Dict[str, str], key: str, help: str = "") -> str:
    return st.selectbox(label, list(options), format_func=lambda k: options[k], key=key, help=help)


def detection_config_from_state() -> Dict[str, Any]:
    """Detection parameters from session state (also used by the analysis tab)."""
    ss = st.session_state
    return {
        "enabled": ss["det_enabled"],
        "detect_bright_spots": ss["det_bright"],
        "detect_dark_spots": ss["det_dark"],
        "detect_horizontal_scratches": ss["det_horizontal"],
        "detect_vertical_scratches": ss["det_vertical"],
        "detect_diagonal_scratches": ss["det_diagonal"],
        "threshold_method": ss["det_threshold_method"],
        "min_contrast": float(ss["det_min_contrast"]),
        "texture_weight": float(ss["det_texture_weight"]),
        "sigma_k": float(ss["det_sigma_k"]),
        "pre_blur": int(ss["det_pre_blur"]),
        "spot_kernel_size": int(ss["det_spot_kernel"]),
        "spot_max_area": int(ss["det_spot_max_area"]),
        "spot_threshold_scale": float(ss["det_spot_scale"]),
        "scratch_max_width": int(ss["det_scratch_width"]),
        "scratch_min_length": int(ss["det_scratch_length"]),
        "angle_tolerance": float(ss["det_angle_tol"]),
        "hysteresis_ratio": float(ss["det_hysteresis"]),
        "protect_edges": ss["det_protect_edges"],
    }


def refinement_config_from_state() -> Dict[str, Any]:
    ss = st.session_state
    return {
        "enabled": ss["ref_enabled"],
        "min_component_area": int(ss["ref_min_area"]),
        "close_size": int(ss["ref_close"]),
        "dilation_size": int(ss["ref_dilate"]),
    }


def config_from_state() -> Dict[str, Any]:
    """Build the nested restoration config dict from widget state."""
    ss = st.session_state
    noise_params = {
        "median": {"ksize": int(ss["median_ksize"])},
        "gaussian": {"ksize": int(ss["gauss_ksize"]), "sigma": float(ss["gauss_sigma"])},
        "bilateral": {"diameter": int(ss["bil_d"]), "sigma_color": float(ss["bil_sigma_color"]),
                      "sigma_space": float(ss["bil_sigma_space"])},
    }[ss["noise_method"]]
    contrast_params = {
        "clip_limit": float(ss["clahe_clip"]), "tile_grid_size": int(ss["clahe_tile"]),
        "gamma": float(ss["gamma_value"]), "auto_gamma": bool(ss["gamma_auto"]),
        "low_percentile": float(ss["stretch_low"]), "high_percentile": float(ss["stretch_high"]),
    }
    sharpen_params = {
        "amount": float(ss["usm_amount"]), "sigma": float(ss["usm_sigma"]),
        "threshold": float(ss["usm_threshold"]), "strength": float(ss["lap_strength"]),
    }
    return {
        "noise": {"enabled": ss["noise_enabled"], "method": ss["noise_method"], "params": noise_params},
        "detection": detection_config_from_state(),
        "refinement": refinement_config_from_state(),
        "inpainting": {"enabled": ss["inp_enabled"], "method": ss["inp_method"], "radius": float(ss["inp_radius"])},
        "contrast": {"enabled": ss["con_enabled"], "method": ss["con_method"], "params": contrast_params},
        "color": {"enabled": ss["col_enabled"], "method": ss["col_method"],
                  "params": {"strength": float(ss["col_strength"]), "percentile": float(ss["col_percentile"])}},
        "sharpening": {"enabled": ss["sh_enabled"], "method": ss["sh_method"], "params": sharpen_params},
    }


def render_sidebar() -> Dict[str, Any]:
    """Draw all configuration controls and return the config dict."""
    ss = st.session_state
    with st.sidebar:
        st.markdown("## ⚙️ Restoration settings")
        st.caption("Enable only the stages your photograph needs. Hover ⓘ for explanations.")

        # 1. Noise
        with st.expander("1 · Noise removal", expanded=False):
            st.toggle("Enable noise removal", key="noise_enabled")
            _select("Filter", NOISE_LABELS, "noise_method",
                    "Median: best for dust & salt-and-pepper. Gaussian: smooth grain (blurs edges). "
                    "Bilateral: smooths grain while preserving edges.")
            m = ss["noise_method"]
            if m == "median":
                st.slider("Kernel size k", 3, 15, step=2, key="median_ksize",
                          help="Neighbourhood k×k. Larger removes bigger specks but erases fine detail.")
            elif m == "gaussian":
                st.slider("Kernel size", 3, 15, step=2, key="gauss_ksize")
                st.slider("Sigma σ", 0.3, 5.0, step=0.1, key="gauss_sigma", help="Standard deviation of the Gaussian.")
            else:
                st.slider("Diameter d", 3, 15, key="bil_d", help="Pixel neighbourhood diameter.")
                st.slider("Sigma colour", 5.0, 150.0, step=5.0, key="bil_sigma_color",
                          help="How different two intensities may be and still be averaged.")
                st.slider("Sigma space", 1.0, 30.0, step=1.0, key="bil_sigma_space")

        # 2. Detection
        with st.expander("2 · Automatic damage detection", expanded=False):
            st.toggle("Enable automatic detection", key="det_enabled")
            c1, c2 = st.columns(2)
            c1.checkbox("Bright spots", key="det_bright", help="White top-hat: dust, white specks.")
            c2.checkbox("Dark spots", key="det_dark", help="Black-hat: dark specks, mould.")
            c1.checkbox("Horizontal scratches", key="det_horizontal")
            c2.checkbox("Vertical scratches", key="det_vertical")
            st.checkbox("Diagonal scratches (≈45°/135°)", key="det_diagonal")
            _select("Threshold method", THRESHOLD_LABELS, "det_threshold_method",
                    "Local: threshold rises in textured regions (hair, fabric) to avoid false positives.")
            st.slider("Minimum contrast c_min", 5.0, 80.0, step=1.0, key="det_min_contrast",
                      help="Minimum morphological response (grey levels) to call a pixel damaged. "
                           "Lower = more sensitive, more false positives.")
            if ss["det_threshold_method"] == "local":
                st.slider("Texture weight k_t", 0.0, 8.0, step=0.25, key="det_texture_weight",
                          help="T(x) = c_min + k_t·σ_local(x). Higher protects texture more.")
            elif ss["det_threshold_method"] == "sigma":
                st.slider("k (mean + k·σ)", 1.0, 8.0, step=0.25, key="det_sigma_k")
            st.slider("Spot threshold scale", 1.0, 4.0, step=0.1, key="det_spot_scale",
                      help="Spots need this many times more contrast than scratches (isolated specks are ambiguous).")
            st.slider("Spot element size", 5, 31, step=2, key="det_spot_kernel",
                      help="Top-hat/black-hat disc diameter. Spots smaller than this are detected.")
            st.slider("Max spot area (px)", 20, 2000, step=10, key="det_spot_max_area")
            st.slider("Max scratch width (px)", 2, 15, key="det_scratch_width")
            st.slider("Min scratch length (px)", 15, 300, step=5, key="det_scratch_length")
            st.slider("Angle tolerance (°)", 0.0, 30.0, step=1.0, key="det_angle_tol",
                      help="How far a scratch may tilt from horizontal/vertical.")
            st.slider("Scratch hysteresis ratio", 0.3, 1.0, step=0.05, key="det_hysteresis",
                      help="< 1 lets a clearly detected scratch continue through cluttered areas where its "
                           "contrast is lower (weak threshold = ratio × strong). 1 = off.")
            st.select_slider("Pre-blur", options=[1, 3, 5], key="det_pre_blur",
                             help="Gaussian pre-smoothing against film grain (1 = off).")
            st.checkbox("Protect natural edges", key="det_protect_edges",
                        help="Discard detections lying mostly on strong edges of the image content.")

        # 3. Mask refinement
        with st.expander("3 · Mask refinement", expanded=False):
            st.toggle("Enable refinement", key="ref_enabled")
            st.slider("Remove regions smaller than (px)", 1, 100, key="ref_min_area")
            st.slider("Closing size (bridge gaps)", 1, 9, step=2, key="ref_close")
            st.slider("Mask expansion (dilation)", 1, 11, step=2, key="ref_dilate",
                      help="Grow the mask to cover the blurred border around scratches.")

        # 4. Inpainting
        with st.expander("4 · Inpainting", expanded=False):
            st.toggle("Enable inpainting", key="inp_enabled")
            _select("Algorithm", INPAINT_LABELS, "inp_method",
                    "Telea: fast marching, weighted average. Navier-Stokes: continues isophotes (fluid dynamics).")
            st.slider("Inpainting radius (px)", 1, 15, key="inp_radius",
                      help="Neighbourhood considered around each filled pixel.")

        # 5. Contrast
        with st.expander("5 · Contrast enhancement", expanded=False):
            st.toggle("Enable contrast enhancement", key="con_enabled")
            options = {k: v for k, v in CONTRAST_LABELS.items() if k != "none"}
            _select("Method", options, "con_method", "Colour images are enhanced on the L channel (LAB).")
            m = ss["con_method"]
            if m == "clahe":
                st.slider("Clip limit", 0.5, 8.0, step=0.1, key="clahe_clip",
                          help="Higher = stronger local contrast (and more noise amplification).")
                st.slider("Tile grid size", 2, 16, key="clahe_tile")
            elif m == "gamma":
                st.checkbox("Automatic gamma (target mid-grey)", key="gamma_auto")
                st.slider("Gamma γ", 0.3, 3.0, step=0.05, key="gamma_value", disabled=ss["gamma_auto"],
                          help="γ < 1 brightens, γ > 1 darkens.")
            elif m == "contrast_stretching":
                st.slider("Low percentile", 0.0, 10.0, step=0.5, key="stretch_low")
                st.slider("High percentile", 90.0, 100.0, step=0.5, key="stretch_high")

        # 6. Colour
        with st.expander("6 · Colour correction", expanded=False):
            st.toggle("Enable colour correction", key="col_enabled",
                      help="Ignored for grayscale photographs.")
            options = {k: v for k, v in COLOR_LABELS.items() if k != "none"}
            _select("Method", options, "col_method",
                    "Gray World: average colour → grey. White Patch: brightest colour → white.")
            st.slider("Strength", 0.0, 1.0, step=0.05, key="col_strength")
            if ss["col_method"] == "white_patch":
                st.slider("White percentile", 90.0, 100.0, step=0.5, key="col_percentile")

        # 7. Sharpening
        with st.expander("7 · Sharpening", expanded=False):
            st.toggle("Enable sharpening", key="sh_enabled")
            options = {k: v for k, v in SHARPEN_LABELS.items() if k != "none"}
            _select("Method", options, "sh_method")
            if ss["sh_method"] == "unsharp_mask":
                st.slider("Amount", 0.0, 3.0, step=0.05, key="usm_amount")
                st.slider("Radius σ", 0.5, 5.0, step=0.1, key="usm_sigma")
                st.slider("Threshold (grey levels)", 0.0, 20.0, step=0.5, key="usm_threshold",
                          help="Details weaker than this are not sharpened (protects grain).")
            else:
                st.slider("Strength", 0.0, 2.0, step=0.05, key="lap_strength")

        st.divider()
        st.button("↺ Reset settings to defaults", on_click=reset_settings, width="stretch")
    return config_from_state()
