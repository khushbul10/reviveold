"""Session-state defaults and helpers for the Streamlit app.

Every sidebar widget is bound to a session-state key listed in
``WIDGET_DEFAULTS``. Initialising the keys once (instead of passing
``value=`` to widgets) lets callbacks such as *Apply suggested settings*
or *Reset settings* change widget values safely, and keeps the user's
choices across reruns.
"""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from modules.damage_detection import DetectionConfig

_DET = DetectionConfig()

WIDGET_DEFAULTS: Dict[str, Any] = {
    # Noise removal
    "noise_enabled": True,
    "noise_method": "median",
    "median_ksize": 3,
    "gauss_ksize": 5,
    "gauss_sigma": 1.0,
    "bil_d": 7,
    "bil_sigma_color": 40.0,
    "bil_sigma_space": 7.0,
    # Damage detection
    "det_enabled": True,
    "det_bright": _DET.detect_bright_spots,
    "det_dark": _DET.detect_dark_spots,
    "det_horizontal": _DET.detect_horizontal_scratches,
    "det_vertical": _DET.detect_vertical_scratches,
    "det_diagonal": _DET.detect_diagonal_scratches,
    "det_threshold_method": _DET.threshold_method,
    "det_min_contrast": float(_DET.min_contrast),
    "det_texture_weight": float(_DET.texture_weight),
    "det_sigma_k": float(_DET.sigma_k),
    "det_pre_blur": _DET.pre_blur,
    "det_spot_kernel": _DET.spot_kernel_size,
    "det_spot_max_area": _DET.spot_max_area,
    "det_spot_scale": float(_DET.spot_threshold_scale),
    "det_scratch_width": _DET.scratch_max_width,
    "det_scratch_length": _DET.scratch_min_length,
    "det_angle_tol": float(_DET.angle_tolerance),
    "det_hysteresis": float(_DET.hysteresis_ratio),
    "det_protect_edges": _DET.protect_edges,
    # Mask refinement
    "ref_enabled": True,
    "ref_min_area": 3,
    "ref_close": 3,
    "ref_dilate": 3,
    # Inpainting
    "inp_enabled": True,
    "inp_method": "telea",
    "inp_radius": 3,
    # Contrast
    "con_enabled": True,
    "con_method": "clahe",
    "clahe_clip": 2.0,
    "clahe_tile": 8,
    "gamma_value": 0.8,
    "gamma_auto": False,
    "stretch_low": 1.0,
    "stretch_high": 99.0,
    # Colour
    "col_enabled": False,
    "col_method": "gray_world",
    "col_strength": 0.8,
    "col_percentile": 99.0,
    # Sharpening
    "sh_enabled": True,
    "sh_method": "unsharp_mask",
    "usm_amount": 0.7,
    "usm_sigma": 1.5,
    "usm_threshold": 3.0,
    "lap_strength": 0.4,
}

APP_DEFAULTS: Dict[str, Any] = {
    "original": None,          # np.ndarray, never modified
    "file_name": None,
    "file_hash": None,
    "reference": None,         # optional clean reference (np.ndarray)
    "reference_name": None,
    "manual_add": None,        # full-resolution masks from the editor
    "manual_erase": None,
    "canvas_version": 0,       # bump to clear the drawing canvas
    "results": None,           # output dict of restore_image
    "results_signature": None,
    "analysis": None,
    "method_comparison": None,
    "self_test": None,
    "upload_error": None,
}


def init_state() -> None:
    """Initialise all session-state keys exactly once."""
    for key, value in {**WIDGET_DEFAULTS, **APP_DEFAULTS}.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_settings() -> None:
    """Callback: restore every sidebar widget to its default value."""
    for key, value in WIDGET_DEFAULTS.items():
        st.session_state[key] = value


def clear_restoration(keep_image: bool = True) -> None:
    """Callback: drop results/masks; optionally also forget the photograph."""
    for key in ("manual_add", "manual_erase", "results", "results_signature", "analysis",
                "method_comparison", "self_test"):
        st.session_state[key] = None
    st.session_state["canvas_version"] = st.session_state.get("canvas_version", 0) + 1
    if not keep_image:
        for key in ("original", "file_name", "file_hash", "reference", "reference_name", "upload_error",
                    "last_upload_hash"):
            st.session_state[key] = None
        st.session_state["uploader_version"] = st.session_state.get("uploader_version", 0) + 1


def apply_suggestions(suggestions: Dict[str, Any]) -> None:
    """Callback: copy degradation-analysis suggestions into the widgets."""
    ss = st.session_state
    noise = suggestions.get("noise", {})
    if noise:
        ss["noise_enabled"] = bool(noise.get("enabled", False))
        method = noise.get("method")
        params = noise.get("params", {})
        if method:
            ss["noise_method"] = method
        if method == "median" and "ksize" in params:
            ss["median_ksize"] = int(params["ksize"])
        if method == "bilateral":
            ss["bil_d"] = int(params.get("diameter", ss["bil_d"]))
            ss["bil_sigma_color"] = float(params.get("sigma_color", ss["bil_sigma_color"]))
            ss["bil_sigma_space"] = float(params.get("sigma_space", ss["bil_sigma_space"]))
    con = suggestions.get("contrast", {})
    if con:
        ss["con_enabled"] = bool(con.get("enabled", True))
        method = con.get("method")
        params = con.get("params", {})
        if method:
            ss["con_method"] = method
        if method == "clahe":
            ss["clahe_clip"] = float(params.get("clip_limit", ss["clahe_clip"]))
            ss["clahe_tile"] = int(params.get("tile_grid_size", ss["clahe_tile"]))
        elif method == "gamma":
            ss["gamma_value"] = float(params.get("gamma", ss["gamma_value"]))
            ss["gamma_auto"] = False
        elif method == "contrast_stretching":
            ss["stretch_low"] = float(params.get("low_percentile", ss["stretch_low"]))
            ss["stretch_high"] = float(params.get("high_percentile", ss["stretch_high"]))
    col = suggestions.get("color", {})
    if col:
        ss["col_enabled"] = bool(col.get("enabled", False))
        if col.get("method"):
            ss["col_method"] = col["method"]
        if "strength" in col.get("params", {}):
            ss["col_strength"] = float(col["params"]["strength"])
    sh = suggestions.get("sharpening", {})
    if sh:
        ss["sh_enabled"] = bool(sh.get("enabled", True))
        if sh.get("method"):
            ss["sh_method"] = sh["method"]
        p = sh.get("params", {})
        ss["usm_amount"] = float(p.get("amount", ss["usm_amount"]))
        ss["usm_sigma"] = float(p.get("sigma", ss["usm_sigma"]))
