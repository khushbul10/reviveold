"""Reusable Streamlit UI pieces: styling, image grids, comparison slider, mask editor."""

from __future__ import annotations

import base64
import html
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from modules.mask_processing import overlay_mask, validate_mask
from modules.preprocessing import resize_to_fit
from utils.image_export import to_display_rgb

APP_CSS = """
<style>
:root {
  --ro-accent: #b5651d;
  --ro-accent-soft: rgba(181, 101, 29, 0.12);
  --ro-border: rgba(128, 128, 128, 0.25);
}
.block-container { padding-top: 1.6rem; max-width: 1400px; }
.ro-hero { display:flex; align-items:baseline; gap:0.8rem; flex-wrap:wrap; margin-bottom:0.2rem; }
.ro-hero h1 { font-family: Georgia, 'Times New Roman', serif; font-size:2.3rem; margin:0; letter-spacing:0.5px; }
.ro-hero h1 span { color: var(--ro-accent); }
.ro-hero p { margin:0; opacity:0.75; font-size:1.05rem; }
.ro-badge { display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.78rem;
            background: var(--ro-accent-soft); color: var(--ro-accent); border:1px solid var(--ro-accent); }
.ro-card { border:1px solid var(--ro-border); border-radius:12px; padding:0.9rem 1rem; margin-bottom:0.6rem; }
.ro-card h4 { margin:0 0 0.3rem 0; font-size:0.95rem; }
.ro-step { font-size:0.85rem; opacity:0.8; }
div[data-testid="stImageCaption"], .stImage figcaption { text-align:center; }
</style>
"""


def inject_css() -> None:
    st.markdown(APP_CSS, unsafe_allow_html=True)


def header() -> None:
    st.markdown(
        """
        <div class="ro-hero">
          <h1>Revive<span>Old</span></h1>
          <p>Old Photograph Restoration Studio</p>
          <span class="ro-badge">Classical DIP · no AI models</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_image(image: np.ndarray, caption: str = "", container=None) -> None:
    """Display an OpenCV image (BGR/gray/mask) with correct colours."""
    target = container or st
    target.image(to_display_rgb(image), caption=caption, width="stretch")


def image_grid(items: Sequence[Tuple[str, Optional[np.ndarray]]], columns: int = 3) -> None:
    """Show (caption, image) pairs in a responsive grid; ``None`` images are skipped."""
    items = [(c, im) for c, im in items if im is not None]
    for start in range(0, len(items), columns):
        cols = st.columns(columns)
        for col, (caption, img) in zip(cols, items[start:start + columns]):
            show_image(img, caption, col)


def _to_data_uri(image: np.ndarray, max_side: int = 1400) -> Tuple[str, int, int]:
    small, _ = resize_to_fit(image, max_side)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("Could not encode preview image.")
    h, w = small.shape[:2]
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii"), w, h


def comparison_slider(before: np.ndarray, after: np.ndarray, height_hint: int = 620,
                      labels: Tuple[str, str] = ("Before", "After")) -> None:
    """Interactive before/after slider (pure HTML/CSS/JS, no extra package)."""
    uri_b, w, h = _to_data_uri(before)
    uri_a, _, _ = _to_data_uri(after)
    aspect = h / w
    height = int(min(height_hint, 900 * aspect)) + 50
    lb, la = (html.escape(x) for x in labels)
    markup = f"""
    <div id="wrap" style="position:relative; width:100%; max-width:{int((height-50)/aspect)}px; margin:0 auto;
         aspect-ratio:{w}/{h}; overflow:hidden; border-radius:10px; user-select:none; touch-action:none;">
      <img src="{uri_a}" style="position:absolute; inset:0; width:100%; height:100%; object-fit:contain;" draggable="false">
      <div id="clip" style="position:absolute; inset:0; width:50%; overflow:hidden;">
        <img id="bimg" src="{uri_b}" style="position:absolute; top:0; left:0; height:100%; object-fit:contain;" draggable="false">
      </div>
      <div id="bar" style="position:absolute; top:0; bottom:0; left:50%; width:3px; background:#fff;
           box-shadow:0 0 6px rgba(0,0,0,.6); transform:translateX(-1px);"></div>
      <div id="knob" style="position:absolute; top:50%; left:50%; width:34px; height:34px; border-radius:50%;
           background:#fff; transform:translate(-50%,-50%); box-shadow:0 0 6px rgba(0,0,0,.5);
           display:flex; align-items:center; justify-content:center; font:16px sans-serif; color:#555;">⇔</div>
      <span style="position:absolute; left:10px; top:10px; background:rgba(0,0,0,.55); color:#fff;
           padding:2px 8px; border-radius:6px; font:13px sans-serif;">{lb}</span>
      <span style="position:absolute; right:10px; top:10px; background:rgba(0,0,0,.55); color:#fff;
           padding:2px 8px; border-radius:6px; font:13px sans-serif;">{la}</span>
    </div>
    <script>
      const wrap = document.getElementById('wrap'), clip = document.getElementById('clip');
      const bar = document.getElementById('bar'), knob = document.getElementById('knob');
      const bimg = document.getElementById('bimg');
      function size() {{ bimg.style.width = wrap.clientWidth + 'px'; }}
      function setPos(x) {{
        const r = wrap.getBoundingClientRect();
        let p = Math.min(Math.max((x - r.left) / r.width, 0), 1) * 100;
        clip.style.width = p + '%'; bar.style.left = p + '%'; knob.style.left = p + '%';
      }}
      let drag = false;
      wrap.addEventListener('pointerdown', e => {{ drag = true; wrap.setPointerCapture(e.pointerId); setPos(e.clientX); }});
      wrap.addEventListener('pointermove', e => {{ if (drag) setPos(e.clientX); }});
      wrap.addEventListener('pointerup', () => drag = false);
      window.addEventListener('resize', size); size();
    </script>
    """
    components.html(markup, height=height)


# --------------------------------------------------------------------------- #
# Mask editor
# --------------------------------------------------------------------------- #
ADD_COLOR = "rgba(255, 40, 40, 0.75)"
ERASE_COLOR = "rgba(40, 120, 255, 0.75)"
CANVAS_MAX_SIDE = 760


def canvas_background(image: np.ndarray, auto_mask: Optional[np.ndarray]) -> Tuple[Image.Image, float]:
    """Display-size background for the canvas: photo + auto mask in amber."""
    base = image if auto_mask is None else overlay_mask(image, auto_mask, color=(0, 190, 255), alpha=0.6)
    small, scale = resize_to_fit(base, CANVAS_MAX_SIDE)
    return Image.fromarray(to_display_rgb(small)), scale


def masks_from_canvas(image_data: Optional[np.ndarray], full_shape: Sequence[int]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Convert canvas RGBA strokes into full-resolution add / erase masks.

    The canvas renders strokes in drawing order, so a pixel's *visible*
    colour already reflects the last stroke over it: red-dominant pixels are
    "add damage", blue-dominant pixels are "erase". Masks are resized to the
    original resolution with nearest-neighbour interpolation.
    """
    if image_data is None or image_data.ndim != 3 or image_data.shape[2] < 4:
        return None, None
    rgba = image_data.astype(np.int16)
    painted = rgba[:, :, 3] > 40
    if not painted.any():
        return None, None
    red, blue = rgba[:, :, 0], rgba[:, :, 2]
    add = np.where(painted & (red > blue), 255, 0).astype(np.uint8)
    erase = np.where(painted & (blue >= red), 255, 0).astype(np.uint8)
    h, w = int(full_shape[0]), int(full_shape[1])
    add = cv2.resize(add, (w, h), interpolation=cv2.INTER_NEAREST)
    erase = cv2.resize(erase, (w, h), interpolation=cv2.INTER_NEAREST)
    return (add if add.any() else None), (erase if erase.any() else None)


def metric_cards(values: Dict[str, str], columns: int = 4) -> None:
    cols = st.columns(columns)
    for i, (k, v) in enumerate(values.items()):
        cols[i % columns].metric(k, v)
