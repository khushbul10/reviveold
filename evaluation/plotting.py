"""Shared Matplotlib chart helpers (experiments + Streamlit evaluation tab).

Design rules: categorical colours are assigned in a fixed order and follow
the entity (method), not its rank; one y-axis per chart; recessive grid;
text in neutral inks; value labels only where they aid reading.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Validated categorical palette (light surface), fixed order.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e6e6e6"
SURFACE = "#ffffff"


def color_map(entities: Sequence[str]) -> Dict[str, str]:
    """Stable entity -> colour mapping (first-seen order, never cycled past 8)."""
    mapping: Dict[str, str] = {}
    for name in entities:
        if name not in mapping:
            idx = len(mapping)
            mapping[name] = SERIES_COLORS[idx] if idx < len(SERIES_COLORS) else "#9c9c9c"
    return mapping


def _style_axes(ax, title: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT_PRIMARY, pad=10, fontweight="bold")
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=10)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.yaxis.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)


def grouped_bar_chart(
    df: pd.DataFrame,
    group_col: str,
    series_col: str,
    value_col: str,
    title: str,
    ylabel: str,
    value_fmt: str = "{:.2f}",
    colors: Optional[Dict[str, str]] = None,
    figsize=(8.5, 4.2),
):
    """Grouped bars: x = ``group_col``, one bar per ``series_col`` value."""
    groups = list(dict.fromkeys(df[group_col]))
    series = list(dict.fromkeys(df[series_col]))
    colors = colors or color_map(series)
    fig, ax = plt.subplots(figsize=figsize, facecolor=SURFACE)
    n = max(len(series), 1)
    width = min(0.8 / n, 0.28)
    x = np.arange(len(groups))
    for i, s in enumerate(series):
        vals = []
        for g in groups:
            sel = df[(df[group_col] == g) & (df[series_col] == s)][value_col]
            vals.append(float(sel.mean()) if len(sel) else np.nan)
        pos = x + (i - (n - 1) / 2) * (width + 0.02)
        bars = ax.bar(pos, vals, width=width, color=colors[s], label=str(s), edgecolor=SURFACE, linewidth=1)
        if len(groups) * n <= 16:
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    ax.annotate(value_fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()),
                                xytext=(0, 3), textcoords="offset points", ha="center",
                                fontsize=7.5, color=TEXT_SECONDARY)
    ax.set_xticks(x)
    ax.set_xticklabels([str(g) for g in groups])
    _style_axes(ax, title, ylabel)
    if n >= 2:
        ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY, ncol=min(n, 4),
                  loc="upper left", bbox_to_anchor=(0, -0.1))
    fig.tight_layout()
    return fig


def bar_chart(labels: List[str], values: List[float], title: str, ylabel: str,
              value_fmt: str = "{:.2f}", color: str = SERIES_COLORS[0], figsize=(7, 3.6)):
    """Single-series bar chart (no legend - the title names the series)."""
    fig, ax = plt.subplots(figsize=figsize, facecolor=SURFACE)
    bars = ax.bar(range(len(labels)), values, width=0.55, color=color, edgecolor=SURFACE)
    for b, v in zip(bars, values):
        if np.isfinite(v):
            ax.annotate(value_fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=TEXT_SECONDARY)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    _style_axes(ax, title, ylabel)
    fig.tight_layout()
    return fig


def line_chart(df: pd.DataFrame, x_col: str, y_col: str, series_col: Optional[str], title: str,
               ylabel: str, xlabel: str, figsize=(7, 3.8)):
    """Line chart for parameter sweeps (2px lines, 8px markers)."""
    fig, ax = plt.subplots(figsize=figsize, facecolor=SURFACE)
    if series_col:
        series = list(dict.fromkeys(df[series_col]))
        colors = color_map(series)
        for s in series:
            d = df[df[series_col] == s].groupby(x_col, as_index=False)[y_col].mean()
            ax.plot(d[x_col], d[y_col], marker="o", markersize=6, linewidth=2, color=colors[s], label=str(s))
        if len(series) >= 2:
            ax.legend(frameon=False, fontsize=9)
    else:
        d = df.groupby(x_col, as_index=False)[y_col].mean()
        ax.plot(d[x_col], d[y_col], marker="o", markersize=6, linewidth=2, color=SERIES_COLORS[0])
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY, fontsize=10)
    _style_axes(ax, title, ylabel)
    fig.tight_layout()
    return fig


def histogram_figure(images: Dict[str, np.ndarray], title: str = "Luminance histogram", figsize=(7, 3.2)):
    """Overlayed luminance histograms (e.g. before vs after)."""
    import cv2

    fig, ax = plt.subplots(figsize=figsize, facecolor=SURFACE)
    colors = color_map(list(images.keys()))
    for name, img in images.items():
        lum = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
        hist = cv2.calcHist([lum], [0], None, [256], [0, 256]).ravel()
        hist = hist / max(hist.sum(), 1)
        ax.plot(np.arange(256), hist, color=colors[name], linewidth=2, label=name)
        ax.fill_between(np.arange(256), hist, color=colors[name], alpha=0.12)
    ax.set_xlim(0, 255)
    ax.set_xlabel("Intensity (L*)", color=TEXT_SECONDARY, fontsize=10)
    _style_axes(ax, title, "Fraction of pixels")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig
