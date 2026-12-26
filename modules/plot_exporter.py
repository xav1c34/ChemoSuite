"""
modules/plot_exporter.py — Pure-Python, thread-safe PNG (300 DPI) and SVG/PDF (Vector)
exporter for both Matplotlib and Plotly figures in ChemoSuite.
"""

from __future__ import annotations

import base64
import copy
import html
import io
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
import matplotlib.colors as mcolors
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle
import numpy as np

from modules.figure_style import copy_mpl, style_mpl


_HTML_TAG_RE = re.compile(r"<[^>]+>")
_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_RGBA_RE = re.compile(
    r"^\s*rgba?\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)(?:\s*,\s*([0-9.]+))?\s*\)\s*$",
    re.IGNORECASE,
)
_UNSAFE_FILENAME_RE = re.compile(r'[<>:"/\\|?*()%\x00-\x1f]+')
_WHITESPACE_RE = re.compile(r"\s+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")

_LINESTYLE_MAP = {
    "solid": "-",
    "dash": "--",
    "dot": ":",
    "dashdot": "-.",
    "longdash": (0, (6, 2)),
    "longdashdot": (0, (6, 2, 1, 2)),
}

_MARKER_MAP = {
    "circle": "o",
    "circle-open": "o",
    "square": "s",
    "diamond": "D",
    "cross": "+",
    "x": "x",
    "triangle-up": "^",
    "triangle-down": "v",
    "triangle-left": "<",
    "triangle-right": ">",
    "star": "*",
    "pentagon": "p",
    "hexagon": "h",
}

_PLOTLY_CMAPS = {
    "viridis": "viridis",
    "plasma": "plasma",
    "inferno": "inferno",
    "magma": "magma",
    "cividis": "cividis",
    "turbo": "turbo",
    "hot": "hot",
    "blues": "Blues",
    "reds": "Reds",
    "greens": "Greens",
    "greys": "Greys",
    "gray": "Greys",
    "grayscale": "Greys",
    "ylorrd": "YlOrRd",
    "ylgnbu": "YlGnBu",
    "teal": "GnBu",
    "tealgrn": "YlGnBu",
    "spectral": "Spectral",
    "spectral_r": "Spectral_r",
    "rdbu": "RdBu",
    "rdbu_r": "RdBu_r",
    "rdylbu": "RdYlBu",
    "rdylbu_r": "RdYlBu_r",
    "jet": "jet",
    "portland": "jet",
    "bluered": "coolwarm",
}

_DEFAULT_SERIES_COLORS = [
    "#3b82f6",
    "#10b981",
    "#f59e0b",
    "#ef4444",
    "#8b5cf6",
    "#06b6d4",
    "#ec4899",
    "#84cc16",
    "#f97316",
    "#14b8a6",
]

_QUALITATIVE_PALETTES: Dict[str, List[str]] = {
    "vivid": list(_DEFAULT_SERIES_COLORS),
    "okabe_ito": [
        "#0072B2",
        "#E69F00",
        "#009E73",
        "#D55E00",
        "#CC79A7",
        "#56B4E9",
        "#F0E442",
        "#0f172a",
    ],
    "publication": [
        "#1f77b4",
        "#d62728",
        "#2ca02c",
        "#ff7f0e",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#17becf",
    ],
}

_STREAMLIT_SEQ_DARK = ["#084594", "#1565c0", "#2196f3", "#64b5f6", "#bae6fd", "#eff6ff"]
_STREAMLIT_SEQ_LIGHT = ["#93c5fd", "#3b82f6", "#1d4ed8", "#1e3a8a"]
_STREAMLIT_SEQ_COLORS = ["#084594", "#0d57a5", "#1565c0", "#1e78d6", "#2196f3", "#42a5f5", "#64b5f6", "#90caf9", "#bae6fd", "#e3f2fd"]
_LIGHT_SENSITIVE_CMAPS = {"blues", "reds", "greens", "greys", "ylorrd", "ylgnbu", "teal", "tealgrn"}


def clean_plotly_text(text: Any) -> str:
    """Strip Plotly HTML tags/entities into plain multiline text safe for Matplotlib."""
    if text is None:
        return ""
    s = str(text)
    s = _BR_RE.sub("\n", s)
    s = _HTML_TAG_RE.sub("", s)
    s = html.unescape(s)
    lines = [_WHITESPACE_RE.sub(" ", line).strip() for line in s.splitlines()]
    return "\n".join(line for line in lines if line)


def sanitize_filename(name: Any, default: str = "chemosuite_plot", max_len: int = 80) -> str:
    """Create a filesystem-safe basename from an arbitrary chart or sample name."""
    cleaned = clean_plotly_text(name).replace("\n", " ")
    cleaned = _UNSAFE_FILENAME_RE.sub("_", cleaned)
    cleaned = _WHITESPACE_RE.sub("_", cleaned)
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("._- ")
    if not cleaned:
        return default
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("._- ")
    return cleaned or default


def snapshot_plotly_figure(fig: Any) -> Dict[str, Any]:
    """Return an immutable dictionary snapshot of a Plotly Figure or dict."""
    if isinstance(fig, dict):
        return copy.deepcopy(fig)
    if hasattr(fig, "to_dict"):
        return copy.deepcopy(fig.to_dict())
    raise TypeError(f"Unsupported figure type for Plotly snapshot: {type(fig).__name__}")


def infer_figure_filename(
    fig: Any,
    fallback: str = "chemosuite_plot",
    prefix: Optional[str] = None,
) -> str:
    """Derive a descriptive filename from figure title/axes and optional sample prefix."""
    raw_name = ""
    if isinstance(fig, dict) or hasattr(fig, "to_dict"):
        fdict = fig if isinstance(fig, dict) else fig.to_dict()
        layout = fdict.get("layout", {}) or {}
        title_obj = layout.get("title")
        if isinstance(title_obj, dict):
            raw_name = title_obj.get("text") or ""
        elif isinstance(title_obj, str):
            raw_name = title_obj

        if not clean_plotly_text(raw_name):
            y_title = ((layout.get("yaxis") or {}).get("title") or {}).get("text") or ""
            x_title = ((layout.get("xaxis") or {}).get("title") or {}).get("text") or ""
            y_clean = clean_plotly_text(y_title)
            x_clean = clean_plotly_text(x_title)
            if y_clean and x_clean:
                raw_name = f"{y_clean}_vs_{x_clean}"
            elif x_clean or y_clean:
                raw_name = x_clean or y_clean

    base = sanitize_filename(raw_name, default=fallback)
    if prefix:
        safe_prefix = sanitize_filename(prefix, default="", max_len=36)
        if safe_prefix and safe_prefix.lower() not in base.lower():
            base = f"{safe_prefix}_{base}"
            if len(base) > 96:
                base = base[:96].rstrip("._- ")
    return base


def _decode_bdata(val: Any) -> Any:
    """Decode Plotly 6/7 binary-encoded array dicts (`{'dtype', 'bdata', 'shape'}`)."""
    if isinstance(val, dict) and "bdata" in val and "dtype" in val:
        raw = base64.b64decode(val["bdata"])
        arr = np.frombuffer(raw, dtype=np.dtype(val["dtype"])).copy()
        shape_str = val.get("shape")
        if isinstance(shape_str, str) and shape_str.strip():
            dims = tuple(int(part.strip()) for part in shape_str.split(",") if part.strip())
            if dims:
                arr = arr.reshape(dims)
        return arr
    return val


def _extract_array_and_kind(vals: Any) -> Tuple[np.ndarray, bool]:
    """Decode sequence/array; return `(arr, is_numeric)` converting None to np.nan."""
    vals = _decode_bdata(vals)
    if vals is None:
        return np.array([], dtype=float), True

    if isinstance(vals, np.ndarray):
        if vals.dtype.kind in ("i", "u", "f"):
            return vals.astype(float, copy=False), True
        vals_list = vals.tolist()
    elif isinstance(vals, (list, tuple)):
        vals_list = list(vals)
    else:
        try:
            vals_list = list(vals)
        except TypeError:
            return np.array([], dtype=float), True

    if not vals_list:
        return np.array([], dtype=float), True

    out_num: List[float] = []
    saw_numeric = False
    for item in vals_list:
        if item is None:
            out_num.append(np.nan)
            continue
        if isinstance(item, (bool, np.bool_)):
            return np.asarray(vals_list, dtype=object), False
        if isinstance(item, (int, float, np.number)):
            out_num.append(float(item))
            saw_numeric = True
            continue
        try:
            out_num.append(float(item))
            saw_numeric = True
        except (TypeError, ValueError):
            return np.asarray(["" if x is None else str(x) for x in vals_list], dtype=object), False

    if not saw_numeric:
        return np.asarray(out_num, dtype=float), True
    return np.asarray(out_num, dtype=float), True


def _extract_2d_z(z_raw: Any) -> np.ndarray:
    """Decode 2D z matrix from Plotly Heatmap/Contour/Surface trace."""
    z_dec = _decode_bdata(z_raw)
    if z_dec is None:
        return np.empty((0, 0), dtype=float)
    if isinstance(z_dec, np.ndarray):
        return z_dec.astype(float, copy=False)
    rows: List[List[float]] = []
    for row in z_dec:
        row_arr, _ = _extract_array_and_kind(row)
        rows.append(row_arr.tolist())
    return np.asarray(rows, dtype=float)


def _parse_color(
    color: Any,
    default: Optional[Any] = None,
    alpha: Optional[float] = None,
) -> Optional[Tuple[float, float, float, float]]:
    """Parse CSS rgb/rgba, hex, or named colors into an RGBA tuple."""
    if color is None or color == "":
        return default
    if isinstance(color, (tuple, list)):
        try:
            rgba = mcolors.to_rgba(color)
            if alpha is not None:
                return (rgba[0], rgba[1], rgba[2], float(np.clip(alpha, 0.0, 1.0)))
            return rgba
        except Exception:
            return default

    s = str(color).strip()
    if not s:
        return default
    if s.lower() == "transparent":
        return (0.0, 0.0, 0.0, 0.0)

    match = _RGBA_RE.match(s)
    if match:
        r, g, b = float(match.group(1)), float(match.group(2)), float(match.group(3))
        a = float(match.group(4)) if match.group(4) is not None else 1.0
        if r > 1.0 or g > 1.0 or b > 1.0:
            r, g, b = r / 255.0, g / 255.0, b / 255.0
        if alpha is not None:
            a = float(alpha)
        return (
            float(np.clip(r, 0.0, 1.0)),
            float(np.clip(g, 0.0, 1.0)),
            float(np.clip(b, 0.0, 1.0)),
            float(np.clip(a, 0.0, 1.0)),
        )

    try:
        rgba = mcolors.to_rgba(s)
        if alpha is not None:
            return (rgba[0], rgba[1], rgba[2], float(np.clip(alpha, 0.0, 1.0)))
        return rgba
    except ValueError:
        return default


def _is_dark_rgba(rgba: Optional[Tuple[float, float, float, float]]) -> bool:
    if rgba is None or rgba[3] <= 0.05:
        return False
    lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
    return lum < 0.45


_STREAMLIT_SENTINEL_B_TO_IDX: Dict[int, int] = {
    **{n: n for n in range(1, 10)},
    0x10: 10,
    **{0x11 + i: 11 + i for i in range(9)},
    0x20: 20,
    **{0x21 + i: 21 + i for i in range(9)},
    0x30: 30,
}


def _streamlit_sentinel_index(rgba: Optional[Tuple[float, float, float, float]]) -> Optional[int]:
    """Return 1..30 if rgba matches Streamlit's Plotly template sentinel hex (#000001..#000030)."""
    if rgba is None:
        return None
    if rgba[0] == 0.0 and rgba[1] == 0.0:
        b_int = int(round(rgba[2] * 255.0))
        if abs(rgba[2] * 255.0 - b_int) < 0.05:
            return _STREAMLIT_SENTINEL_B_TO_IDX.get(b_int)
    return None


def _resolve_trace_color(
    color: Any,
    default: Optional[Any] = None,
    alpha: Optional[float] = None,
) -> Optional[Tuple[float, float, float, float]]:
    """Parse trace/marker/line color while translating Streamlit #000001..#00001e sentinels."""
    rgba = _parse_color(color, default=None, alpha=alpha)
    if rgba is None:
        return default
    sentinel = _streamlit_sentinel_index(rgba)
    if sentinel is not None:
        if 1 <= sentinel <= 10:
            hex_col = _DEFAULT_SERIES_COLORS[(sentinel - 1) % len(_DEFAULT_SERIES_COLORS)]
        elif 11 <= sentinel <= 20:
            hex_col = _STREAMLIT_SEQ_COLORS[(sentinel - 11) % len(_STREAMLIT_SEQ_COLORS)]
        else:
            hex_col = _DEFAULT_SERIES_COLORS[(sentinel - 21) % len(_DEFAULT_SERIES_COLORS)]
        return _parse_color(hex_col, default=default, alpha=rgba[3] if alpha is None else alpha)
    return rgba


def _resolve_cmap(colorscale: Any, reversescale: bool = False, dark_mode: bool = False) -> Any:
    """Resolve Plotly colorscale name or stop list to a Matplotlib colormap."""
    if isinstance(colorscale, (list, tuple)) and len(colorscale) > 0:
        stops: List[Tuple[float, Tuple[float, float, float, float]]] = []
        sentinel_indices: List[int] = []
        for entry in colorscale:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                pos = float(np.clip(float(entry[0]), 0.0, 1.0))
                col = _parse_color(entry[1], default=(0.5, 0.5, 0.5, 1.0))
                if col is not None:
                    s_idx = _streamlit_sentinel_index(col)
                    if s_idx is not None:
                        sentinel_indices.append(s_idx)
                    stops.append((pos, col))
        if stops:
            # Streamlit template injects #000011..#000020 (sequential) and #000021..#000030 (diverging)
            if len(sentinel_indices) == len(stops):
                if all(11 <= idx <= 20 for idx in sentinel_indices):
                    ramp = _STREAMLIT_SEQ_DARK if dark_mode else _STREAMLIT_SEQ_LIGHT
                    cmap = mcolors.LinearSegmentedColormap.from_list("streamlit_seq", ramp)
                    return cmap.reversed() if reversescale else cmap
                if all(21 <= idx <= 30 for idx in sentinel_indices):
                    cmap = matplotlib.colormaps["RdBu_r"]
                    return cmap.reversed() if reversescale else cmap

            stops.sort(key=lambda item: item[0])
            if len(stops) == 1:
                stops = [(0.0, stops[0][1]), (1.0, stops[0][1])]
            if stops[0][0] > 0.0:
                stops.insert(0, (0.0, stops[0][1]))
            if stops[-1][0] < 1.0:
                stops.append((1.0, stops[-1][1]))
            cmap = mcolors.LinearSegmentedColormap.from_list("plotly_custom", stops)
            return cmap.reversed() if reversescale else cmap

    name = str(colorscale or "viridis").strip()
    mapped = _PLOTLY_CMAPS.get(name.lower(), name)
    try:
        cmap = matplotlib.colormaps[mapped]
    except (KeyError, ValueError):
        cmap = matplotlib.colormaps["viridis"]
    return cmap.reversed() if reversescale else cmap


def _normalize_palette_name(style: Dict[str, Any]) -> str:
    pal = str(style.get("color_palette") or "auto").strip().lower()
    if pal == "grayscale":
        pal = "greys"
    if pal == "auto" and style.get("peak_color_mode") == "custom" and style.get("peak_color"):
        return "custom"
    return pal


def _get_palette_cmap(
    color_palette: str,
    peak_color: Optional[Tuple[float, float, float, float]],
    dark_mode: bool,
) -> Optional[Any]:
    """Return an override Matplotlib colormap for continuous traces, or None for 'auto'."""
    if not color_palette or color_palette == "auto":
        return None
    if color_palette == "custom":
        base = peak_color or (0.043, 0.325, 0.580, 1.0)
        r, g, b = base[0], base[1], base[2]
        if dark_mode:
            lo = (0.12 * r + 0.06, 0.12 * g + 0.08, 0.12 * b + 0.12, 1.0)
            hi = (0.45 * r + 0.55, 0.45 * g + 0.55, 0.45 * b + 0.55, 1.0)
            stops = [lo, (r, g, b, 1.0), hi]
        else:
            lo = (0.30 * r + 0.70, 0.30 * g + 0.70, 0.30 * b + 0.70, 1.0)
            hi = (0.55 * r, 0.55 * g, 0.55 * b, 1.0)
            stops = [lo, (r, g, b, 1.0), hi]
        return mcolors.LinearSegmentedColormap.from_list("custom_single_hue", stops)
    if color_palette == "okabe_ito":
        return mcolors.LinearSegmentedColormap.from_list(
            "okabe_ito_seq", ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#F0E442"]
        )
    if color_palette == "publication":
        return mcolors.LinearSegmentedColormap.from_list(
            "pub_seq", ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
        )
    if color_palette == "vivid":
        return mcolors.LinearSegmentedColormap.from_list(
            "vivid_seq", ["#3b82f6", "#06b6d4", "#10b981", "#f59e0b", "#ef4444"]
        )
    return _resolve_cmap(color_palette, dark_mode=dark_mode)


def _get_palette_series_color(
    color_palette: str,
    idx: int,
    total_series: int,
    peak_color: Optional[Tuple[float, float, float, float]],
    dark_mode: bool,
) -> Optional[Tuple[float, float, float, float]]:
    """Return an override discrete RGBA color for trace `idx`, or None for 'auto'."""
    if not color_palette or color_palette == "auto":
        return None
    if color_palette == "custom":
        return peak_color or (0.043, 0.325, 0.580, 1.0)
    if color_palette in _QUALITATIVE_PALETTES:
        pal = list(_QUALITATIVE_PALETTES[color_palette])
        if dark_mode and color_palette == "okabe_ito":
            pal[-1] = "#e2e8f0"
        return _parse_color(pal[idx % len(pal)])
    cmap = _resolve_cmap(color_palette, dark_mode=dark_mode)
    n = max(1, total_series)
    if n == 1:
        pos = (0.40 if dark_mode else 0.75) if color_palette in _LIGHT_SENSITIVE_CMAPS else 0.55
    else:
        lo = 0.22 if dark_mode else (0.35 if color_palette in _LIGHT_SENSITIVE_CMAPS else 0.15)
        hi = 0.72 if (dark_mode and color_palette in _LIGHT_SENSITIVE_CMAPS) else 0.88
        pos = float(np.linspace(lo, hi, n)[idx % n])
    return tuple(float(c) for c in cmap(pos))


def _resolve_coloraxis(trace: Dict[str, Any], layout: Dict[str, Any]) -> Dict[str, Any]:
    """Merge trace-level colorscale/colorbar properties with layout.coloraxis if referenced."""
    ca_name = trace.get("coloraxis") or (trace.get("marker") or {}).get("coloraxis")
    if isinstance(ca_name, str) and ca_name in layout:
        return layout.get(ca_name) or {}
    return {}


def _resolve_marker_colors(
    trace: Dict[str, Any],
    layout: Dict[str, Any],
    n_pts: int,
    fallback_hex: str,
    dark_mode: bool = False,
    override_cmap: Optional[Any] = None,
    override_palette: str = "auto",
    peak_color: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[Any, Optional[Any], Optional[float], Optional[float], bool, str]:
    """
    Return `(colors_or_values, cmap, vmin, vmax, showscale, cb_title)` for scatter/bar markers.
    """
    marker = trace.get("marker") or {}
    raw_color = marker.get("color")
    coloraxis = _resolve_coloraxis(trace, layout)

    colorscale = marker.get("colorscale") or coloraxis.get("colorscale")
    reversescale = bool(marker.get("reversescale", False))
    showscale = bool(marker.get("showscale") or (bool(coloraxis) and coloraxis.get("showscale", True)))
    cmin = marker.get("cmin", coloraxis.get("cmin"))
    cmax = marker.get("cmax", coloraxis.get("cmax"))
    cb_cfg = marker.get("colorbar") or coloraxis.get("colorbar") or {}
    cb_title_obj = cb_cfg.get("title")
    cb_title = clean_plotly_text(
        cb_title_obj.get("text") if isinstance(cb_title_obj, dict) else cb_title_obj
    )

    if raw_color is None:
        return _parse_color(fallback_hex), None, None, None, False, ""

    raw_color = _decode_bdata(raw_color)
    if isinstance(raw_color, str):
        return _resolve_trace_color(raw_color, default=_parse_color(fallback_hex)), None, None, None, False, ""

    if isinstance(raw_color, (list, tuple, np.ndarray)):
        arr_list = raw_color.tolist() if isinstance(raw_color, np.ndarray) else list(raw_color)
        if not arr_list:
            return _parse_color(fallback_hex), None, None, None, False, ""
        # Check if list of color strings
        if isinstance(arr_list[0], str):
            if override_palette and override_palette != "auto":
                unique_strs: Dict[str, Tuple[float, float, float, float]] = {}
                for c in arr_list:
                    key = str(c)
                    if key not in unique_strs:
                        unique_strs[key] = _resolve_trace_color(c, default=_parse_color(fallback_hex))
                total_u = len(unique_strs)
                remapped = {
                    k: _get_palette_series_color(override_palette, u_i, total_u, peak_color, dark_mode)
                    for u_i, k in enumerate(unique_strs.keys())
                }
                parsed = [remapped[str(c)] for c in arr_list]
            else:
                parsed = [_resolve_trace_color(c, default=_parse_color(fallback_hex)) for c in arr_list]
            if len(parsed) < n_pts:
                parsed = parsed + [_parse_color(fallback_hex)] * (n_pts - len(parsed))
            return parsed[:n_pts], None, None, None, False, ""
        num_vals, is_num = _extract_array_and_kind(arr_list)
        if is_num:
            if override_cmap is not None:
                cmap = override_cmap.reversed() if reversescale else override_cmap
            else:
                cmap = _resolve_cmap(colorscale or "Viridis", reversescale=reversescale, dark_mode=dark_mode)
            return num_vals, cmap, cmin, cmax, showscale, cb_title

    return _parse_color(fallback_hex), None, None, None, False, ""


def _resolve_marker_sizes(marker_size: Any, n_pts: int, default_px: float = 6.0) -> Any:
    raw = _decode_bdata(marker_size)
    if raw is None:
        return (default_px * 0.72) ** 2
    if isinstance(raw, (int, float, np.number)):
        return float(np.clip(float(raw) * 0.72, 1.5, 40.0) ** 2)
    arr, is_num = _extract_array_and_kind(raw)
    if is_num and len(arr) > 0:
        safe = np.where(np.isnan(arr), default_px, arr)
        return np.clip(safe * 0.72, 1.5, 40.0) ** 2
    return (default_px * 0.72) ** 2


def _add_colorbar(fig: Figure, mappable: Any, ax: Any, title: str, text_color: Any, edge_color: Any) -> None:
    try:
        cbar = fig.colorbar(mappable, ax=ax, pad=0.02, fraction=0.046)
        cbar.ax.tick_params(colors=text_color, labelsize=8)
        cbar.outline.set_edgecolor(edge_color)
        if title:
            cbar.set_label(title, color=text_color, fontsize=9)
    except Exception:
        pass


def _style_axis_2d(
    ax: Any,
    axis_cfg: Dict[str, Any],
    is_x: bool,
    text_color: Any,
    tick_color: Any,
    grid_color: Any,
    spine_color: Any,
    default_grid: bool = True,
    font_scale: float = 1.0,
) -> None:
    title_obj = axis_cfg.get("title")
    title_text = clean_plotly_text(title_obj.get("text") if isinstance(title_obj, dict) else title_obj)
    if title_text:
        if is_x:
            ax.set_xlabel(title_text, color=text_color, fontsize=10 * font_scale, labelpad=6, parse_math=False)
        else:
            ax.set_ylabel(title_text, color=text_color, fontsize=10 * font_scale, labelpad=6, parse_math=False)

    showgrid = default_grid and axis_cfg.get("showgrid", True)
    if showgrid:
        ax.grid(True, color=grid_color, linestyle="-", linewidth=0.6, alpha=0.8)
    else:
        ax.grid(False)

    showticks = axis_cfg.get("showticklabels", True)
    tickangle = axis_cfg.get("tickangle")
    if is_x:
        ax.tick_params(axis="x", colors=tick_color, labelsize=8.5 * font_scale, labelbottom=bool(showticks))
        if tickangle is not None and showticks:
            for lbl in ax.get_xticklabels():
                lbl.set_rotation(-float(tickangle))
                lbl.set_ha("right" if float(tickangle) < 0 else "left")
    else:
        ax.tick_params(axis="y", colors=tick_color, labelsize=8.5 * font_scale, labelleft=bool(showticks))

    for spine_name in ("top", "right", "bottom", "left"):
        if spine_name in ax.spines:
            ax.spines[spine_name].set_color(spine_color)
            ax.spines[spine_name].set_linewidth(0.8)

    if axis_cfg.get("zeroline"):
        zcol = _parse_color(axis_cfg.get("zerolinecolor"), default=spine_color)
        if is_x:
            ax.axvline(0.0, color=zcol, linewidth=0.8, zorder=1)
        else:
            ax.axhline(0.0, color=zcol, linewidth=0.8, zorder=1)


def _apply_axis_range(ax: Any, axis_cfg: Dict[str, Any], is_x: bool) -> None:
    rng = axis_cfg.get("range")
    autorange = axis_cfg.get("autorange")
    if isinstance(rng, (list, tuple)) and len(rng) == 2 and all(v is not None for v in rng):
        try:
            lo, hi = float(rng[0]), float(rng[1])
            if is_x:
                ax.set_xlim(lo, hi)
            else:
                ax.set_ylim(lo, hi)
            return
        except (TypeError, ValueError):
            pass

    if autorange == "reversed":
        if is_x:
            ax.invert_xaxis()
        else:
            ax.invert_yaxis()


def _resolve_shape_transform(ax: Any, ax2: Optional[Any], xref: str, yref: str) -> Any:
    target_ax = ax2 if (ax2 is not None and yref.startswith("y2")) else ax
    x_is_rel = xref in ("paper", "x domain", "x2 domain")
    y_is_rel = yref in ("paper", "y domain", "y2 domain")
    if not x_is_rel and not y_is_rel:
        return target_ax.transData
    if not x_is_rel and y_is_rel:
        return target_ax.get_xaxis_transform()
    if x_is_rel and not y_is_rel:
        return target_ax.get_yaxis_transform()
    return target_ax.transAxes


def _render_shapes_and_annotations(
    ax: Any,
    ax2: Optional[Any],
    layout: Dict[str, Any],
    text_color: Any,
    cat_maps: Dict[str, Dict[str, float]],
) -> None:
    def _map_coord(val: Any, axis_key: str) -> Optional[float]:
        if val is None:
            return None
        if isinstance(val, (int, float, np.number)):
            return float(val)
        cmap = cat_maps.get(axis_key, {})
        if str(val) in cmap:
            return cmap[str(val)]
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    for shape in layout.get("shapes") or []:
        stype = shape.get("type", "line")
        xref = str(shape.get("xref") or "x")
        yref = str(shape.get("yref") or "y")
        x0 = _map_coord(shape.get("x0"), "x")
        x1 = _map_coord(shape.get("x1"), "x")
        y0 = _map_coord(shape.get("y0"), "y")
        y1 = _map_coord(shape.get("y1"), "y")
        if None in (x0, x1, y0, y1):
            continue

        line_cfg = shape.get("line") or {}
        l_color = _parse_color(line_cfg.get("color"), default=text_color)
        l_width = float(line_cfg.get("width", 1.0) or 0.0)
        l_dash = _LINESTYLE_MAP.get(str(line_cfg.get("dash") or "solid"), "-")
        opacity = float(shape.get("opacity", 1.0))
        zorder = 1 if shape.get("layer") == "below" else 5
        trans = _resolve_shape_transform(ax, ax2, xref, yref)
        target_ax = ax2 if (ax2 is not None and yref.startswith("y2")) else ax

        if stype == "line":
            target_ax.plot(
                [x0, x1],
                [y0, y1],
                color=l_color,
                linewidth=max(0.5, l_width),
                linestyle=l_dash,
                alpha=opacity,
                transform=trans,
                zorder=zorder,
            )
        elif stype == "rect":
            fill_rgba = _parse_color(shape.get("fillcolor"), default=(0.0, 0.0, 0.0, 0.0))
            if fill_rgba is not None:
                fill_rgba = (fill_rgba[0], fill_rgba[1], fill_rgba[2], fill_rgba[3] * opacity)
            edge_rgba = l_color if l_width > 0 else "none"
            rect = Rectangle(
                (min(x0, x1), min(y0, y1)),
                abs(x1 - x0),
                abs(y1 - y0),
                facecolor=fill_rgba,
                edgecolor=edge_rgba,
                linewidth=l_width,
                linestyle=l_dash,
                transform=trans,
                zorder=zorder,
            )
            target_ax.add_patch(rect)
        elif stype == "circle":
            fill_rgba = _parse_color(shape.get("fillcolor"), default=(0.0, 0.0, 0.0, 0.0))
            if fill_rgba is not None:
                fill_rgba = (fill_rgba[0], fill_rgba[1], fill_rgba[2], fill_rgba[3] * opacity)
            cx = 0.5 * (x0 + x1)
            cy = 0.5 * (y0 + y1)
            rad = 0.5 * max(abs(x1 - x0), abs(y1 - y0))
            circ = Circle(
                (cx, cy),
                rad,
                facecolor=fill_rgba,
                edgecolor=l_color if l_width > 0 else "none",
                linewidth=l_width,
                transform=trans,
                zorder=zorder,
            )
            target_ax.add_patch(circ)

    for ann in layout.get("annotations") or []:
        txt = clean_plotly_text(ann.get("text"))
        if not txt:
            continue
        xref = str(ann.get("xref") or "x")
        yref = str(ann.get("yref") or "y")
        ax_val = _map_coord(ann.get("x"), "x")
        ay_val = _map_coord(ann.get("y"), "y")
        if ax_val is None or ay_val is None:
            continue

        font_cfg = ann.get("font") or {}
        f_col = _parse_color(font_cfg.get("color"), default=text_color)
        f_size = float(font_cfg.get("size") or 9.5)
        opacity = float(ann.get("opacity", 1.0))
        xanchor = str(ann.get("xanchor") or "center")
        yanchor = str(ann.get("yanchor") or "center")
        ha = {"left": "left", "right": "right", "center": "center", "auto": "center"}.get(xanchor, "center")
        va = {"top": "top", "bottom": "bottom", "middle": "center", "auto": "center"}.get(yanchor, "center")
        bg_col = _parse_color(ann.get("bgcolor"), default=None)

        trans = _resolve_shape_transform(ax, ax2, xref, yref)
        target_ax = ax2 if (ax2 is not None and yref.startswith("y2")) else ax
        bbox = dict(boxstyle="round,pad=0.2", facecolor=bg_col, edgecolor="none") if bg_col else None
        target_ax.text(
            ax_val,
            ay_val,
            txt,
            color=f_col,
            fontsize=f_size,
            alpha=opacity,
            ha=ha,
            va=va,
            transform=trans,
            bbox=bbox,
            zorder=7,
            parse_math=False,
        )


def _render_polar(
    fig: Figure,
    data: List[Dict[str, Any]],
    layout: Dict[str, Any],
    text_color: Any,
    grid_color: Any,
    color_palette: str = "auto",
    peak_override: Optional[Tuple[float, float, float, float]] = None,
    dark_mode: bool = False,
) -> None:
    ax = fig.add_subplot(111, projection="polar")
    plot_bg = _parse_color(layout.get("plot_bgcolor"), default=(0.03, 0.04, 0.07, 1.0))
    ax.set_facecolor(plot_bg)

    categories: List[str] = []
    for trace in data:
        theta = list(_decode_bdata(trace.get("theta")) or [])
        for t in theta:
            s = clean_plotly_text(t)
            if s and s not in categories:
                categories.append(s)

    n_cats = max(1, len(categories))
    cat_to_angle = {cat: (2.0 * np.pi * i) / n_cats for i, cat in enumerate(categories)}
    n_traces = max(1, len(data))

    for idx, trace in enumerate(data):
        r_vals, _ = _extract_array_and_kind(trace.get("r"))
        theta_vals = [clean_plotly_text(t) for t in (trace.get("theta") or [])]
        if len(r_vals) == 0 or len(theta_vals) == 0:
            continue
        angles = np.array([cat_to_angle.get(t, 0.0) for t in theta_vals], dtype=float)
        line_cfg = trace.get("line") or {}
        override_col = _get_palette_series_color(color_palette, idx, n_traces, peak_override, dark_mode)
        col = override_col if override_col is not None else _resolve_trace_color(
            line_cfg.get("color") or trace.get("line_color"),
            default=_parse_color(_DEFAULT_SERIES_COLORS[idx % len(_DEFAULT_SERIES_COLORS)]),
        )
        lw = float(line_cfg.get("width", 2.0))
        ls = _LINESTYLE_MAP.get(str(line_cfg.get("dash") or "solid"), "-")
        alpha = float(trace.get("opacity", 1.0))
        name = clean_plotly_text(trace.get("name")) or None

        ax.plot(angles, r_vals, color=col, linewidth=lw, linestyle=ls, alpha=alpha, label=name)
        if trace.get("fill") == "toself":
            ax.fill(angles, r_vals, color=col, alpha=min(0.25, 0.25 * alpha))

    if categories:
        ax.set_thetagrids(
            np.degrees([cat_to_angle[c] for c in categories]),
            categories,
            color=text_color,
            fontsize=8.5,
        )
    radial_cfg = (layout.get("polar") or {}).get("radialaxis") or {}
    r_rng = radial_cfg.get("range")
    if isinstance(r_rng, (list, tuple)) and len(r_rng) == 2:
        ax.set_ylim(float(r_rng[0]), float(r_rng[1]))
    ax.tick_params(axis="y", colors=text_color, labelsize=8)
    ax.grid(True, color=grid_color, linewidth=0.7)
    ax.spines["polar"].set_color(grid_color)

    if layout.get("showlegend", True):
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(
                loc="upper left",
                bbox_to_anchor=(1.08, 1.02),
                frameon=True,
                facecolor=plot_bg,
                edgecolor=grid_color,
                labelcolor=text_color,
                fontsize=8.5,
            )


def _render_pie(
    fig: Figure,
    data: List[Dict[str, Any]],
    layout: Dict[str, Any],
    paper_bg: Any,
    text_color: Any,
    color_palette: str = "auto",
    peak_override: Optional[Tuple[float, float, float, float]] = None,
    dark_mode: bool = False,
) -> None:
    ax = fig.add_subplot(111)
    trace = data[0]
    labels = [clean_plotly_text(lbl) for lbl in (trace.get("labels") or [])]
    vals, _ = _extract_array_and_kind(trace.get("values"))
    if len(vals) == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", color=text_color)
        ax.axis("off")
        return

    valid_idx = [i for i, v in enumerate(vals) if np.isfinite(v) and v > 0]
    if not valid_idx:
        ax.text(0.5, 0.5, "No positive values", ha="center", va="center", color=text_color)
        ax.axis("off")
        return

    vals_clean = [float(vals[i]) for i in valid_idx]
    labels_clean = [labels[i] if i < len(labels) else f"Item {i+1}" for i in valid_idx]

    raw_colors = (trace.get("marker") or {}).get("colors") or []
    n_slices = max(1, len(valid_idx))
    colors = []
    for k, i in enumerate(valid_idx):
        if color_palette and color_palette != "auto":
            if color_palette == "custom":
                custom_cmap = _get_palette_cmap("custom", peak_override, dark_mode=dark_mode)
                pos = 0.2 + 0.65 * (k / max(1, n_slices - 1)) if n_slices > 1 else 0.5
                colors.append(tuple(float(c) for c in custom_cmap(pos)))
            else:
                colors.append(_get_palette_series_color(color_palette, k, n_slices, peak_override, dark_mode))
        else:
            c_raw = raw_colors[i] if i < len(raw_colors) else _DEFAULT_SERIES_COLORS[k % len(_DEFAULT_SERIES_COLORS)]
            colors.append(_resolve_trace_color(c_raw, default=_parse_color(_DEFAULT_SERIES_COLORS[k % len(_DEFAULT_SERIES_COLORS)])))

    hole = float(trace.get("hole") or 0.0)
    wedge_width = max(0.15, 1.0 - hole) if hole > 0 else 1.0

    wedges, _, autotexts = ax.pie(
        vals_clean,
        labels=None,
        colors=colors,
        autopct=lambda pct: f"{pct:.1f}%" if pct >= 3.0 else "",
        pctdistance=0.78 if hole > 0 else 0.65,
        startangle=90,
        wedgeprops=dict(width=wedge_width, edgecolor=paper_bg, linewidth=1.2),
        textprops=dict(color="#ffffff", fontsize=8.5, fontweight="bold"),
    )
    for at in autotexts:
        at.set_color("#ffffff")

    total = sum(vals_clean) or 1.0
    legend_labels = [f"{lbl} ({(val / total) * 100:.1f}%)" for lbl, val in zip(labels_clean, vals_clean)]
    ax.legend(
        wedges,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        labelcolor=text_color,
        fontsize=8.5,
    )
    ax.set_aspect("equal")


def _render_3d(
    fig: Figure,
    data: List[Dict[str, Any]],
    layout: Dict[str, Any],
    paper_bg: Any,
    text_color: Any,
    grid_color: Any,
    color_palette: str = "auto",
    override_cmap: Optional[Any] = None,
    peak_override: Optional[Tuple[float, float, float, float]] = None,
    dark_mode: bool = False,
) -> None:
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(paper_bg)
    scene = layout.get("scene") or {}
    plot_bg = _parse_color((scene.get("xaxis") or {}).get("backgroundcolor"), default=(0.03, 0.04, 0.07, 1.0))

    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor(plot_bg)
        pane.set_edgecolor(grid_color)

    n_traces = max(1, len(data))
    for idx, trace in enumerate(data):
        ttype = trace.get("type")
        if ttype == "surface":
            x = _extract_2d_z(trace.get("x"))
            y = _extract_2d_z(trace.get("y"))
            z = _extract_2d_z(trace.get("z"))
            if x.size and y.size and z.size:
                if x.ndim == 1 and y.ndim == 1:
                    x, y = np.meshgrid(x, y)
                cmap = override_cmap if override_cmap is not None else _resolve_cmap(
                    trace.get("colorscale") or "Blues", dark_mode=dark_mode
                )
                alpha = float(trace.get("opacity", 0.22))
                ax.plot_surface(x, y, z, cmap=cmap, alpha=alpha, linewidth=0, antialiased=True)
        elif ttype == "scatter3d":
            x, _ = _extract_array_and_kind(trace.get("x"))
            y, _ = _extract_array_and_kind(trace.get("y"))
            z, _ = _extract_array_and_kind(trace.get("z"))
            if len(x) == 0:
                continue
            colors, cmap, vmin, vmax, _, _ = _resolve_marker_colors(
                trace,
                layout,
                len(x),
                _DEFAULT_SERIES_COLORS[idx % len(_DEFAULT_SERIES_COLORS)],
                dark_mode=dark_mode,
                override_cmap=override_cmap,
                override_palette=color_palette,
                peak_color=peak_override,
            )
            if cmap is None and isinstance(colors, tuple) and color_palette != "auto":
                override_col = _get_palette_series_color(color_palette, idx, n_traces, peak_override, dark_mode)
                if override_col is not None:
                    colors = override_col
            sizes = _resolve_marker_sizes((trace.get("marker") or {}).get("size"), len(x), default_px=7.0)
            alpha = float((trace.get("marker") or {}).get("opacity", trace.get("opacity", 0.9)))
            name = clean_plotly_text(trace.get("name")) or None
            if cmap is not None:
                ax.scatter(x, y, z, c=colors, cmap=cmap, vmin=vmin, vmax=vmax, s=sizes, alpha=alpha, label=name)
            elif isinstance(colors, tuple):
                ax.scatter(x, y, z, color=colors, s=sizes, alpha=alpha, label=name)
            else:
                ax.scatter(x, y, z, c=colors, s=sizes, alpha=alpha, label=name)
            if "text" in str(trace.get("mode") or "") and trace.get("text") is not None:
                texts = list(trace.get("text"))
                for xi, yi, zi, ti in zip(x, y, z, texts):
                    t_clean = clean_plotly_text(ti)
                    if t_clean and np.isfinite(xi) and np.isfinite(yi) and np.isfinite(zi):
                        ax.text(xi, yi, zi, f" {t_clean}", color=text_color, fontsize=7.5, parse_math=False)

    for dim, setter in (("xaxis", ax.set_xlabel), ("yaxis", ax.set_ylabel), ("zaxis", ax.set_zlabel)):
        d_cfg = scene.get(dim) or {}
        t_obj = d_cfg.get("title")
        t_txt = clean_plotly_text(t_obj.get("text") if isinstance(t_obj, dict) else t_obj)
        if t_txt:
            setter(t_txt, color=text_color, fontsize=9, parse_math=False)
    ax.tick_params(colors=text_color, labelsize=7.5)


def _apply_style_to_matplotlib(mpl_fig: Figure, style: Dict[str, Any]) -> bool:
    """Apply user-selected export style overrides to an existing Matplotlib Figure. Returns transparent flag."""
    if not style:
        return False

    theme = str(style.get("theme") or "auto").lower()
    transparent = theme == "transparent" or bool(style.get("transparent", False))
    bg_override: Optional[Tuple[float, float, float, float]] = None
    dark_mode = _is_dark_rgba(_parse_color(mpl_fig.get_facecolor(), default=(1.0, 1.0, 1.0, 1.0)))
    if transparent:
        bg_override = (0.0, 0.0, 0.0, 0.0)
        dark_mode = False
    elif theme == "light":
        bg_override = (1.0, 1.0, 1.0, 1.0)
        dark_mode = False
    elif theme == "dark":
        bg_override = (0.027, 0.039, 0.071, 1.0)
        dark_mode = True
    elif theme == "custom":
        bg_override = _parse_color(style.get("bg_color"), default=(1.0, 1.0, 1.0, 1.0))
        dark_mode = _is_dark_rgba(bg_override)

    if bg_override is not None:
        mpl_fig.patch.set_facecolor(bg_override)
        for ax in mpl_fig.axes:
            ax.set_facecolor(bg_override)
            if theme != "auto":
                fg = (0.945, 0.961, 0.976, 1.0) if dark_mode else (0.09, 0.13, 0.21, 1.0)
                sp = (1.0, 1.0, 1.0, 0.25) if dark_mode else (0.2, 0.25, 0.33, 0.5)
                ax.tick_params(colors=fg)
                ax.xaxis.label.set_color(fg)
                ax.yaxis.label.set_color(fg)
                ax.title.set_color(fg)
                for spine in ax.spines.values():
                    spine.set_color(sp)

    color_palette = _normalize_palette_name(style)
    peak_override = _parse_color(style.get("peak_color")) if style.get("peak_color") else None
    override_cmap = _get_palette_cmap(color_palette, peak_override, dark_mode=dark_mode)

    if override_cmap is not None:
        for ax in mpl_fig.axes:
            for im in ax.images:
                im.set_cmap(override_cmap)
            for col in ax.collections:
                if col.get_array() is not None:
                    col.set_cmap(override_cmap)

            # Update discrete lines/scatter/collections when user explicitly chose a palette
            non_cmap_cols = [c for c in ax.collections if c.get_array() is None]
            total_disc = len(ax.lines) + len(non_cmap_cols) + len(ax.patches)
            series_i = 0
            for ln in ax.lines:
                col = _get_palette_series_color(color_palette, series_i, max(1, total_disc), peak_override, dark_mode)
                if col is not None:
                    ln.set_color(col)
                series_i += 1
            for col_obj in non_cmap_cols:
                col = _get_palette_series_color(color_palette, series_i, max(1, total_disc), peak_override, dark_mode)
                if col is not None:
                    try:
                        col_obj.set_facecolor(col)
                    except Exception:
                        pass
                    try:
                        col_obj.set_color(col)
                    except Exception:
                        pass
                series_i += 1
            for patch in ax.patches:
                col = _get_palette_series_color(color_palette, series_i, max(1, total_disc), peak_override, dark_mode)
                if col is not None:
                    patch.set_facecolor(col)
                series_i += 1

    show_title = style.get("show_title", True)
    if not show_title:
        if getattr(mpl_fig, "_suptitle", None) is not None:
            mpl_fig._suptitle.set_visible(False)
        for ax in mpl_fig.axes:
            ax.set_title("")

    show_grid = style.get("show_grid", True)
    for ax in mpl_fig.axes:
        if not show_grid:
            ax.grid(False)
        if not style.get("show_legend", True):
            leg = ax.get_legend()
            if leg is not None:
                leg.set_visible(False)
        if not style.get("show_labels", True):
            for txt in list(ax.texts):
                txt.set_visible(False)

    return transparent


def plotly_fig_to_matplotlib(fig: Any, style: Optional[Dict[str, Any]] = None) -> Figure:
    """
    Convert any Plotly Figure (or dict snapshot) into a thread-safe Matplotlib Figure
    supporting 2D spectra, scatter/WebGL, bars, pies/donuts, heatmaps, contours,
    histograms, polar radar charts, 3D scores+surfaces, dual y-axes, shapes & annotations,
    plus optional user export style overrides.
    """
    style = style or {}
    fdict = snapshot_plotly_figure(fig)
    data: List[Dict[str, Any]] = fdict.get("data") or []
    layout: Dict[str, Any] = fdict.get("layout") or {}

    theme = str(style.get("theme") or "auto").lower()
    is_transparent = theme == "transparent" or bool(style.get("transparent", False))

    if is_transparent:
        paper_bg = (0.0, 0.0, 0.0, 0.0)
        plot_bg = (0.0, 0.0, 0.0, 0.0)
        dark_mode = False
    elif theme == "light":
        paper_bg = (1.0, 1.0, 1.0, 1.0)
        plot_bg = (1.0, 1.0, 1.0, 1.0)
        dark_mode = False
    elif theme == "dark":
        paper_bg = (0.039, 0.055, 0.090, 1.0)
        plot_bg = (0.027, 0.039, 0.071, 1.0)
        dark_mode = True
    elif theme == "custom":
        custom_bg = _parse_color(style.get("bg_color"), default=(1.0, 1.0, 1.0, 1.0))
        paper_bg = custom_bg
        plot_bg = custom_bg
        dark_mode = _is_dark_rgba(custom_bg)
    else:
        paper_bg = _parse_color(layout.get("paper_bgcolor"), default=(0.039, 0.055, 0.090, 1.0))
        plot_bg = _parse_color(layout.get("plot_bgcolor"), default=(0.027, 0.039, 0.071, 1.0))
        dark_mode = _is_dark_rgba(plot_bg) or _is_dark_rgba(paper_bg)

    font_cfg = layout.get("font") or {}
    default_text = (0.945, 0.961, 0.976, 1.0) if dark_mode else (0.09, 0.13, 0.21, 1.0)
    if theme != "auto":
        text_color = default_text
        tick_color = default_text
        grid_color = (1.0, 1.0, 1.0, 0.12) if dark_mode else (0.0, 0.0, 0.0, 0.12)
    else:
        text_color = _parse_color(font_cfg.get("color"), default=default_text)
        tick_color = _parse_color(((layout.get("xaxis") or {}).get("tickfont") or {}).get("color"), default=text_color)
        grid_color = _parse_color(
            (layout.get("xaxis") or {}).get("gridcolor"),
            default=(1.0, 1.0, 1.0, 0.10) if dark_mode else (0.0, 0.0, 0.0, 0.10),
        )
    spine_color = (1.0, 1.0, 1.0, 0.22) if dark_mode else (0.2, 0.25, 0.33, 0.45)

    color_palette = _normalize_palette_name(style)
    peak_override = (
        _parse_color(style.get("peak_color"), default=(0.043, 0.325, 0.580, 1.0))
        if color_palette == "custom"
        else None
    )
    override_cmap = _get_palette_cmap(color_palette, peak_override, dark_mode=dark_mode)

    show_title = bool(style.get("show_title", True))
    show_labels = bool(style.get("show_labels", True))
    show_legend = bool(style.get("show_legend", True))
    show_grid = bool(style.get("show_grid", True))
    font_scale = float(np.clip(float(style.get("font_scale", 1.0) or 1.0), 0.7, 1.8))
    lw_scale = float(np.clip(float(style.get("line_width_scale", 1.0) or 1.0), 0.4, 3.0))

    px_h = float(layout.get("height") or 460.0)
    fig_h = float(np.clip(px_h / 92.0, 4.2, 9.0))
    fig_w = 10.5
    mpl_fig = Figure(figsize=(fig_w, fig_h), dpi=150, facecolor=paper_bg)
    FigureCanvasAgg(mpl_fig)

    title_obj = layout.get("title")
    title_text = clean_plotly_text(title_obj.get("text") if isinstance(title_obj, dict) else title_obj) if show_title else ""

    trace_types = {str(t.get("type") or "scatter").lower() for t in data}

    if "pie" in trace_types:
        _render_pie(
            mpl_fig, data, layout, paper_bg, text_color,
            color_palette=color_palette, peak_override=peak_override, dark_mode=dark_mode,
        )
    elif "scatterpolar" in trace_types:
        _render_polar(
            mpl_fig, data, layout, text_color, grid_color,
            color_palette=color_palette, peak_override=peak_override, dark_mode=dark_mode,
        )
    elif "scatter3d" in trace_types or "surface" in trace_types:
        _render_3d(
            mpl_fig, data, layout, paper_bg, text_color, grid_color,
            color_palette=color_palette, override_cmap=override_cmap, peak_override=peak_override, dark_mode=dark_mode,
        )
    else:
        ax = mpl_fig.add_subplot(111)
        ax.set_facecolor(plot_bg)
        has_y2 = any(str(t.get("yaxis") or "y") == "y2" for t in data)
        ax2 = ax.twinx() if has_y2 else None
        if ax2 is not None:
            ax2.set_facecolor("none")

        cat_maps: Dict[str, Dict[str, float]] = {"x": {}, "y": {}}

        def _register_categories(vals: Sequence[str], axis_key: str) -> np.ndarray:
            cmap_dict = cat_maps[axis_key]
            idxs: List[float] = []
            for v in vals:
                s = clean_plotly_text(v)
                if s not in cmap_dict:
                    cmap_dict[s] = float(len(cmap_dict))
                idxs.append(cmap_dict[s])
            return np.asarray(idxs, dtype=float)

        # Render bar traces together so group/stack positions stay aligned
        bar_traces = [(idx, t) for idx, t in enumerate(data) if str(t.get("type") or "").lower() == "bar"]
        if bar_traces:
            barmode = str(layout.get("barmode") or "relative").lower()
            is_horiz = any(str(t.get("orientation") or "v").lower() == "h" for _, t in bar_traces)
            n_bar_traces = len(bar_traces)

            # Determine unified category axis when categorical
            cat_key = "y" if is_horiz else "x"
            for _, bt in bar_traces:
                raw_cat = bt.get("y" if is_horiz else "x")
                arr_c, is_num_c = _extract_array_and_kind(raw_cat)
                if not is_num_c:
                    _register_categories(arr_c, cat_key)

            pos_cum: Dict[int, float] = {}
            neg_cum: Dict[int, float] = {}
            is_grouped = barmode == "group" and n_bar_traces > 1
            base_width = 0.72
            group_w = (base_width / n_bar_traces) if is_grouped else base_width

            for b_i, (t_idx, bt) in enumerate(bar_traces):
                target_ax = ax2 if (ax2 is not None and bt.get("yaxis") == "y2") else ax
                raw_x = bt.get("x")
                raw_y = bt.get("y")
                x_arr, x_num = _extract_array_and_kind(raw_x)
                y_arr, y_num = _extract_array_and_kind(raw_y)

                if is_horiz:
                    pos_vals = y_arr if y_num else _register_categories(y_arr, "y")
                    len_vals = x_arr if x_num else np.zeros(len(pos_vals))
                else:
                    pos_vals = x_arr if x_num else _register_categories(x_arr, "x")
                    len_vals = y_arr if y_num else np.zeros(len(pos_vals))

                if len(pos_vals) == 0:
                    continue

                if is_grouped:
                    offset = (b_i - (n_bar_traces - 1) / 2.0) * group_w
                    draw_pos = pos_vals + offset
                    starts = np.zeros_like(len_vals, dtype=float)
                elif barmode in ("stack", "relative"):
                    draw_pos = pos_vals
                    starts = np.zeros_like(len_vals, dtype=float)
                    for k, (pv, lv) in enumerate(zip(pos_vals, len_vals)):
                        if not np.isfinite(lv):
                            continue
                        bucket = int(round(pv * 1000))
                        if lv >= 0:
                            starts[k] = pos_cum.get(bucket, 0.0)
                            pos_cum[bucket] = starts[k] + lv
                        else:
                            starts[k] = neg_cum.get(bucket, 0.0)
                            neg_cum[bucket] = starts[k] + lv
                else:
                    draw_pos = pos_vals
                    starts = np.zeros_like(len_vals, dtype=float)

                # Adjust bar width for numeric x-coordinates
                bar_w = group_w
                # A peak list may contain almost coincident masses. Honour the
                # explicit trace width instead of shrinking every bar to that gap.
                if isinstance(bt.get("width"), (int, float)):
                    bar_w = bt["width"]
                elif ((is_horiz and y_num) or (not is_horiz and x_num)) and len(np.unique(pos_vals)) > 1:
                    diffs = np.diff(np.sort(np.unique(pos_vals)))
                    min_step = float(np.min(diffs)) if len(diffs) else 1.0
                    bar_w = min_step * (0.72 / n_bar_traces if is_grouped else 0.72)

                colors, cmap, vmin, vmax, showscale, cb_title = _resolve_marker_colors(
                    bt,
                    layout,
                    len(pos_vals),
                    _DEFAULT_SERIES_COLORS[t_idx % len(_DEFAULT_SERIES_COLORS)],
                    dark_mode=dark_mode,
                    override_cmap=override_cmap,
                    override_palette=color_palette,
                    peak_color=peak_override,
                )
                if cmap is not None and isinstance(colors, np.ndarray):
                    c_lo = float(np.nanmin(colors)) if vmin is None else float(vmin)
                    c_hi = float(np.nanmax(colors)) if vmax is None else float(vmax)
                    norm = mcolors.Normalize(vmin=c_lo, vmax=c_hi if c_hi > c_lo else c_lo + 1.0)
                    bar_colors = [cmap(norm(v)) if np.isfinite(v) else (0.5, 0.5, 0.5, 1.0) for v in colors]
                elif color_palette != "auto" and isinstance(colors, tuple):
                    bar_colors = _get_palette_series_color(
                        color_palette, b_i, max(1, n_bar_traces), peak_override, dark_mode
                    ) or colors
                elif peak_override is not None:
                    bar_colors = peak_override
                else:
                    bar_colors = colors

                alpha = float(bt.get("opacity", 0.9 if barmode == "overlay" else 1.0))
                name = clean_plotly_text(bt.get("name")) or None

                if is_horiz:
                    target_ax.barh(draw_pos, len_vals, left=starts, height=bar_w, color=bar_colors, alpha=alpha, label=name, zorder=3)
                else:
                    target_ax.bar(draw_pos, len_vals, bottom=starts, width=bar_w, color=bar_colors, alpha=alpha, label=name, zorder=3)

                if showscale and cmap is not None and isinstance(colors, np.ndarray):
                    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
                    sm.set_array([])
                    _add_colorbar(mpl_fig, sm, target_ax, cb_title, text_color, spine_color)

                # Bar text labels
                raw_txt = _decode_bdata(bt.get("text")) if show_labels else None
                if raw_txt is not None:
                    txt_vals = raw_txt.tolist() if isinstance(raw_txt, np.ndarray) else list(raw_txt)
                    for dp, st_v, lv, tv in zip(draw_pos, starts, len_vals, txt_vals):
                        if not np.isfinite(lv):
                            continue
                        if isinstance(tv, (int, float, np.number)):
                            lbl = f"{float(tv):.1f}%" if "%" in str(bt.get("texttemplate") or "") else f"{float(tv):.2f}"
                        else:
                            lbl = clean_plotly_text(tv)
                        if not lbl:
                            continue
                        if is_horiz:
                            target_ax.text(st_v + lv, dp, f" {lbl}", va="center", ha="left", color=text_color, fontsize=7.5, zorder=5, parse_math=False)
                        else:
                            target_ax.text(dp, st_v + lv, lbl, va="bottom", ha="center", color=text_color, fontsize=7.5, zorder=5, parse_math=False)

        # Render remaining 2D traces in order
        non_bar_traces = [t for t in data if str(t.get("type") or "scatter").lower() != "bar"]
        n_non_bar = max(1, len(non_bar_traces))
        non_bar_i = 0
        for idx, trace in enumerate(data):
            ttype = str(trace.get("type") or "scatter").lower()
            if ttype == "bar":
                continue

            cur_nb_i = non_bar_i
            non_bar_i += 1
            target_ax = ax2 if (ax2 is not None and trace.get("yaxis") == "y2") else ax
            fallback_hex = _DEFAULT_SERIES_COLORS[idx % len(_DEFAULT_SERIES_COLORS)]
            override_series_col = (
                _get_palette_series_color(color_palette, cur_nb_i, n_non_bar, peak_override, dark_mode)
                if color_palette != "auto"
                else None
            )
            name = clean_plotly_text(trace.get("name")) or None
            if trace.get("showlegend") is False:
                name = None

            if ttype in ("scatter", "scattergl"):
                x_raw, x_num = _extract_array_and_kind(trace.get("x"))
                y_raw, y_num = _extract_array_and_kind(trace.get("y"))
                if len(x_raw) == 0 or len(y_raw) == 0:
                    continue
                x_vals = x_raw if x_num else _register_categories(x_raw, "x")
                y_vals = y_raw if y_num else _register_categories(y_raw, "y")

                mode = str(trace.get("mode") or "lines")
                alpha = float(trace.get("opacity", 1.0))
                line_cfg = trace.get("line") or {}
                l_col = (
                    override_series_col
                    if override_series_col is not None
                    else _resolve_trace_color(line_cfg.get("color"), default=_parse_color(fallback_hex))
                )
                l_w = float(line_cfg.get("width", 1.6)) * lw_scale
                l_dash = _LINESTYLE_MAP.get(str(line_cfg.get("dash") or "solid"), "-")

                has_lines = "lines" in mode
                has_markers = "markers" in mode
                has_text = "text" in mode and show_labels

                if has_lines:
                    target_ax.plot(
                        x_vals,
                        y_vals,
                        color=l_col,
                        linewidth=l_w,
                        linestyle=l_dash,
                        alpha=alpha,
                        label=name if not has_markers else None,
                        zorder=3,
                    )
                    if trace.get("fill") == "tozeroy":
                        fill_col = (
                            override_series_col
                            if override_series_col is not None
                            else _resolve_trace_color(trace.get("fillcolor"), default=l_col)
                        )
                        target_ax.fill_between(x_vals, 0.0, y_vals, color=fill_col, alpha=min(0.35, alpha * 0.45), zorder=2)

                if has_markers:
                    marker_cfg = trace.get("marker") or {}
                    m_colors, m_cmap, m_vmin, m_vmax, m_showscale, m_cb_title = _resolve_marker_colors(
                        trace,
                        layout,
                        len(x_vals),
                        fallback_hex,
                        dark_mode=dark_mode,
                        override_cmap=override_cmap,
                        override_palette=color_palette,
                        peak_color=peak_override,
                    )
                    if m_cmap is None and isinstance(m_colors, tuple) and override_series_col is not None:
                        m_colors = override_series_col
                    m_sizes = _resolve_marker_sizes(marker_cfg.get("size"), len(x_vals))
                    m_sym = _MARKER_MAP.get(str(marker_cfg.get("symbol") or "circle"), "o")
                    m_alpha = float(marker_cfg.get("opacity", alpha))
                    m_line = marker_cfg.get("line") or {}
                    raw_edge = _parse_color(m_line.get("color"), default=None)
                    edge_w = float(m_line.get("width", 0.0)) if raw_edge is not None else 0.0
                    edge_col = raw_edge if (edge_w > 0.0 and m_sym not in ("+", "x")) else None

                    if m_cmap is not None:
                        sc = target_ax.scatter(
                            x_vals,
                            y_vals,
                            c=m_colors,
                            cmap=m_cmap,
                            vmin=m_vmin,
                            vmax=m_vmax,
                            s=m_sizes,
                            marker=m_sym,
                            alpha=m_alpha,
                            edgecolors=edge_col,
                            linewidths=edge_w,
                            label=name,
                            zorder=4,
                        )
                        if m_showscale:
                            _add_colorbar(mpl_fig, sc, target_ax, m_cb_title, text_color, spine_color)
                    elif isinstance(m_colors, tuple):
                        target_ax.scatter(
                            x_vals,
                            y_vals,
                            color=m_colors,
                            s=m_sizes,
                            marker=m_sym,
                            alpha=m_alpha,
                            edgecolors=edge_col,
                            linewidths=edge_w,
                            label=name,
                            zorder=4,
                        )
                    else:
                        target_ax.scatter(
                            x_vals,
                            y_vals,
                            c=m_colors,
                            s=m_sizes,
                            marker=m_sym,
                            alpha=m_alpha,
                            edgecolors=edge_col,
                            linewidths=edge_w,
                            label=name,
                            zorder=4,
                        )

                if has_text and trace.get("text") is not None:
                    txt_seq = _decode_bdata(trace.get("text"))
                    txt_list = txt_seq.tolist() if isinstance(txt_seq, np.ndarray) else list(txt_seq)
                    tfont = trace.get("textfont") or {}
                    t_col = _parse_color(tfont.get("color"), default=text_color)
                    t_sz = float(tfont.get("size") or 8.5)
                    tpos = str(trace.get("textposition") or "top center").lower()
                    va = "bottom" if "top" in tpos else ("top" if "bottom" in tpos else "center")
                    ha = "left" if "right" in tpos else ("right" if "left" in tpos else "center")
                    for xv, yv, tv in zip(x_vals, y_vals, txt_list):
                        tc = clean_plotly_text(tv)
                        if tc and np.isfinite(xv) and np.isfinite(yv):
                            target_ax.annotate(
                                tc,
                                (xv, yv),
                                xytext=(3 if ha == "left" else (-3 if ha == "right" else 0), 4 if va == "bottom" else (-4 if va == "top" else 0)),
                                textcoords="offset points",
                                ha=ha,
                                va=va,
                                color=t_col,
                                fontsize=t_sz,
                                zorder=6,
                                parse_math=False,
                            )

            elif ttype == "histogram":
                x_raw, x_num = _extract_array_and_kind(trace.get("x"))
                if x_num and len(x_raw) > 0:
                    clean_x = x_raw[np.isfinite(x_raw)]
                    if len(clean_x) > 0:
                        m_col = (
                            override_series_col
                            if override_series_col is not None
                            else _resolve_trace_color((trace.get("marker") or {}).get("color"), default=_parse_color(fallback_hex))
                        )
                        nbins = trace.get("nbinsx")
                        target_ax.hist(clean_x, bins=int(nbins) if nbins else "auto", color=m_col, edgecolor=paper_bg, alpha=0.85, label=name, zorder=3)

            elif ttype in ("heatmap", "contour"):
                z_mat = _extract_2d_z(trace.get("z"))
                if z_mat.size == 0:
                    continue
                coloraxis = _resolve_coloraxis(trace, layout)
                cscale = trace.get("colorscale") or coloraxis.get("colorscale") or "Viridis"
                reversescale = bool(trace.get("reversescale", False))
                if override_cmap is not None:
                    cmap = override_cmap.reversed() if reversescale else override_cmap
                else:
                    cmap = _resolve_cmap(cscale, reversescale=reversescale, dark_mode=dark_mode)
                zmin = trace.get("zmin", coloraxis.get("cmin"))
                zmax = trace.get("zmax", coloraxis.get("cmax"))
                alpha = float(trace.get("opacity", 1.0))
                showscale = trace.get("showscale")
                if showscale is None:
                    showscale = bool(coloraxis.get("showscale", True)) if coloraxis else True
                cb_cfg = trace.get("colorbar") or coloraxis.get("colorbar") or {}
                cb_t = cb_cfg.get("title")
                cb_title = clean_plotly_text(cb_t.get("text") if isinstance(cb_t, dict) else cb_t)

                x_raw, x_num = _extract_array_and_kind(trace.get("x"))
                y_raw, y_num = _extract_array_and_kind(trace.get("y"))
                ny, nx = z_mat.shape

                if ttype == "contour":
                    xg = x_raw if (x_num and len(x_raw) == nx) else np.arange(nx, dtype=float)
                    yg = y_raw if (y_num and len(y_raw) == ny) else np.arange(ny, dtype=float)
                    z_masked = np.ma.masked_invalid(z_mat)
                    if np.ma.count(z_masked) > 0:
                        z_span = float(np.ma.max(z_masked) - np.ma.min(z_masked))
                        if z_span > 1e-12:
                            cf = target_ax.contourf(xg, yg, z_masked, levels=24, cmap=cmap, vmin=zmin, vmax=zmax, alpha=alpha, zorder=2)
                            c_cfg = trace.get("contours") or {}
                            if c_cfg.get("showlabels") or c_cfg.get("coloring") == "lines":
                                cs = target_ax.contour(xg, yg, z_masked, levels=10, colors="white", linewidths=0.6, alpha=0.45, zorder=3)
                                if c_cfg.get("showlabels"):
                                    target_ax.clabel(cs, inline=True, fontsize=7, fmt="%.1f")
                        else:
                            cf = target_ax.imshow(
                                z_masked,
                                cmap=cmap,
                                vmin=zmin,
                                vmax=zmax,
                                alpha=alpha,
                                aspect="auto",
                                origin="lower",
                                extent=[float(np.min(xg)), float(np.max(xg)), float(np.min(yg)), float(np.max(yg))],
                                zorder=2,
                            )
                        if showscale:
                            _add_colorbar(mpl_fig, cf, target_ax, cb_title, text_color, spine_color)
                else:
                    if x_num and y_num and len(x_raw) == nx and len(y_raw) == ny and nx > 1 and ny > 1:
                        z_plot = z_mat
                        x_plot = x_raw
                        y_plot = y_raw
                        if x_plot[-1] < x_plot[0]:
                            x_plot = x_plot[::-1]
                            z_plot = z_plot[:, ::-1]
                        if y_plot[-1] < y_plot[0]:
                            y_plot = y_plot[::-1]
                            z_plot = z_plot[::-1, :]
                        dx = abs(float(x_plot[1] - x_plot[0])) * 0.5
                        dy = abs(float(y_plot[1] - y_plot[0])) * 0.5
                        extent = [float(x_plot[0]) - dx, float(x_plot[-1]) + dx, float(y_plot[0]) - dy, float(y_plot[-1]) + dy]
                        im = target_ax.imshow(
                            np.ma.masked_invalid(z_plot),
                            cmap=cmap,
                            vmin=zmin,
                            vmax=zmax,
                            alpha=alpha,
                            aspect="auto",
                            origin="lower",
                            extent=extent,
                            interpolation="bilinear" if trace.get("zsmooth") else "nearest",
                            zorder=2,
                        )
                    else:
                        if not x_num and len(x_raw) == nx:
                            _register_categories(x_raw, "x")
                        if not y_num and len(y_raw) == ny:
                            _register_categories(y_raw, "y")
                        im = target_ax.imshow(
                            np.ma.masked_invalid(z_mat),
                            cmap=cmap,
                            vmin=zmin,
                            vmax=zmax,
                            alpha=alpha,
                            aspect="auto",
                            origin="lower",
                            zorder=2,
                        )
                        if len(x_raw) == nx:
                            x_labels = [clean_plotly_text(v) for v in x_raw]
                            target_ax.set_xticks(np.arange(nx))
                            target_ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=7.5)
                        if len(y_raw) == ny:
                            y_labels = [clean_plotly_text(v) for v in y_raw]
                            target_ax.set_yticks(np.arange(ny))
                            target_ax.set_yticklabels(y_labels, fontsize=7.5)

                        if trace.get("texttemplate"):
                            z_valid = z_mat[np.isfinite(z_mat)]
                            z_mid = 0.5 * (float(np.min(z_valid)) + float(np.max(z_valid))) if z_valid.size else 0.0
                            for r_i in range(ny):
                                for c_i in range(nx):
                                    zv = z_mat[r_i, c_i]
                                    if np.isfinite(zv):
                                        txt_cell = f"{int(round(zv))}" if float(zv).is_integer() else f"{zv:.2f}"
                                        tcol_cell = "#ffffff" if zv > z_mid else "#0f172a"
                                        target_ax.text(c_i, r_i, txt_cell, ha="center", va="center", color=tcol_cell, fontsize=9, fontweight="bold", zorder=4, parse_math=False)

                    if showscale:
                        _add_colorbar(mpl_fig, im, target_ax, cb_title, text_color, spine_color)

        # Categorical tick labels if not already set by heatmap
        if cat_maps["x"] and "heatmap" not in trace_types:
            inv_x = sorted(cat_maps["x"].items(), key=lambda kv: kv[1])
            ax.set_xticks([pos for _, pos in inv_x])
            ax.set_xticklabels([lbl for lbl, _ in inv_x], rotation=25 if len(inv_x) > 4 else 0, ha="right" if len(inv_x) > 4 else "center")
        if cat_maps["y"] and "heatmap" not in trace_types:
            inv_y = sorted(cat_maps["y"].items(), key=lambda kv: kv[1])
            ax.set_yticks([pos for _, pos in inv_y])
            ax.set_yticklabels([lbl for lbl, _ in inv_y])

        x_cfg = layout.get("xaxis") or {}
        y_cfg = layout.get("yaxis") or {}
        _apply_axis_range(ax, x_cfg, is_x=True)
        _apply_axis_range(ax, y_cfg, is_x=False)
        _style_axis_2d(ax, x_cfg, True, text_color, tick_color, grid_color, spine_color, default_grid=show_grid, font_scale=font_scale)
        _style_axis_2d(ax, y_cfg, False, text_color, tick_color, grid_color, spine_color, default_grid=show_grid, font_scale=font_scale)
        if not show_grid:
            ax.grid(False)

        if ax2 is not None:
            y2_cfg = layout.get("yaxis2") or {}
            _apply_axis_range(ax2, y2_cfg, is_x=False)
            y2_title = y2_cfg.get("title")
            y2_txt = clean_plotly_text(y2_title.get("text") if isinstance(y2_title, dict) else y2_title)
            if y2_txt:
                ax2.set_ylabel(y2_txt, color=text_color, fontsize=10 * font_scale, labelpad=6, parse_math=False)
            ax2.tick_params(axis="y", colors=tick_color, labelsize=8.5 * font_scale)
            for sname in ("top", "right", "bottom", "left"):
                if sname in ax2.spines:
                    ax2.spines[sname].set_color(spine_color)

        shapes_layout = layout if show_labels else {**layout, "annotations": []}
        _render_shapes_and_annotations(ax, ax2, shapes_layout, text_color, cat_maps)

        # Legend
        if show_legend and layout.get("showlegend", True):
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels() if ax2 is not None else ([], [])
            handles, labels = h1 + h2, l1 + l2
            if handles:
                dedup_h, dedup_l = [], []
                seen = set()
                for h, l in zip(handles, labels):
                    if l not in seen:
                        seen.add(l)
                        dedup_h.append(h)
                        dedup_l.append(l)
                if len(dedup_h) <= 12:
                    ax.legend(
                        dedup_h,
                        dedup_l,
                        loc="best",
                        frameon=True,
                        facecolor=paper_bg if not is_transparent else (1.0, 1.0, 1.0, 0.8),
                        edgecolor=spine_color,
                        labelcolor=text_color,
                        fontsize=8 * font_scale,
                    )

    if title_text:
        mpl_fig.suptitle(title_text, color=text_color, fontsize=12 * font_scale, fontweight="bold", y=0.98, parse_math=False)

    try:
        mpl_fig.tight_layout(rect=[0, 0, 1, 0.94 if title_text else 1.0])
    except Exception:
        pass
    return mpl_fig


def export_figure_bytes(
    fig: Any,
    fmt: str = "png",
    dpi: int = 300,
    style: Optional[Dict[str, Any]] = None,
) -> bytes:
    """
    Export a Matplotlib or Plotly figure to PNG (custom DPI) or SVG or PDF bytes,
    applying optional ExportStyle overrides (background, peak color, labels, legend, grid).
    """
    fmt_norm = fmt.strip().lower()
    if fmt_norm not in ("png", "svg", "pdf"):
        raise ValueError(f"Unsupported export format '{fmt}'. Expected 'png', 'svg' or 'pdf'.")

    style = dict(style or {})
    mode = style.get("plot_mode")
    if mode and style.get("theme", "auto") == "auto":
        style["theme"] = "light" if mode == "publication" else "dark"
    if hasattr(fig, "savefig"):
        mpl_fig = copy_mpl(fig)
        transparent = _apply_style_to_matplotlib(mpl_fig, style)
    elif isinstance(fig, dict) or hasattr(fig, "to_dict"):
        mpl_fig = plotly_fig_to_matplotlib(fig, style=style)
        transparent = style.get("theme") == "transparent" or bool(style.get("transparent"))
    else:
        raise TypeError(f"Unsupported figure object of type {type(fig).__name__}")

    if mode:
        style_mpl(mpl_fig, style, exporting=True)
    fixed_width = mode == "publication" and style.get("width_mm")
    buf = io.BytesIO()
    mpl_fig.savefig(
        buf, format=fmt_norm, dpi=dpi if fmt_norm == "png" else 150,
        bbox_inches=None if fixed_width else "tight",
        transparent=transparent, edgecolor="none",
        facecolor="none" if transparent else mpl_fig.get_facecolor(),
    )
    return buf.getvalue()
