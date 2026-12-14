"""
views/common.py — Shared GUI utilities and chart wrappers for ChemoSuite Pro.
"""

import io
import os
import tempfile
from typing import Optional, Dict, Any
import numpy as np
import pandas as pd
import streamlit as st

try:
    from modules.project_io import safe_spectrum_name
except ImportError:
    from project_io import safe_spectrum_name

try:
    from modules.plot_exporter import (
        export_figure_bytes,
        infer_figure_filename,
        sanitize_filename,
        snapshot_plotly_figure,
    )
except ImportError:
    from plot_exporter import (
        export_figure_bytes,
        infer_figure_filename,
        sanitize_filename,
        snapshot_plotly_figure,
    )


_FALLBACK_DL_SEQ = 0


def _next_download_seq() -> int:
    """Return a deterministic per-script-run sequence number for unique download keys."""
    global _FALLBACK_DL_SEQ
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        ctx = get_script_run_ctx()
        if ctx is not None:
            seq = getattr(ctx, "_chemosuite_plot_dl_seq", 0) + 1
            setattr(ctx, "_chemosuite_plot_dl_seq", seq)
            return seq
    except Exception:
        pass
    _FALLBACK_DL_SEQ += 1
    return _FALLBACK_DL_SEQ


def _supports_deferred_download() -> bool:
    """Return True if the installed Streamlit release supports callable `data` in st.download_button."""
    doc = (getattr(st.download_button, "__doc__", "") or "").lower()
    return "deferred" in doc or "if a callable is passed" in doc


# ==============================================================================
# РЕЖИМ РАЗВЁРТЫВАНИЯ И ХРАНИЛИЩЕ ФАЙЛОВ
# ==============================================================================
# Локальный режим (CHEMOSUITE_LOCAL_MODE=1) — для запуска на своём компьютере:
# постоянная папка user_spectra/ и импорт спектров из локальных каталогов.
# По умолчанию (веб-хостинг) каждая сессия получает изолированную временную папку,
# а доступ к файловой системе сервера по введённому пути отключён.
LOCAL_MODE = os.getenv("CHEMOSUITE_LOCAL_MODE", "").strip().lower() in ("1", "true", "yes", "on")
PERSISTENT_STORAGE_DIR = "user_spectra"


def get_storage_dir() -> str:
    """Каталог для файлов спектров текущей сессии."""
    if LOCAL_MODE:
        os.makedirs(PERSISTENT_STORAGE_DIR, exist_ok=True)
        return PERSISTENT_STORAGE_DIR
    s_dir = st.session_state.get("_chemo_storage_dir")
    if not s_dir or not os.path.isdir(s_dir):
        s_dir = tempfile.mkdtemp(prefix="chemosuite_")
        st.session_state["_chemo_storage_dir"] = s_dir
    return s_dir


def storage_path(name: Any) -> str:
    """Безопасный путь к файлу внутри хранилища сессии (без выхода за его пределы)."""
    base = os.path.realpath(get_storage_dir())
    path = os.path.realpath(os.path.join(base, safe_spectrum_name(name)))
    if os.path.commonpath([base, path]) != base:
        raise ValueError(f"Unsafe file name: {name!r}")
    return path


def remove_stored_file(path: Any) -> None:
    """Удаляет файл, только если он лежит внутри хранилища текущей сессии."""
    if not path:
        return
    base = os.path.realpath(get_storage_dir())
    real = os.path.realpath(str(path))
    try:
        inside = os.path.commonpath([base, real]) == base
    except ValueError:  # разные диски в Windows
        inside = False
    if inside and os.path.isfile(real):
        try:
            os.remove(real)
        except OSError:
            pass


def st_df(data, **kwargs):
    """Render modern styled DataFrame with automatic responsive column sizing."""
    if isinstance(data, pd.DataFrame):
        col_cfg = kwargs.get("column_config")
        if col_cfg is None:
            col_cfg = {}
        else:
            col_cfg = dict(col_cfg)
        for col in data.columns:
            if col not in col_cfg:
                col_s = str(col).lower()
                if any(k in col_s for k in ["origin", "генезис", "эколог", "desc", "описан", "status", "статус", "name", "назван", "smiles", "pathway", "trans"]):
                    col_cfg[col] = st.column_config.TextColumn(width="large")
                elif pd.api.types.is_string_dtype(data[col]) or pd.api.types.is_object_dtype(data[col]):
                    max_len = data[col].astype(str).str.len().max() if len(data) > 0 else 0
                    if max_len > 35:
                        col_cfg[col] = st.column_config.TextColumn(width="large")
                    elif max_len > 15:
                        col_cfg[col] = st.column_config.TextColumn(width="medium")
        if col_cfg:
            kwargs["column_config"] = col_cfg
    try:
        return st.dataframe(data, width="stretch", **kwargs)
    except TypeError:
        return st.dataframe(data, use_container_width=True, **kwargs)


def apply_instrument_theme(fig):
    """
    Applies unified Apple Pro Scientific / Deep OLED Black theme to any Plotly figure.
    Overrides legacy hardcoded 'white' backgrounds and light grey gridlines with
    deep obsidian glass surfaces, crisp typography, and luminous instrumental accents.
    """
    if fig is None:
        return fig

    dark_paper = "#0a0e17"
    dark_plot = "#070a12"
    text_color = "#f1f5f9"
    grid_color = "rgba(255, 255, 255, 0.08)"
    zeroline_color = "rgba(255, 255, 255, 0.16)"

    try:
        layout = getattr(fig, "layout", None)
        if layout is not None:
            # Normalize backgrounds
            p_bg = str(getattr(layout, "plot_bgcolor", "") or "").lower()
            pap_bg = str(getattr(layout, "paper_bgcolor", "") or "").lower()
            if p_bg in ["white", "#ffffff", "#fff", "rgb(255,255,255)", "rgb(255, 255, 255)", "rgba(255,255,255,1)"] or not p_bg:
                fig.layout.plot_bgcolor = dark_plot
            if pap_bg in ["white", "#ffffff", "#fff", "rgb(255,255,255)", "rgb(255, 255, 255)", "rgba(255,255,255,1)"] or not pap_bg:
                fig.layout.paper_bgcolor = dark_paper

            # Typography
            fig.layout.font = dict(
                family="Plus Jakarta Sans, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
                color=text_color,
                size=12,
            )

            # Hoverlabel styling
            fig.layout.hoverlabel = dict(
                bgcolor="#0f172a",
                bordercolor="rgba(59, 130, 246, 0.6)",
                font=dict(
                    family="JetBrains Mono, SFMono-Regular, monospace",
                    color="#f8fafc",
                    size=12,
                ),
            )

            # Update axes
            for ax_attr in ["xaxis", "yaxis", "xaxis2", "yaxis2", "xaxis3", "yaxis3", "xaxis4", "yaxis4"]:
                if hasattr(layout, ax_attr):
                    ax = getattr(layout, ax_attr)
                    if ax:
                        ax_gc = str(getattr(ax, "gridcolor", "") or "").lower()
                        if ax_gc in ["#f1f3f5", "white", "#ffffff", "#eee", "#f0f0f0", "grey", "gray"] or not ax_gc:
                            ax.gridcolor = grid_color
                        ax.zerolinecolor = zeroline_color
                        ax.linecolor = grid_color
                        ax.tickfont = dict(color="#94a3b8", size=11)

            # Update 3D Scenes if any
            for scene_attr in ["scene", "scene2", "scene3"]:
                if hasattr(layout, scene_attr):
                    sc = getattr(layout, scene_attr)
                    if sc:
                        for dim in ["xaxis", "yaxis", "zaxis"]:
                            if hasattr(sc, dim):
                                sax = getattr(sc, dim)
                                if sax:
                                    sax.backgroundcolor = dark_plot
                                    sax.gridcolor = grid_color
                                    sax.showbackground = True
    except Exception:
        pass

    return fig


def _render_download_button(
    label: str,
    data: Any,
    file_name: str,
    mime: str,
    key: str,
) -> None:
    """Invoke st.download_button safely across Streamlit versions without triggering page reruns."""
    btn_kwargs: Dict[str, Any] = {
        "label": label,
        "data": data,
        "file_name": file_name,
        "mime": mime,
        "key": key,
    }
    try:
        st.download_button(**btn_kwargs, on_click="ignore", width="content")
    except TypeError:
        try:
            st.download_button(**btn_kwargs, on_click="ignore")
        except TypeError:
            if callable(data):
                btn_kwargs["data"] = data()
            st.download_button(**btn_kwargs)


DEFAULT_EXPORT_STYLE: Dict[str, Any] = {
    "export_format": "both",
    "dpi": 300,
    "theme": "auto",
    "bg_color": "#ffffff",
    "color_palette": "auto",
    "peak_color_mode": "auto",
    "peak_color": "#0b5394",
    "show_labels": True,
    "show_legend": True,
    "show_grid": True,
    "show_title": True,
    "font_scale": 1.0,
    "line_width_scale": 1.0,
}

EXPORT_THEME_OPTIONS = ["auto", "light", "dark", "transparent", "custom"]
EXPORT_PALETTE_OPTIONS = [
    "auto",
    "viridis",
    "plasma",
    "inferno",
    "magma",
    "turbo",
    "cividis",
    "blues",
    "ylorrd",
    "ylgnbu",
    "spectral_r",
    "rdbu_r",
    "okabe_ito",
    "publication",
    "greys",
    "custom",
]


def _get_theme_labels(is_ru: bool) -> Dict[str, str]:
    return {
        "auto": "Как на экране" if is_ru else "Match Screen",
        "light": "Белый (публикация)" if is_ru else "White (Publication)",
        "dark": "Тёмный (OLED)" if is_ru else "Dark (OLED)",
        "transparent": "Прозрачный фон" if is_ru else "Transparent",
        "custom": "Свой цвет фона" if is_ru else "Custom Background",
    }


def _get_palette_labels(is_ru: bool) -> Dict[str, str]:
    return {
        "auto": "Авто (цвета графика)" if is_ru else "Auto (Chart colors)",
        "viridis": "Viridis (контрастная)" if is_ru else "Viridis (Perceptual)",
        "plasma": "Plasma (фиолетово-жёлтая)" if is_ru else "Plasma",
        "inferno": "Inferno (тёплая огненная)" if is_ru else "Inferno",
        "magma": "Magma",
        "turbo": "Turbo (яркая радужная)" if is_ru else "Turbo (Vivid)",
        "cividis": "Cividis (для печати/дальтоников)" if is_ru else "Cividis (Colorblind-safe)",
        "blues": "Blues (синий градиент)" if is_ru else "Blues (Blue gradient)",
        "ylorrd": "YlOrRd (жёлто-красная)" if is_ru else "YlOrRd (Yellow-Red)",
        "ylgnbu": "YlGnBu (сине-зелёная)" if is_ru else "YlGnBu (Blue-Green)",
        "spectral_r": "Spectral (спектральная)" if is_ru else "Spectral (Rainbow)",
        "rdbu_r": "RdBu (сине-красная)" if is_ru else "RdBu (Diverging)",
        "okabe_ito": "Okabe-Ito (научная дискретная)" if is_ru else "Okabe-Ito (Scientific)",
        "publication": "Classic Publication (академ.)" if is_ru else "Classic Publication",
        "greys": "Оттенки серого (ЧБ)" if is_ru else "Grayscale (B&W)",
        "custom": "Свой цвет пиков/градиента" if is_ru else "Custom color",
    }


def _get_palette_short_label(palette_key: str, is_ru: bool) -> str:
    short_map = {
        "auto": "Авто" if is_ru else "Auto",
        "viridis": "Viridis",
        "plasma": "Plasma",
        "inferno": "Inferno",
        "magma": "Magma",
        "turbo": "Turbo",
        "cividis": "Cividis",
        "blues": "Blues",
        "ylorrd": "YlOrRd",
        "ylgnbu": "YlGnBu",
        "spectral_r": "Spectral",
        "rdbu_r": "RdBu",
        "okabe_ito": "Okabe-Ito",
        "publication": "Classic",
        "greys": "ЧБ" if is_ru else "B&W",
        "custom": "Свой" if is_ru else "Custom",
    }
    return short_map.get(str(palette_key or "auto").lower(), str(palette_key))


def get_export_style() -> Dict[str, Any]:
    """Return active spectrum/diagram export style settings from st.session_state."""
    saved = st.session_state.get("plot_export_style")
    if isinstance(saved, dict):
        merged = {**DEFAULT_EXPORT_STYLE, **saved}
        if "color_palette" not in saved and merged.get("peak_color_mode") == "custom":
            merged["color_palette"] = "custom"
        return merged
    return dict(DEFAULT_EXPORT_STYLE)


def render_export_settings_panel(lang: str = "ru") -> Dict[str, Any]:
    """Render sidebar expander for customizing spectrum/diagram download format & styling."""
    is_ru = (lang or "ru").lower() == "ru"
    cur = get_export_style()

    exp_title = "🎨 Настройки скачивания графиков" if is_ru else "🎨 Plot Export Settings"
    with st.expander(exp_title, expanded=False):
        fmt_options = ["both", "png", "svg"]
        fmt_labels = {
            "both": "PNG + SVG (оба)" if is_ru else "PNG + SVG (Both)",
            "png": "Только PNG" if is_ru else "PNG only",
            "svg": "Только SVG (вектор)" if is_ru else "SVG only (Vector)",
        }
        cur_fmt = cur["export_format"] if cur["export_format"] in fmt_options else "both"
        export_format = st.selectbox(
            "Формат скачивания" if is_ru else "Download format",
            fmt_options,
            index=fmt_options.index(cur_fmt),
            format_func=lambda k: fmt_labels[k],
            key="export_cfg_format",
        )

        dpi = int(cur.get("dpi", 300))
        if export_format in ("both", "png"):
            dpi_opts = [150, 300, 600]
            cur_dpi = dpi if dpi in dpi_opts else 300
            dpi = st.select_slider(
                "Разрешение PNG (DPI)" if is_ru else "PNG Resolution (DPI)",
                options=dpi_opts,
                value=cur_dpi,
                key="export_cfg_dpi",
            )

        theme_labels = _get_theme_labels(is_ru)
        cur_theme = cur["theme"] if cur["theme"] in EXPORT_THEME_OPTIONS else "auto"
        theme = st.selectbox(
            "Фон изображения" if is_ru else "Background",
            EXPORT_THEME_OPTIONS,
            index=EXPORT_THEME_OPTIONS.index(cur_theme),
            format_func=lambda k: theme_labels[k],
            key="export_cfg_theme",
        )

        bg_color = cur.get("bg_color", "#ffffff")
        if theme == "custom":
            bg_color = st.color_picker(
                "Цвет фона" if is_ru else "Background color",
                value=str(bg_color),
                key="export_cfg_bg_color",
            )

        pal_labels = _get_palette_labels(is_ru)
        cur_pal = str(cur.get("color_palette") or "auto").lower()
        if cur_pal not in EXPORT_PALETTE_OPTIONS:
            cur_pal = "custom" if cur.get("peak_color_mode") == "custom" else "auto"
        color_palette = st.selectbox(
            "Цветовая схема / палитра" if is_ru else "Color palette",
            EXPORT_PALETTE_OPTIONS,
            index=EXPORT_PALETTE_OPTIONS.index(cur_pal),
            format_func=lambda k: pal_labels[k],
            key="export_cfg_palette",
        )
        peak_color_mode = "custom" if color_palette == "custom" else "auto"

        peak_color = cur.get("peak_color", "#0b5394")
        if color_palette == "custom":
            peak_color = st.color_picker(
                "Цвет пиков/линий" if is_ru else "Peak/line color",
                value=str(peak_color),
                key="export_cfg_peak_color",
            )

        c_opt1, c_opt2 = st.columns(2)
        with c_opt1:
            show_labels = st.checkbox(
                "Подписи" if is_ru else "Labels",
                value=bool(cur.get("show_labels", True)),
                key="export_cfg_labels",
            )
            show_grid = st.checkbox(
                "Сетка" if is_ru else "Grid",
                value=bool(cur.get("show_grid", True)),
                key="export_cfg_grid",
            )
        with c_opt2:
            show_legend = st.checkbox(
                "Легенда" if is_ru else "Legend",
                value=bool(cur.get("show_legend", True)),
                key="export_cfg_legend",
            )
            show_title = st.checkbox(
                "Заголовок" if is_ru else "Title",
                value=bool(cur.get("show_title", True)),
                key="export_cfg_title",
            )

        line_width_scale = st.slider(
            "Толщина линий" if is_ru else "Line width",
            min_value=0.5,
            max_value=2.5,
            value=float(cur.get("line_width_scale", 1.0)),
            step=0.1,
            key="export_cfg_lw",
        )
        font_scale = st.slider(
            "Масштаб шрифта" if is_ru else "Font scale",
            min_value=0.8,
            max_value=1.5,
            value=float(cur.get("font_scale", 1.0)),
            step=0.05,
            key="export_cfg_font",
        )

        updated = {
            "export_format": export_format,
            "dpi": dpi,
            "theme": theme,
            "bg_color": bg_color,
            "color_palette": color_palette,
            "peak_color_mode": peak_color_mode,
            "peak_color": peak_color,
            "show_labels": show_labels,
            "show_legend": show_legend,
            "show_grid": show_grid,
            "show_title": show_title,
            "font_scale": font_scale,
            "line_width_scale": line_width_scale,
        }
        st.session_state["plot_export_style"] = updated
        return updated


def st_plotly(
    fig,
    download: bool = True,
    filename: Optional[str] = None,
    lang: Optional[str] = None,
    download_key: Optional[str] = None,
    **kwargs,
):
    """Render interactive Plotly chart with modern instrument ergonomics and PNG/SVG download buttons."""
    fig = apply_instrument_theme(fig)
    style = get_export_style()
    dpi = int(style.get("dpi", 300))
    resolved_filename = sanitize_filename(
        filename if filename else infer_figure_filename(fig),
        default="chemosuite_chart",
    )
    config = {
        "scrollZoom": True,
        "displayModeBar": True,
        "displaylogo": False,
        "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        "toImageButtonOptions": {
            "format": "png",
            "filename": resolved_filename,
            "scale": max(1, min(4, round(dpi / 100))),
        },
    }
    try:
        chart_res = st.plotly_chart(fig, width="stretch", config=config, **kwargs)
    except TypeError:
        chart_res = st.plotly_chart(fig, use_container_width=True, config=config, **kwargs)

    if download and fig is not None:
        active_lang = lang or st.session_state.get("lang", "ru")
        get_plot_download_buttons(
            fig,
            base_filename=resolved_filename,
            lang=active_lang,
            key_prefix=download_key,
        )
    return chart_res


def _next_chart_slot_key(safe_base: str, key_prefix: Optional[str] = None) -> str:
    """Return a stable per-chart slot key across Streamlit reruns."""
    slot_id = f"{key_prefix}_{safe_base}" if key_prefix else safe_base
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        ctx = get_script_run_ctx()
        if ctx is not None:
            counts = getattr(ctx, "_chemosuite_plot_slot_counts", None)
            if counts is None:
                counts = {}
                setattr(ctx, "_chemosuite_plot_slot_counts", counts)
            occ = counts.get(slot_id, 0) + 1
            counts[slot_id] = occ
            return f"{slot_id}_{occ}"
    except Exception:
        pass
    return f"{slot_id}_{_next_download_seq()}"


def _can_render_inline_popover() -> bool:
    """Return True inside a live Streamlit session or when st.popover is explicitly mocked in tests."""
    popover_fn = getattr(st, "popover", None)
    if popover_fn is None:
        return False
    if getattr(type(popover_fn), "__module__", "").startswith("unittest.mock"):
        return True
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


def _resolve_inline_plot_style(base_style: Dict[str, Any], slot_key: str) -> Dict[str, Any]:
    """Merge per-chart inline color/background overrides from st.session_state over global export style."""
    merged = dict(base_style)
    try:
        ss = st.session_state
        pal_val = ss.get(f"dl_pal_{slot_key}", "__global__")
        if pal_val in EXPORT_PALETTE_OPTIONS:
            merged["color_palette"] = pal_val
            merged["peak_color_mode"] = "custom" if pal_val == "custom" else "auto"
        pcol_val = ss.get(f"dl_pcol_{slot_key}")
        if isinstance(pcol_val, str) and pcol_val:
            merged["peak_color"] = pcol_val
        thm_val = ss.get(f"dl_thm_{slot_key}", "__global__")
        if thm_val in EXPORT_THEME_OPTIONS:
            merged["theme"] = thm_val
        bgcol_val = ss.get(f"dl_bgcol_{slot_key}")
        if isinstance(bgcol_val, str) and bgcol_val:
            merged["bg_color"] = bgcol_val
    except Exception:
        pass
    return merged


def _render_inline_style_popover(
    base_style: Dict[str, Any],
    active_style: Dict[str, Any],
    slot_key: str,
    is_ru: bool,
) -> None:
    """Render compact per-chart color palette & background selector popover next to download buttons."""
    pal_short = _get_palette_short_label(str(active_style.get("color_palette") or "auto"), is_ru)
    pop_label = f"🎨 Цвет: {pal_short}" if is_ru else f"🎨 Color: {pal_short}"

    pal_labels = _get_palette_labels(is_ru)
    global_pal = str(base_style.get("color_palette") or "auto")
    global_pal_lbl = pal_labels.get(global_pal, global_pal)
    pal_opts = ["__global__"] + EXPORT_PALETTE_OPTIONS
    pal_fmt = {
        "__global__": f"Общая ({global_pal_lbl})" if is_ru else f"Global ({global_pal_lbl})",
        **pal_labels,
    }

    theme_labels = _get_theme_labels(is_ru)
    global_thm = str(base_style.get("theme") or "auto")
    global_thm_lbl = theme_labels.get(global_thm, global_thm)
    thm_opts = ["__global__"] + EXPORT_THEME_OPTIONS
    thm_fmt = {
        "__global__": f"Общий ({global_thm_lbl})" if is_ru else f"Global ({global_thm_lbl})",
        **theme_labels,
    }

    with st.popover(pop_label):
        try:
            cur_pal_sel = st.session_state.get(f"dl_pal_{slot_key}", "__global__")
        except Exception:
            cur_pal_sel = "__global__"
        if cur_pal_sel not in pal_opts:
            cur_pal_sel = "__global__"
        pal_sel = st.selectbox(
            "Цветовая палитра" if is_ru else "Color palette",
            pal_opts,
            index=pal_opts.index(cur_pal_sel),
            format_func=lambda k: pal_fmt.get(k, k),
            key=f"dl_pal_{slot_key}",
        )
        eff_pal = global_pal if pal_sel == "__global__" else pal_sel
        if eff_pal == "custom":
            try:
                cur_pcol = st.session_state.get(
                    f"dl_pcol_{slot_key}", str(active_style.get("peak_color", "#0b5394"))
                )
            except Exception:
                cur_pcol = str(active_style.get("peak_color", "#0b5394"))
            st.color_picker(
                "Цвет пиков / градиента" if is_ru else "Peak / tint color",
                value=str(cur_pcol),
                key=f"dl_pcol_{slot_key}",
            )

        try:
            cur_thm_sel = st.session_state.get(f"dl_thm_{slot_key}", "__global__")
        except Exception:
            cur_thm_sel = "__global__"
        if cur_thm_sel not in thm_opts:
            cur_thm_sel = "__global__"
        thm_sel = st.selectbox(
            "Фон изображения" if is_ru else "Background",
            thm_opts,
            index=thm_opts.index(cur_thm_sel),
            format_func=lambda k: thm_fmt.get(k, k),
            key=f"dl_thm_{slot_key}",
        )
        eff_thm = global_thm if thm_sel == "__global__" else thm_sel
        if eff_thm == "custom":
            try:
                cur_bgcol = st.session_state.get(
                    f"dl_bgcol_{slot_key}", str(active_style.get("bg_color", "#ffffff"))
                )
            except Exception:
                cur_bgcol = str(active_style.get("bg_color", "#ffffff"))
            st.color_picker(
                "Цвет фона" if is_ru else "Background color",
                value=str(cur_bgcol),
                key=f"dl_bgcol_{slot_key}",
            )


def get_plot_download_buttons(
    fig,
    base_filename: str,
    lang: str = "ru",
    key_prefix: Optional[str] = None,
):
    """Export Matplotlib or Plotly figure as PNG and/or SVG download buttons using active export style."""
    if fig is None:
        return

    base_style = get_export_style()
    export_format = str(base_style.get("export_format", "both")).lower()
    dpi = int(base_style.get("dpi", 300))

    active_lang = (lang or st.session_state.get("lang", "ru")).lower()
    is_ru = active_lang == "ru"
    label_png = f"📥 Скачать PNG ({dpi} DPI)" if is_ru else f"📥 Download PNG ({dpi} DPI)"
    label_svg = "📐 Скачать SVG (Вектор)" if is_ru else "📐 Download SVG (Vector)"
    safe_base = sanitize_filename(base_filename, default="chemosuite_plot")

    seq = _next_download_seq()
    key_base = f"{key_prefix}_{safe_base}_{seq}" if key_prefix else f"{safe_base}_{seq}"
    slot_key = _next_chart_slot_key(safe_base, key_prefix=key_prefix)
    style = _resolve_inline_plot_style(base_style, slot_key)

    need_png = export_format in ("both", "png")
    need_svg = export_format in ("both", "svg")
    show_popover = _can_render_inline_popover()

    png_data: Any = None
    svg_data: Any = None
    if hasattr(fig, "savefig"):
        # Eagerly serialize Matplotlib figures because callers often close them immediately afterwards.
        if need_png:
            png_data = export_figure_bytes(fig, fmt="png", dpi=dpi, style=style)
        if need_svg:
            svg_data = export_figure_bytes(fig, fmt="svg", style=style)
    else:
        fig_snapshot = snapshot_plotly_figure(fig)
        style_snapshot = dict(style)
        if _supports_deferred_download():
            if need_png:
                png_data = lambda snap=fig_snapshot, st_cfg=style_snapshot, d=dpi: export_figure_bytes(
                    snap, fmt="png", dpi=d, style=st_cfg
                )
            if need_svg:
                svg_data = lambda snap=fig_snapshot, st_cfg=style_snapshot: export_figure_bytes(
                    snap, fmt="svg", style=st_cfg
                )
        else:
            if need_png:
                png_data = export_figure_bytes(fig_snapshot, fmt="png", dpi=dpi, style=style_snapshot)
            if need_svg:
                svg_data = export_figure_bytes(fig_snapshot, fmt="svg", style=style_snapshot)

    def _emit_buttons():
        if need_png:
            _render_download_button(
                label=label_png,
                data=png_data,
                file_name=f"{safe_base}.png",
                mime="image/png",
                key=f"dl_png_{key_base}",
            )
        if need_svg:
            _render_download_button(
                label=label_svg,
                data=svg_data,
                file_name=f"{safe_base}.svg",
                mime="image/svg+xml",
                key=f"dl_svg_{key_base}",
            )
        if show_popover:
            _render_inline_style_popover(base_style, style, slot_key, is_ru)

    try:
        with st.container(horizontal=True, wrap=True, gap="small"):
            _emit_buttons()
    except TypeError:
        try:
            cols = st.columns([1.8, 1.8, 1.8, 2.6])
            c_idx = 0
            if need_png:
                with cols[c_idx]:
                    _render_download_button(
                        label=label_png,
                        data=png_data,
                        file_name=f"{safe_base}.png",
                        mime="image/png",
                        key=f"dl_png_{key_base}",
                    )
                c_idx += 1
            if need_svg:
                with cols[c_idx]:
                    _render_download_button(
                        label=label_svg,
                        data=svg_data,
                        file_name=f"{safe_base}.svg",
                        mime="image/svg+xml",
                        key=f"dl_svg_{key_base}",
                    )
                c_idx += 1
            if show_popover:
                with cols[c_idx]:
                    _render_inline_style_popover(base_style, style, slot_key, is_ru)
        except Exception:
            _emit_buttons()


def ensure_sample_peaks(sample: Optional[Dict[str, Any]]) -> Optional[pd.DataFrame]:
    """Гарантирует наличие валидного DataFrame пиков (parsed_peaks) у образца."""
    if sample is None:
        return None
    if sample.get("parsed_peaks") is not None and not sample["parsed_peaks"].empty:
        return sample["parsed_peaks"]

    b_content = sample.get("file_bytes")
    if not b_content and sample.get("raw_path") and os.path.exists(sample["raw_path"]):
        try:
            with open(sample["raw_path"], "rb") as f:
                b_content = f.read()
                sample["file_bytes"] = b_content
        except Exception:
            pass

    if not b_content:
        return None

    try:
        from modules import fticr_core
        raw_df = fticr_core.parse_uploaded_file(b_content, delimiter="Auto", decimal_sep=".", has_header=True)
        if raw_df is None or raw_df.empty:
            return None
        sample["raw_df"] = raw_df
        col_names = list(raw_df.columns)
        mz_col = col_names[0]
        int_col = col_names[1] if len(col_names) > 1 else col_names[0]
        for idx, cname in enumerate(col_names):
            cn_low = str(cname).lower()
            if any(k in cn_low for k in ["m/z", "mass", "mz", "m.z"]):
                mz_col = cname
            elif any(k in cn_low for k in ["int", "i", "count", "abund"]):
                int_col = cname
        clean_m = pd.to_numeric(raw_df[mz_col], errors="coerce")
        clean_i = pd.to_numeric(raw_df[int_col], errors="coerce")
        valid_mask = clean_m.notna() & clean_i.notna()
        v_df = pd.DataFrame({"mass": clean_m[valid_mask].astype(float), "intensity": clean_i[valid_mask].astype(float)})
        v_df = v_df[v_df["mass"] > 0].sort_values("mass").reset_index(drop=True)
        if not v_df.empty:
            v_df["norm_intensity"] = (v_df["intensity"] / max(1e-12, float(v_df["intensity"].max()))) * 100.0
            sample["parsed_peaks"] = v_df
            return v_df
    except Exception:
        pass
    return sample.get("parsed_peaks")
