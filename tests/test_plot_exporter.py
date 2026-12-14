"""
tests/test_plot_exporter.py — Unit and integration tests for PNG/SVG export
across all Matplotlib and Plotly spectra and diagrams in ChemoSuite.
"""

from concurrent.futures import ThreadPoolExecutor
import io
import os
import sys
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.plot_exporter import (
    clean_plotly_text,
    export_figure_bytes,
    infer_figure_filename,
    sanitize_filename,
)
from views import common as views_common


def _assert_valid_png(data: bytes, min_width: int = 400) -> None:
    assert isinstance(data, bytes)
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(io.BytesIO(data)) as img:
        w, h = img.size
        assert w >= min_width
        assert h >= 200


def _assert_valid_svg(data: bytes) -> None:
    assert isinstance(data, bytes)
    text = data.decode("utf-8")
    assert "<svg" in text
    root = ET.fromstring(text)
    assert root.tag.endswith("svg")


def test_clean_and_sanitize_helpers():
    assert clean_plotly_text("<b>Test</b><br><i>Line 2</i>") == "Test\nLine 2"
    assert sanitize_filename("Sample A / BPPM: VK-20 (100%)") == "Sample_A_BPPM_VK-20_100"
    assert sanitize_filename("   ???   ", default="fallback_plot") == "fallback_plot"

    fig_titled = go.Figure()
    fig_titled.update_layout(title="<b>FTIR Spectrum</b> — Sample_1")
    assert infer_figure_filename(fig_titled) == "FTIR_Spectrum_—_Sample_1"

    fig_axes = go.Figure()
    fig_axes.update_layout(xaxis_title="m/z", yaxis_title="Intensity (%)")
    assert infer_figure_filename(fig_axes) == "Intensity_vs_m_z"


def test_export_matplotlib_figure_png_and_svg():
    fig = Figure(figsize=(6, 4), dpi=120)
    ax = fig.add_subplot(111)
    ax.plot([200, 400, 600], [10, 95, 30])
    ax.set_title("Test Spectrum")

    png_bytes = export_figure_bytes(fig, fmt="png", dpi=300)
    svg_bytes = export_figure_bytes(fig, fmt="svg")

    _assert_valid_png(png_bytes, min_width=1000)
    _assert_valid_svg(svg_bytes)


def test_export_plotly_stick_spectrum_and_vk_diagram():
    # Stick mass spectrum with None gaps + top peak text labels (Scattergl)
    masses = np.array([251.1, 315.2, 421.3, 512.4])
    ints = np.array([40.0, 100.0, 72.0, 25.0])
    x_stick, y_stick = np.empty(len(masses) * 3), np.empty(len(masses) * 3)
    x_stick[0::3], x_stick[1::3], x_stick[2::3] = masses, masses, np.nan
    y_stick[0::3], y_stick[1::3], y_stick[2::3] = 0, ints, np.nan

    fig_stick = go.Figure()
    fig_stick.add_trace(go.Scattergl(x=x_stick, y=y_stick, mode="lines", line=dict(color="#0b5394", width=1.1), name="Peaks"))
    fig_stick.add_trace(
        go.Scattergl(
            x=[315.2],
            y=[100.0],
            mode="markers+text",
            text=["315.2000"],
            textposition="top center",
            marker=dict(color="#b45f06", size=7),
            name="Top",
        )
    )
    fig_stick.update_layout(xaxis_title="m/z", yaxis_title="Relative Intensity (%)", height=500)
    fig_stick = views_common.apply_instrument_theme(fig_stick)

    _assert_valid_png(export_figure_bytes(fig_stick, "png"))
    _assert_valid_svg(export_figure_bytes(fig_stick, "svg"))

    # Van Krevelen with shapes, annotations, and Scattergl
    fig_vk = go.Figure()
    fig_vk.add_shape(type="rect", x0=0.1, x1=0.6, y0=0.7, y1=1.5, fillcolor="rgba(245, 158, 11, 0.15)", line=dict(color="#f59e0b", dash="dash"))
    fig_vk.add_annotation(x=0.35, y=1.1, text="<b>Lignin</b>", showarrow=False, font=dict(color="#f59e0b", size=11))
    fig_vk.add_trace(go.Scattergl(x=[0.3, 0.45, 0.55], y=[1.1, 1.3, 0.9], mode="markers", marker=dict(color="#3b82f6", size=[4, 7, 5]), name="CHO"))
    fig_vk.update_layout(xaxis=dict(title="O/C", range=[0.0, 1.0]), yaxis=dict(title="H/C", range=[0.2, 2.2]), height=560)
    fig_vk = views_common.apply_instrument_theme(fig_vk)

    _assert_valid_png(export_figure_bytes(fig_vk, "png"))
    _assert_valid_svg(export_figure_bytes(fig_vk, "svg"))


def test_export_plotly_eem_contour_and_reversed_spectra():
    # EEM 2D contour
    ex = np.linspace(240, 440, 15)
    em = np.linspace(300, 600, 20)
    xx, yy = np.meshgrid(ex, em, indexing="ij")
    z = np.exp(-((xx - 320) ** 2 / 800 + (yy - 420) ** 2 / 1200)) * 1000.0
    fig_eem = go.Figure(
        data=go.Contour(
            z=z.T,
            x=ex,
            y=em,
            colorscale="Viridis",
            contours=dict(coloring="heatmap", showlabels=True),
            colorbar=dict(title="R.U."),
        )
    )
    fig_eem.update_layout(title="EEM Landscape", xaxis_title="Ex (nm)", yaxis_title="Em (nm)", height=500)
    fig_eem = views_common.apply_instrument_theme(fig_eem)
    _assert_valid_png(export_figure_bytes(fig_eem, "png"))
    _assert_valid_svg(export_figure_bytes(fig_eem, "svg"))

    # Reversed-axis NMR/FTIR spectrum with vrect, vline, fill="tozeroy"
    ppm = np.linspace(0, 220, 120)
    intensity = np.exp(-((ppm - 130) ** 2) / 150) + 0.5 * np.exp(-((ppm - 35) ** 2) / 100)
    fig_nmr = go.Figure()
    fig_nmr.add_trace(go.Scatter(x=ppm, y=intensity, mode="lines", fill="tozeroy", line=dict(color="#38bdf8", width=2), name="13C NMR"))
    fig_nmr.add_vrect(x0=108, x1=165, fillcolor="rgba(254, 235, 200, 0.25)", layer="below", line_width=1, annotation_text="Aromatic")
    fig_nmr.add_vline(x=130, line_dash="dash", line_color="#f59e0b", annotation_text="130 ppm")
    fig_nmr.update_xaxes(title_text="Chemical Shift (ppm)", autorange="reversed")
    fig_nmr.update_layout(title="13C NMR Spectrum", height=460)
    fig_nmr = views_common.apply_instrument_theme(fig_nmr)
    _assert_valid_png(export_figure_bytes(fig_nmr, "png"))
    _assert_valid_svg(export_figure_bytes(fig_nmr, "svg"))


def test_export_plotly_dual_axis_bar_pie_radar_heatmap_and_3d():
    # Secondary Y (TGA/DTG)
    fig_tga = make_subplots(specs=[[{"secondary_y": True}]])
    temp = np.linspace(30, 800, 50)
    fig_tga.add_trace(go.Scatter(x=temp, y=100 - 0.08 * temp, mode="lines", name="TGA"), secondary_y=False)
    fig_tga.add_trace(go.Scatter(x=temp, y=np.sin(temp / 100) * 0.5, mode="lines", name="DTG"), secondary_y=True)
    fig_tga.update_layout(title="TGA & DTG")
    _assert_valid_png(export_figure_bytes(fig_tga, "png"))
    _assert_valid_svg(export_figure_bytes(fig_tga, "svg"))

    # Grouped & Horizontal Bar
    df_bar = pd.DataFrame({"Sample": ["S1", "S2"], "IdxA": [1.2, 2.5], "IdxB": [0.8, 1.4]})
    fig_bar = px.bar(df_bar, x="Sample", y=["IdxA", "IdxB"], barmode="group", title="Indices")
    _assert_valid_png(export_figure_bytes(fig_bar, "png"))
    _assert_valid_svg(export_figure_bytes(fig_bar, "svg"))

    df_vip = pd.DataFrame({"Descriptor": ["VK_1", "C1_Humic", "FTIR_1510"], "VIP": [1.8, 1.4, 1.1], "Block": ["MS", "EEM", "FTIR"]})
    fig_vip = px.bar(df_vip, x="VIP", y="Descriptor", orientation="h", color="Block", text="VIP")
    fig_vip.add_vline(x=1.0, line_dash="dash", line_color="white")
    fig_vip.update_layout(yaxis=dict(autorange="reversed"))
    _assert_valid_png(export_figure_bytes(fig_vip, "png"))
    _assert_valid_svg(export_figure_bytes(fig_vip, "svg"))

    # Donut Pie
    fig_pie = go.Figure(data=[go.Pie(labels=["MS", "EEM", "FTIR"], values=[45, 35, 20], hole=0.45)])
    _assert_valid_png(export_figure_bytes(fig_pie, "png"))
    _assert_valid_svg(export_figure_bytes(fig_pie, "svg"))

    # Polar Radar
    cats = ["A", "B", "C", "D", "A"]
    fig_polar = go.Figure()
    fig_polar.add_trace(go.Scatterpolar(r=[0.8, 0.6, 0.9, 0.4, 0.8], theta=cats, fill="toself", name="Sample"))
    fig_polar.update_layout(polar=dict(radialaxis=dict(range=[0, 1])))
    _assert_valid_png(export_figure_bytes(fig_polar, "png"))
    _assert_valid_svg(export_figure_bytes(fig_polar, "svg"))

    # Confusion matrix imshow + Histogram
    cm = np.array([[10, 1], [2, 12]])
    fig_cm = px.imshow(cm, text_auto=True, x=["DOM", "Kraft"], y=["DOM", "Kraft"], color_continuous_scale="Blues")
    _assert_valid_png(export_figure_bytes(fig_cm, "png"))
    _assert_valid_svg(export_figure_bytes(fig_cm, "svg"))

    fig_hist = go.Figure(data=[go.Histogram(x=np.linspace(-0.2, 0.8, 30), marker_color="#8da9c4")])
    fig_hist.add_vline(x=0.75, line_dash="dash", line_color="#d62728")
    _assert_valid_png(export_figure_bytes(fig_hist, "png"))
    _assert_valid_svg(export_figure_bytes(fig_hist, "svg"))

    # 3D Scores + Surface
    u = np.linspace(0, 2 * np.pi, 12)
    v = np.linspace(0, np.pi, 10)
    ex_3d = np.outer(np.cos(u), np.sin(v))
    ey_3d = np.outer(np.sin(u), np.sin(v))
    ez_3d = np.outer(np.ones_like(u), np.cos(v))
    fig_3d = go.Figure()
    fig_3d.add_trace(go.Surface(x=ex_3d, y=ey_3d, z=ez_3d, colorscale=[[0, "#8da9c4"], [1, "#8da9c4"]], opacity=0.2))
    fig_3d.add_trace(go.Scatter3d(x=[0.2, -0.5], y=[0.1, -0.3], z=[0.4, -0.2], mode="markers+text", text=["S1", "S2"], marker=dict(size=7, color=["#10b981", "#ef4444"])))
    _assert_valid_png(export_figure_bytes(fig_3d, "png"))
    _assert_valid_svg(export_figure_bytes(fig_3d, "svg"))


def test_concurrent_export_thread_safety():
    figs = []
    for i in range(6):
        fig = go.Figure(data=[go.Scatter(x=[1, 2, 3, 4], y=[i + 1, i + 4, i + 2, i + 5], mode="lines+markers", name=f"S{i}")])
        fig.update_layout(title=f"Concurrent Plot {i}")
        figs.append(fig)

    def _render_pair(f):
        return export_figure_bytes(f, "png"), export_figure_bytes(f, "svg")

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_render_pair, figs))

    for png_b, svg_b in results:
        _assert_valid_png(png_b)
        _assert_valid_svg(svg_b)


def test_views_common_download_buttons_and_st_plotly_integration():
    captured_calls = []

    class _DummyCtxMgr:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    def _fake_download_button(**kwargs):
        captured_calls.append(kwargs)
        return False

    fig = go.Figure(data=[go.Scatter(x=[100, 200, 300], y=[10, 90, 20], mode="lines", name="Spec")])
    fig.update_layout(title="Integration Test Spectrum")

    with patch.object(views_common.st, "plotly_chart", return_value=None) as mock_plotly, \
         patch.object(views_common.st, "container", return_value=_DummyCtxMgr()), \
         patch.object(views_common.st, "download_button", side_effect=_fake_download_button):
        views_common.st_plotly(fig, lang="ru")
        views_common.st_plotly(fig, lang="en")
        views_common.st_plotly(fig, download=False)

    assert mock_plotly.call_count == 3
    # First 2 calls produce 2 buttons each (PNG + SVG); 3rd call has download=False
    assert len(captured_calls) == 4
    keys = [c["key"] for c in captured_calls]
    assert len(set(keys)) == 4  # Strictly unique keys across repeated/identical figures

    # Deferred callables must yield valid PNG and SVG payloads
    png_payload = captured_calls[0]["data"]() if callable(captured_calls[0]["data"]) else captured_calls[0]["data"]
    svg_payload = captured_calls[1]["data"]() if callable(captured_calls[1]["data"]) else captured_calls[1]["data"]
    _assert_valid_png(png_payload)
    _assert_valid_svg(svg_payload)
    assert captured_calls[0]["file_name"] == "Integration_Test_Spectrum.png"
    assert captured_calls[1]["file_name"] == "Integration_Test_Spectrum.svg"
    assert "PNG" in captured_calls[0]["label"]
    assert "SVG" in captured_calls[1]["label"]


def test_export_style_background_peaks_labels_and_dpi():
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[200.0, 350.0, 500.0],
            y=[20.0, 95.0, 40.0],
            mode="lines+markers+text",
            text=["", "PeakMax_350", ""],
            name="TestSeries",
            line=dict(color="#3b82f6", width=2.0),
        )
    )
    fig.update_layout(title="UniqueExportTitle", xaxis_title="m/z", yaxis_title="Intensity")

    # White publication background + custom peak color + hidden title/labels/legend
    style_pub = {
        "theme": "light",
        "peak_color_mode": "custom",
        "peak_color": "#ff00aa",
        "show_title": False,
        "show_labels": False,
        "show_legend": False,
        "show_grid": False,
        "line_width_scale": 1.8,
        "font_scale": 1.2,
    }
    svg_pub = export_figure_bytes(fig, fmt="svg", style=style_pub).decode("utf-8")
    assert "#ff00aa" in svg_pub.lower()
    assert "UniqueExportTitle" not in svg_pub
    assert "PeakMax_350" not in svg_pub
    assert "TestSeries" not in svg_pub

    png_pub = export_figure_bytes(fig, fmt="png", dpi=600, style=style_pub)
    png_low = export_figure_bytes(fig, fmt="png", dpi=150, style=style_pub)
    with Image.open(io.BytesIO(png_pub)) as img_hi, Image.open(io.BytesIO(png_low)) as img_lo:
        assert img_hi.size[0] > img_lo.size[0] * 2
        # Top-left corner should be white
        px_corner = img_hi.convert("RGB").getpixel((2, 2))
        assert px_corner == (255, 255, 255)

    # Transparent background check
    png_trans = export_figure_bytes(fig, fmt="png", dpi=150, style={"theme": "transparent"})
    with Image.open(io.BytesIO(png_trans)) as img_tr:
        assert img_tr.mode == "RGBA"
        assert img_tr.getpixel((0, 0))[3] == 0


def test_common_respects_export_format_and_dpi_from_session_state():
    class _DummyCtxMgr:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    fig = go.Figure(data=[go.Scatter(x=[1, 2], y=[3, 4], mode="lines", name="S")])

    for fmt_mode, expected_count, expected_ext in [("png", 1, ".png"), ("svg", 1, ".svg"), ("both", 2, None)]:
        captured = []
        with patch.object(views_common.st, "session_state", {"plot_export_style": {"export_format": fmt_mode, "dpi": 600}}), \
             patch.object(views_common.st, "container", return_value=_DummyCtxMgr()), \
             patch.object(views_common.st, "download_button", side_effect=lambda **kw: captured.append(kw) or False):
            views_common.get_plot_download_buttons(fig, "custom_spec", lang="ru")

        assert len(captured) == expected_count
        if expected_ext:
            assert captured[0]["file_name"].endswith(expected_ext)
        if fmt_mode in ("png", "both"):
            assert "600 DPI" in captured[0]["label"]


def test_streamlit_sentinel_colors_do_not_export_monochrome():
    # Sequential sentinel colorscale (#000011..#000020) as emitted by Streamlit's Plotly template
    st_seq = [[i / 9.0, f"#0000{11 + i:02d}"] for i in range(10)]
    fig_kmd_int = go.Figure(
        data=[
            go.Scatter(
                x=[200, 400, 600],
                y=[0.1, 0.3, 0.45],
                mode="markers",
                marker=dict(
                    color=[10.0, 50.0, 100.0],
                    coloraxis="coloraxis",
                    size=12,
                ),
            )
        ]
    )
    fig_kmd_int.update_layout(
        coloraxis=dict(colorscale=st_seq, colorbar=dict(title="norm_intensity")),
    )

    svg_auto_light = export_figure_bytes(fig_kmd_int, "svg", style={"theme": "light"}).decode("utf-8")
    assert "#000011" not in svg_auto_light.lower()
    assert "#000020" not in svg_auto_light.lower()
    # Must contain vivid blue stops rather than dark grey
    assert any(h in svg_auto_light.lower() for h in ["#1e3a8a", "#1d4ed8", "#3b82f6", "#93c5fd"])

    svg_auto_dark = export_figure_bytes(fig_kmd_int, "svg", style={"theme": "dark"}).decode("utf-8")
    assert "#000011" not in svg_auto_dark.lower()
    assert any(h in svg_auto_dark.lower() for h in ["#084594", "#2196f3", "#64b5f6", "#bae6fd"])

    # Qualitative colorway sentinels (#000001, #000002) as emitted by px.scatter categorical
    fig_kmd_cat = go.Figure()
    fig_kmd_cat.add_trace(go.Scatter(x=[200, 400], y=[0.2, 0.3], mode="markers", marker=dict(color="#000001", size=10), name="True"))
    fig_kmd_cat.add_trace(go.Scatter(x=[201, 401], y=[-0.4, -0.3], mode="markers", marker=dict(color="#000002", size=10), name="False"))
    svg_cat = export_figure_bytes(fig_kmd_cat, "svg", style={"theme": "light"}).decode("utf-8")
    assert "#000001" not in svg_cat.lower()
    assert "#000002" not in svg_cat.lower()
    assert "#3b82f6" in svg_cat.lower()
    assert "#10b981" in svg_cat.lower()


def test_color_palette_options_for_plotly_and_matplotlib():
    st_seq = [[i / 9.0, f"#0000{11 + i:02d}"] for i in range(10)]
    fig_cont = go.Figure(
        data=[go.Scatter(x=[100, 200, 300], y=[10, 50, 100], mode="markers", marker=dict(color=[10, 50, 100], coloraxis="coloraxis", size=12))]
    )
    fig_cont.update_layout(coloraxis=dict(colorscale=st_seq))

    # Different palettes produce distinct PNG outputs
    png_viridis = export_figure_bytes(fig_cont, "png", dpi=150, style={"theme": "light", "color_palette": "viridis"})
    png_plasma = export_figure_bytes(fig_cont, "png", dpi=150, style={"theme": "light", "color_palette": "plasma"})
    png_custom = export_figure_bytes(fig_cont, "png", dpi=150, style={"theme": "light", "color_palette": "custom", "peak_color": "#dc2626"})
    _assert_valid_png(png_viridis)
    _assert_valid_png(png_plasma)
    _assert_valid_png(png_custom)
    assert png_viridis != png_plasma
    assert png_viridis != png_custom

    # Multi-series categorical plot with Okabe-Ito palette
    fig_multi = go.Figure()
    fig_multi.add_trace(go.Scatter(x=[1, 2], y=[2, 3], mode="markers", marker=dict(color="#000001"), name="A"))
    fig_multi.add_trace(go.Scatter(x=[1, 2], y=[4, 5], mode="markers", marker=dict(color="#000002"), name="B"))
    svg_okabe = export_figure_bytes(fig_multi, "svg", style={"theme": "light", "color_palette": "okabe_ito"}).decode("utf-8")
    assert "#0072b2" in svg_okabe.lower()
    assert "#e69f00" in svg_okabe.lower()

    # Matplotlib figure respects theme and color_palette
    mpl_fig = Figure(figsize=(4, 3), dpi=100)
    ax = mpl_fig.add_subplot(111)
    ax.imshow(np.array([[1.0, 5.0], [10.0, 20.0]]), cmap="YlOrRd")
    svg_mpl_viridis = export_figure_bytes(mpl_fig, "svg", style={"theme": "dark", "color_palette": "viridis"}).decode("utf-8")
    _assert_valid_svg(svg_mpl_viridis.encode("utf-8"))


def test_inline_per_chart_color_override_in_download_buttons():
    class _DummyCtxMgr:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    fig = go.Figure(data=[go.Scatter(x=[1, 2, 3], y=[10, 20, 30], mode="lines", line=dict(color="#000001"), name="S")])
    captured = []
    mock_ss = {
        "plot_export_style": {"export_format": "svg", "color_palette": "auto", "theme": "auto"},
        "dl_pal_kmd_plot_1": "okabe_ito",
        "dl_thm_kmd_plot_1": "light",
    }

    with patch.object(views_common.st, "session_state", mock_ss), \
         patch.object(views_common.st, "container", return_value=_DummyCtxMgr()), \
         patch.object(views_common.st, "popover", return_value=_DummyCtxMgr()), \
         patch.object(views_common.st, "selectbox", side_effect=lambda *a, **kw: mock_ss.get(kw.get("key"), "__global__")), \
         patch.object(views_common.st, "download_button", side_effect=lambda **kw: captured.append(kw) or False), \
         patch.object(views_common, "_next_chart_slot_key", return_value="kmd_plot_1"):
        views_common.get_plot_download_buttons(fig, "kmd_plot", lang="ru")

    assert len(captured) == 1
    svg_out = (captured[0]["data"]() if callable(captured[0]["data"]) else captured[0]["data"]).decode("utf-8")
    assert "#0072b2" in svg_out.lower()


