"""Regression checks for the two scientific figure presets."""
import io
import re
import xml.etree.ElementTree as ET

import plotly.graph_objects as go
import pytest
from matplotlib.figure import Figure
from PIL import Image

from modules.figure_style import style_plotly
from modules.plot_exporter import export_figure_bytes


@pytest.mark.parametrize("mode,bg", [("interactive", "#111820"), ("publication", "#ffffff")])
def test_scientific_axes_and_encoded_data(mode, bg):
    fig = go.Figure(go.Scatter(x=[1, 2], y=[4, 3], marker=dict(size=[5, 12], color=[3, 5])))
    fig.update_xaxes(title="δ (ppm)", autorange="reversed")
    fig.update_layout(yaxis2={"overlaying": "y", "side": "right"})
    style_plotly(fig, mode)
    assert fig.layout.paper_bgcolor == bg
    assert fig.layout.xaxis.autorange == "reversed"
    assert fig.layout.xaxis.title.text == "δ (ppm)"
    assert fig.layout.yaxis2.tickfont.color == fig.layout.font.color
    assert tuple(fig.data[0].marker.size) == (5, 12)
    assert tuple(fig.data[0].marker.color) == (3, 5)
    for trace in [go.Surface(z=[[1, 2], [3, 4]]), go.Scatterpolar(r=[1, 2]),
                  go.Scatter3d(x=[0], y=[2], z=[1]), go.Pie(values=[1, 2]),
                  go.Heatmap(z=[[1, -1]], colorscale="RdBu_r")]:
        result = style_plotly(go.Figure(trace), mode)
        assert result.layout.plot_bgcolor == bg
        if trace.type == "heatmap":
            assert result.data[0].colorscale == trace.colorscale


@pytest.mark.parametrize("width,dpi", [(85, 600), (180, 300)])
def test_print_width_and_resolution(width, dpi):
    fig = style_plotly(go.Figure(go.Scatter(x=[1, 2], y=[2, 1])), "publication")
    style = dict(plot_mode="publication", width_mm=width)
    png = Image.open(io.BytesIO(export_figure_bytes(fig, "png", dpi=dpi, style=style)))
    assert abs(png.width - width * dpi / 25.4) <= 1
    assert abs(png.info["dpi"][0] - dpi) < .1
    svg = ET.fromstring(export_figure_bytes(fig, "svg", style=style))
    assert float(svg.attrib["width"].removesuffix("pt")) == pytest.approx(width * 72 / 25.4)
    pdf = export_figure_bytes(fig, "pdf", style=style)
    assert pdf.startswith(b"%PDF-")
    assert float(re.search(rb"/MediaBox\s*\[\s*0 0 ([\d.]+)", pdf)[1]) == pytest.approx(width * 72 / 25.4)


def test_native_exports_do_not_mutate_source():
    fig = Figure(figsize=(6, 4))
    ax = fig.subplots()
    ax.plot([1, 2], color="black")
    for mode in ("interactive", "publication"):
        export_figure_bytes(fig, "pdf", style={"plot_mode": mode, "width_mm": 85})
    assert tuple(fig.get_size_inches()) == (6, 4)
    assert ax.lines[0].get_color() == "black"


def test_explicit_bar_width_with_close_masses():
    from modules.plot_exporter import plotly_fig_to_matplotlib
    fig = go.Figure(go.Bar(x=[300, 300.00001, 600], y=[20, 50, 80], width=.55))
    result = plotly_fig_to_matplotlib(fig)
    assert [bar.get_width() for bar in result.axes[0].patches] == pytest.approx([.55]*3)


def test_single_colour_bar_has_no_unrelated_scale():
    fig = style_plotly(go.Figure(go.Bar(x=[1], y=[2], marker_color="#71b8dc")), "publication")
    assert "coloraxis" not in fig.layout.to_plotly_json()
    assert "colorbar" not in fig.data[0].marker.to_plotly_json()
    assert fig.data[0].marker.line.width == 0


def test_pyplot_export_releases_copy():
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots()
    try:
        ax.plot([1, 2, 3])
        before = plt.get_fignums()
        export_figure_bytes(fig, "pdf", style={"plot_mode": "publication", "width_mm": 85})
        assert plt.get_fignums() == before
    finally:
        plt.close(fig)
