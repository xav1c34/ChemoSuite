"""Shared visual conventions. No global rcParams or Plotly template mutations."""
from copy import deepcopy
from hashlib import blake2b
from textwrap import fill

from matplotlib import colors
from matplotlib.text import Text

FONT = "Arial, Liberation Sans, DejaVu Sans, sans-serif"
DARK = ("#111820", "#e6edf3", "#33414f", "#99acbd")
LIGHT = ("#ffffff", "#111111", "#e1e5e9", "#343b42")
SERIES = {
    "interactive": ("#75bde6", "#f3b75b", "#59c8ac", "#dc96c6", "#b3a5fa", "#f48874", "#cbd569"),
    "publication": ("#006599", "#af5700", "#007860", "#9d427e", "#574a9d", "#b53c25", "#696b0b"),
}


def _contrast(value, dark):
    """Keep hue for explicit categories, adjusting only low-contrast solid colours."""
    if not isinstance(value, str) or value == "none":
        return value
    try:
        rgb = colors.to_rgb(value)
    except ValueError:
        return value
    intensity = sum(a*b for a, b in zip(rgb, (.213, .715, .072)))
    if dark and intensity < .52:
        return colors.to_hex([.46 + .54*x for x in rgb])
    if not dark and intensity > .57:
        return colors.to_hex([.53*x for x in rgb])
    return value


def style_plotly(fig, mode):
    if fig is None:
        return None
    dark = mode == "interactive"
    bg, ink, grid, edge = DARK if dark else LIGHT
    palette = SERIES[mode]
    font = dict(family=FONT, color=ink, size=13)
    title = dict(font={**font, "size": 14})
    axis = dict(title=title, tickfont={**font, "size": 12}, color=ink,
                linecolor=edge, linewidth=1, gridwidth=1, gridcolor=grid,
                zerolinecolor=edge, tickcolor=edge, ticks="outside", ticklen=4)
    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white",
        paper_bgcolor=bg, plot_bgcolor=bg, font=font, colorway=palette,
        title_font={**font, "size": 17},
        legend=dict(font=font, title_font=font, bgcolor="rgba(0,0,0,0)", borderwidth=0),
        hoverlabel=dict(bgcolor=bg, font=font, bordercolor=edge),
        colorscale=dict(sequential="Viridis", sequentialminus="Cividis", diverging="RdBu_r"),
    )
    fig.update_xaxes(**axis, automargin=True, showline=True)
    fig.update_yaxes(**axis, automargin=True, showline=True)
    scene_axis = {k: v for k, v in axis.items() if k != "color"}
    scene_axis.update(backgroundcolor=bg, showbackground=True)
    fig.update_scenes(bgcolor=bg, xaxis=scene_axis, yaxis=scene_axis, zaxis=scene_axis)
    fig.update_polars(bgcolor=bg, radialaxis=dict(gridcolor=grid, tickfont=font, linecolor=edge),
                      angularaxis=dict(gridcolor=grid, tickfont=font, linecolor=edge))
    for note in fig.layout.annotations:
        note.font.update(font)
        if note.bgcolor:
            note.bgcolor = bg
        if note.showarrow:
            note.arrowcolor = edge
    bar = dict(tickfont={**font, "size": 11}, title=title, outlinewidth=0, thickness=14)
    for key in fig.layout.to_plotly_json():
        if key.startswith("coloraxis"):
            fig.layout[key].colorbar.update(bar)
    used = {}
    for i, trace in enumerate(fig.data):
        # A named series has a stable colour even if a subset is displayed.
        name = trace.legendgroup or trace.name
        index = blake2b(name.encode(), digest_size=2).digest()[0] if name else i
        key = name or i
        if key not in used:
            while len(used) < len(palette) and index % len(palette) in used.values():
                index += 1
            used[key] = index % len(palette)
        color = palette[used[key]]
        if hasattr(trace, "colorbar"):
            trace.colorbar.update(bar)
        if hasattr(trace, "textfont") and trace.type != "pie":
            trace.textfont.update(font)
        if trace.type not in ("scatter", "scattergl", "scatter3d", "scatterpolar", "bar", "histogram"):
            continue
        marker = trace.marker
        if trace.type == "bar" and marker.line.width is None:
            marker.line.width = 0
        if hasattr(marker, "colorbar") and (marker.showscale or marker.colorscale):
            marker.colorbar.update(bar)
        if hasattr(trace, "line"):
            line = trace.line
            if line.width != 0:
                line.width = 3 if trace.type == "scatter3d" else (1 if line.width and line.width < 1.25 else 1.8)
            if line.color is None:
                line.color = _contrast(marker.color, dark) if isinstance(marker.color, str) else color
            elif isinstance(line.color, str):
                line.color = _contrast(line.color, dark)
        if marker.color is None:
            marker.color = trace.line.color if hasattr(trace, "line") and isinstance(trace.line.color, str) else color
        elif isinstance(marker.color, str):
            marker.color = _contrast(marker.color, dark)
        if hasattr(marker, "size") and marker.size is None:
            marker.size = 5 if trace.type == "scatter3d" else 6
    return fig


def copy_mpl(fig):
    """Detach copies of pyplot-managed figures so reruns do not retain them."""
    clone = deepcopy(fig)
    if clone.canvas.manager is not None:
        from matplotlib import pyplot
        pyplot.close(clone)
    return clone


def style_mpl(fig, style, *, exporting=False):
    """Apply typography after conversion, including native figures and colour bars."""
    mode = style["plot_mode"]
    theme = style.get("theme", "auto")
    dark = theme == "dark" or (theme == "auto" and mode == "interactive")
    if theme == "custom":
        dark = sum(colors.to_rgb(style["bg_color"])) < 1.5
    bg, ink, grid, edge = DARK if dark else LIGHT
    if theme not in ("custom", "transparent"):
        fig.set_facecolor(bg)
    width = style.get("width_mm") if exporting and mode == "publication" else None
    if width:
        w, h = fig.get_size_inches()
        fig.set_size_inches(width / 25.4, width / 25.4 * max(.68, min(1.3, h/w)), forward=False)
    scale = float(style.get("font_scale", 1))
    size = (8 if width == 85 else 9 if width else 10) * scale
    preserve = set()
    for ax in fig.axes:
        if ax.images or any(c.get_array() is not None for c in ax.collections):
            # Cell labels already use the contrast of their local background.
            preserve.update(ax.texts)
        if style.get("color_palette", "auto") == "auto":
            for collection in ax.collections:
                if collection.get_array() is not None:
                    continue
                for get, put in ((collection.get_facecolors, collection.set_facecolors),
                                 (collection.get_edgecolors, collection.set_edgecolors)):
                    rgba = get()
                    if len(rgba) == 1:
                        put(colors.to_rgba(_contrast(colors.to_hex(rgba[0]), dark), rgba[0, 3]))

        if theme not in ("custom", "transparent") and ax.patch.get_visible():
            ax.set_facecolor(bg)
        ax.tick_params(colors=ink, labelsize=size, width=.7, length=3)
        for spine in ax.spines.values():
            spine.set_color(edge)
            spine.set_linewidth(.7)
        for line in ax.get_xgridlines() + ax.get_ygridlines():
            line.set_color(grid)
            line.set_linewidth(.5)
        for line in ax.lines:
            if line.get_linewidth() > 0:
                line.set_linewidth((.85 if width == 85 else 1.2) * style.get("line_width_scale", 1))
            if style.get("color_palette", "auto") == "auto":
                line.set_color(_contrast(line.get_color(), dark))
        for axis in (ax.xaxis, ax.yaxis, getattr(ax, "zaxis", None)):
            if axis is not None:
                axis.label.set_fontsize(size + 1)
        ax.title.set_fontsize(size + 2)
        if width:
            chars = 35 if width == 85 else 72
            for label in (ax.title, ax.xaxis.label, ax.yaxis.label):
                if len(label.get_text()) > chars:
                    label.set_text(fill(label.get_text(), chars))
            if width == 85:
                for tick in ax.get_xticklabels():
                    if len(tick.get_text()) > 7:
                        tick.set_rotation(45)
                        tick.set_ha("right")
        legend = ax.get_legend()
        if legend:
            legend.get_frame().set_facecolor(bg)
            legend.get_frame().set_edgecolor(grid)
            for label in legend.get_texts():
                label.set_fontsize(size)
        if width:
            for label in ax.texts:
                label.set_fontsize(size)
    for text in fig.findobj(Text):
        text.set_fontfamily("DejaVu Sans")
        if text not in preserve and not text.get_bbox_patch():
            text.set_color(ink)
    if fig._suptitle is not None:
        fig._suptitle.set_fontsize(size + 2)
        if width:
            fig._suptitle.set_text(fill(fig._suptitle.get_text(), 36 if width == 85 else 75))
    if width:
        fig.tight_layout(pad=.8, rect=(0, 0, 1, .95 if fig._suptitle else 1))
    return fig
