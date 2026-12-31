"""CIPS Raman map explorer for the 10 Dec 2026 session.

Run from this directory with the research-group virtualenv:

    streamlit run app.py
"""

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots

import cips_data as cd

PLOT = {"scrollZoom": True, "displaylogo": False}
DEFAULT_PEAK = "104 cm⁻¹"


st.set_page_config(page_title="CIPS Raman map", layout="wide")
st.html(
    """
    <style>
    div.st-key-cips-map [data-testid="stPlotlyChart"],
    div.st-key-cips-map .js-plotly-plot,
    div.st-key-cips-map .plot-container,
    div.st-key-cips-map .svg-container,
    div.st-key-cips-map .main-svg,
    div.st-key-phase-ratio-104 [data-testid="stPlotlyChart"],
    div.st-key-phase-ratio-104 .js-plotly-plot,
    div.st-key-phase-ratio-104 .plot-container,
    div.st-key-phase-ratio-104 .svg-container,
    div.st-key-phase-ratio-104 .main-svg,
    div.st-key-phase-ratio-315 [data-testid="stPlotlyChart"],
    div.st-key-phase-ratio-315 .js-plotly-plot,
    div.st-key-phase-ratio-315 .plot-container,
    div.st-key-phase-ratio-315 .svg-container,
    div.st-key-phase-ratio-315 .main-svg,
    div.st-key-fit-position [data-testid="stPlotlyChart"],
    div.st-key-fit-position .js-plotly-plot,
    div.st-key-fit-position .plot-container,
    div.st-key-fit-position .svg-container,
    div.st-key-fit-position .main-svg,
    div.st-key-fit-width [data-testid="stPlotlyChart"],
    div.st-key-fit-width .js-plotly-plot,
    div.st-key-fit-width .plot-container,
    div.st-key-fit-width .svg-container,
    div.st-key-fit-width .main-svg,
    div.st-key-line-map [data-testid="stPlotlyChart"],
    div.st-key-line-map .js-plotly-plot,
    div.st-key-line-map .plot-container,
    div.st-key-line-map .svg-container,
    div.st-key-line-map .main-svg,
    div.st-key-optical-ratio [data-testid="stPlotlyChart"],
    div.st-key-optical-ratio .js-plotly-plot,
    div.st-key-optical-ratio .plot-container,
    div.st-key-optical-ratio .svg-container,
    div.st-key-optical-ratio .main-svg,
    div.st-key-optical-view [data-testid="stPlotlyChart"],
    div.st-key-optical-view .js-plotly-plot,
    div.st-key-optical-view .plot-container,
    div.st-key-optical-view .svg-container,
    div.st-key-optical-view .main-svg {
      max-width: 100%;
    }
    </style>
    """
)
st.header("Raman / TERS / AFM for the Smallwood Research Group at SJSU")
st.title("CIPS Raman map")
st.markdown(
    "These data were collected on 10 Dec 2026. They are a far-field Raman map of "
    f"`CIPS_250515A`, formula `{cd.FORMULA}`. The map export records a 638 nm laser "
    "and a 1% filter. The Overview tab shows the acquisition, optical images, and "
    "mean spectrum. The Map explorer, Phase contrast, Peak fits, Line profile, "
    "and Optical overlay tabs share one pixel selection."
)


@st.cache_data(show_spinner=False)
def cached_scan():
    scan = cd.load_map()
    peaks = cd.find_peaks(scan)
    spikes = cd.spike_mask(scan)
    integrated = cd.integrated_map(scan)
    return scan, peaks, spikes, integrated


def init_state(scan, peaks):
    peak_shift = next(peak["shift"] for peak in peaks if peak["label"] == DEFAULT_PEAK)
    st.session_state.setdefault("ix", scan["nx"] // 2)
    st.session_state.setdefault("iy", scan["ny"] // 2)
    if st.session_state.get("channel", "").endswith(" / reference"):
        st.session_state.channel = st.session_state.channel[: -len(" / reference")]
    st.session_state.setdefault("channel", DEFAULT_PEAK)
    st.session_state.setdefault("shift_value", float(peak_shift))
    st.session_state.setdefault("flip_y", True)
    st.session_state.setdefault("hide_spikes", False)
    st.session_state.setdefault("norm_ref", cd.NORM_268)
    st.session_state.setdefault("show_mean", True)
    st.session_state.setdefault("last_pick", {})
    st.session_state.setdefault("fit_peak", "104 cm⁻¹")
    st.session_state.setdefault("line_channel", "104/136 ratio")
    st.session_state.setdefault("line_target", "Start")
    st.session_state.setdefault("line_x0", 0)
    st.session_state.setdefault("line_y0", scan["ny"] // 2)
    st.session_state.setdefault("line_x1", scan["nx"] - 1)
    st.session_state.setdefault("line_y1", scan["ny"] // 2)


def channel_choices(peaks):
    labels = [peak["label"] for peak in peaks] + [cd.INTEGRATED_LABEL, cd.CUSTOM_LABEL]
    labels.extend(label for label, _, _ in cd.RATIO_CHANNELS)
    return labels


def derived_shift(channel, peaks):
    lookup = peak_lookup(peaks)
    if channel in lookup:
        return float(lookup[channel]["shift"])
    for label, numerator, _denominator in cd.RATIO_CHANNELS:
        if channel == label and numerator in lookup:
            return float(lookup[numerator]["shift"])
    return None


def peak_lookup(peaks):
    return {peak["label"]: peak for peak in peaks}


def on_channel_change():
    channel = st.session_state.channel
    peaks = st.session_state.peak_table
    lookup = peak_lookup(peaks)
    shift = derived_shift(channel, peaks)
    if shift is not None:
        st.session_state.shift_value = shift
    elif channel == cd.INTEGRATED_LABEL:
        pass
    else:
        st.session_state.channel = cd.CUSTOM_LABEL


def on_shift_change():
    shift_value = float(st.session_state.shift_value)
    peaks = st.session_state.peak_table
    matched = None
    for peak in peaks:
        if abs(peak["shift"] - shift_value) < 0.05:
            matched = peak["label"]
            break
    st.session_state.channel = matched or cd.CUSTOM_LABEL


def current_frame(scan, peaks, spikes, integrated):
    channel = st.session_state.channel
    reference = st.session_state.norm_ref
    value_kind = "counts"
    if channel == cd.INTEGRATED_LABEL:
        frame = integrated.copy()
        shift_value = None
        title = cd.INTEGRATED_LABEL
    elif cd.derived_channel(channel) == "ratio":
        numerator, denominator = next(
            (top, bottom) for label, top, bottom in cd.RATIO_CHANNELS if label == channel
        )
        frame = cd.ratio_frame(scan, peaks, numerator, denominator)
        shift_value = derived_shift(channel, peaks)
        title = channel
        value_kind = "ratio"
    else:
        index = cd.nearest_index(scan["shift"], st.session_state.shift_value)
        shift_value = float(scan["shift"][index])
        frame = scan["cube"][:, :, index].copy()
        lookup = peak_lookup(peaks)
        title = channel if channel in lookup else f"{shift_value:.1f} cm⁻¹"
    if value_kind != "ratio" and reference != cd.NORM_COUNTS:
        frame = cd.normalize_values(frame, scan, peaks, reference)
        title = f"{title} / {reference}"
        value_kind = "normalized"
    if st.session_state.hide_spikes:
        frame = frame.astype(float)
        frame[spikes] = np.nan
    return frame, title, shift_value, value_kind


def format_map_value(value, value_kind):
    if not np.isfinite(value):
        return "n/a"
    if value_kind == "counts":
        return f"{value:.0f} counts"
    if value_kind == "normalized":
        return f"{value:.3f} normalized"
    return f"{value:.3f}"


def selection_points(selection):
    if selection is None:
        return []
    if isinstance(selection, dict):
        points = selection.get("points", [])
    else:
        points = getattr(selection, "points", None)
        if points is None and hasattr(selection, "get"):
            points = selection.get("points", [])
    return [] if points is None else points


def chart_selection(key="cips-map"):
    state = st.session_state.get(key)
    if state is None:
        return {}
    if isinstance(state, dict):
        return state.get("selection", state)
    selection = getattr(state, "selection", None)
    return {} if selection is None else selection


def pixel_from_point(point):
    if not isinstance(point, dict):
        return None
    custom = point.get("customdata")
    if isinstance(custom, dict):
        if "ix" in custom and "iy" in custom:
            return int(custom["ix"]), int(custom["iy"])
        if "0" in custom and "1" in custom:
            return int(custom["0"]), int(custom["1"])
        if 0 in custom and 1 in custom:
            return int(custom[0]), int(custom[1])
    if isinstance(custom, (list, tuple)) and len(custom) >= 2 and not isinstance(custom[0], (list, tuple, dict)):
        return int(custom[0]), int(custom[1])
    return None


def apply_map_click(selection, key="cips-map"):
    points = selection_points(selection)
    signature = json.dumps(points, sort_keys=True, default=str)
    last_pick = st.session_state.last_pick
    if not isinstance(last_pick, dict):
        last_pick = {}
        st.session_state.last_pick = last_pick
    if signature == last_pick.get(key):
        return
    last_pick[key] = signature
    if not isinstance(points, list) or not points:
        return
    pixel = None
    for point in points:
        pixel = pixel_from_point(point)
        if pixel is not None:
            break
    if pixel is None:
        return
    ix, iy = pixel
    if (ix, iy) != (st.session_state.ix, st.session_state.iy):
        st.session_state.ix = ix
        st.session_state.iy = iy


def apply_chart_clicks():
    for key in (
        "cips-map",
        "phase-ratio-104",
        "phase-ratio-315",
        "phase-scatter-104-136",
        "phase-scatter-315-104",
        "fit-position",
        "fit-width",
        "optical-view",
        "optical-ratio",
    ):
        apply_map_click(chart_selection(key), key)
    apply_line_click()


def apply_line_click():
    selection = chart_selection("line-map")
    points = selection_points(selection)
    signature = json.dumps(points, sort_keys=True, default=str)
    last_pick = st.session_state.last_pick
    if not isinstance(last_pick, dict):
        last_pick = {}
        st.session_state.last_pick = last_pick
    if signature == last_pick.get("line-map"):
        return
    last_pick["line-map"] = signature
    if not isinstance(points, list) or not points:
        return
    pixel = None
    for point in points:
        pixel = pixel_from_point(point)
        if pixel is not None:
            break
    if pixel is None:
        return
    ix, iy = pixel
    if st.session_state.line_target == "Start":
        st.session_state.line_x0 = ix
        st.session_state.line_y0 = iy
    else:
        st.session_state.line_x1 = ix
        st.session_state.line_y1 = iy
    st.session_state.ix = ix
    st.session_state.iy = iy


def slice_figure_size(scan):
    """Native slice-viewer size, with the map locked to the mapped sample aspect."""
    scale = 0.935
    map_w, map_h = cd.map_view_size(scan, max_side=int(round(460 * scale)))
    left, right, top, bottom = [int(round(value * scale)) for value in (72, 28, 68, 56)]
    gap_x, gap_y = [int(round(value * scale)) for value in (16, 12)]
    side_w = int(round(156 * scale))
    top_h = int(round(132 * scale))
    return {
        "map_w": map_w,
        "map_h": map_h,
        "left": left,
        "right": right,
        "top": top,
        "bottom": bottom,
        "gap_x": gap_x,
        "gap_y": gap_y,
        "side_w": side_w,
        "top_h": top_h,
        "fig_w": left + map_w + gap_x + side_w + right,
        "fig_h": top + top_h + gap_y + map_h + bottom,
    }


def map_axis_ranges(scan, flip_y):
    extent = cd.map_extent(scan)
    y_range = [extent["y1"], extent["y0"]] if flip_y else [extent["y0"], extent["y1"]]
    return {
        "xaxis.range": [extent["x0"], extent["x1"]],
        "yaxis.range": y_range,
    }


def lock_slice_view(fig_w, fig_h, key="cips-map", ranges=None):
    """Keep the slice viewer at its native size, then scale it uniformly to the column."""
    ranges_json = json.dumps(ranges or {})
    components.html(
        f"""
        <script>
        const FIG_W = {int(fig_w)};
        const FIG_H = {int(fig_h)};
        const KEY = "div.st-key-{key}";
        const RANGES = {ranges_json};
        const doc = window.parent.document;
        const win = window.parent;
        let applying = false;
        let scheduled = false;
        let pending = false;
        function stamp(root) {{
          root.dataset.cipsFigW = String(FIG_W);
          root.dataset.cipsFigH = String(FIG_H);
        }}
        function installReactLock() {{
          if (!win.Plotly || win.Plotly.__cipsReactLock) return;
          const orig = win.Plotly.react.bind(win.Plotly);
          win.Plotly.react = function(gd, fig) {{
            try {{
              const root = gd && gd.closest && gd.closest("[data-cips-fig-w]");
              if (root && fig && fig.layout) {{
                fig.layout.width = Number(root.dataset.cipsFigW);
                fig.layout.height = Number(root.dataset.cipsFigH);
                fig.layout.autosize = false;
              }}
            }} catch (err) {{}}
            return orig.apply(this, arguments);
          }};
          win.Plotly.__cipsReactLock = true;
        }}
        function rangesDrifted(plot) {{
          for (const [axis, range] of Object.entries(RANGES)) {{
            const current = plot._fullLayout[axis] && plot._fullLayout[axis].range;
            if (!current) continue;
            if (Math.abs(current[0] - range[0]) > 1e-4 || Math.abs(current[1] - range[1]) > 1e-4) return true;
          }}
          return false;
        }}
        function sizeDrifted(plot) {{
          const svg = plot.querySelector(".main-svg");
          const svgW = svg ? parseFloat(svg.getAttribute("width")) : NaN;
          const svgH = svg ? parseFloat(svg.getAttribute("height")) : NaN;
          return Math.abs(plot._fullLayout.width - FIG_W) > 1
            || Math.abs(plot._fullLayout.height - FIG_H) > 1
            || !(svgW > 0) || Math.abs(svgW - FIG_W) > 1
            || !(svgH > 0) || Math.abs(svgH - FIG_H) > 1;
        }}
        function apply() {{
          if (applying) {{
            pending = true;
            return;
          }}
          const root = doc.querySelector(KEY);
          const plot = root && root.querySelector(".js-plotly-plot");
          if (root) stamp(root);
          installReactLock();
          if (!plot || !plot._fullLayout || !win.Plotly) {{
            win.setTimeout(schedule, 50);
            return;
          }}
          const frame = root.querySelector("[data-testid='stFullScreenFrame']");
          const expanded = !!(frame && win.getComputedStyle(frame).position === "fixed");
          const host = root.parentElement;
          let availW;
          let availH;
          if (expanded) {{
            const frameStyle = win.getComputedStyle(frame);
            const padX = (parseFloat(frameStyle.paddingLeft) || 0) + (parseFloat(frameStyle.paddingRight) || 0);
            const padY = (parseFloat(frameStyle.paddingTop) || 0) + (parseFloat(frameStyle.paddingBottom) || 0);
            availW = Math.max(frame.clientWidth - padX, 1);
            availH = Math.max(frame.clientHeight - padY, 1);
          }} else {{
            availW = host ? host.clientWidth : FIG_W;
            availH = FIG_H;
          }}
          if (availW <= 0 || availH <= 0) return;
          const scale = expanded
            ? Math.min(availW / FIG_W, availH / FIG_H)
            : Math.min(1, availW / FIG_W);
          const chart = root.querySelector("[data-testid='stPlotlyChart']");
          applying = true;
          root.style.removeProperty("width");
          root.style.removeProperty("max-width");
          root.style.transform = "";
          root.style.transformOrigin = "";
          root.style.marginRight = "";
          root.style.marginBottom = "";
          if (expanded) {{
            root.style.removeProperty("height");
            root.style.removeProperty("max-height");
            root.style.removeProperty("flex");
            root.style.removeProperty("overflow");
            if (frame) frame.style.removeProperty("height");
          }} else {{
            const fittedH = (FIG_H * scale) + "px";
            root.style.setProperty("height", fittedH, "important");
            root.style.setProperty("max-height", fittedH, "important");
            root.style.setProperty("flex", "0 0 " + fittedH, "important");
            root.style.setProperty("overflow", "hidden", "important");
            if (frame) frame.style.setProperty("height", fittedH, "important");
          }}
          if (chart) {{
            chart.style.setProperty("width", (FIG_W * scale) + "px", "important");
            chart.style.setProperty("height", (FIG_H * scale) + "px", "important");
            chart.style.setProperty("max-width", "none", "important");
            chart.style.overflow = "hidden";
          }}
          plot.style.setProperty("width", FIG_W + "px", "important");
          plot.style.setProperty("height", FIG_H + "px", "important");
          plot.style.setProperty("max-width", "none", "important");
          const svg = plot.querySelector(".main-svg");
          if (svg) svg.style.setProperty("max-width", "none", "important");
          const needsSize = sizeDrifted(plot);
          const needsRanges = rangesDrifted(plot);
          const update = Object.assign({{}}, RANGES);
          if (needsSize || needsRanges) {{
            update.width = FIG_W;
            update.height = FIG_H;
            update.autosize = false;
          }}
          const relayout = (needsSize || needsRanges)
            ? win.Plotly.relayout(plot, update)
            : Promise.resolve();
          relayout.then(() => {{
            plot.style.transformOrigin = "top left";
            plot.style.transform = "scale(" + scale + ")";
            plot.style.marginRight = (FIG_W * (scale - 1)) + "px";
            plot.style.marginBottom = (FIG_H * (scale - 1)) + "px";
            applying = false;
            if (pending || sizeDrifted(plot) || rangesDrifted(plot)) {{
              pending = false;
              schedule();
            }}
          }}).catch(() => {{
            applying = false;
            if (pending) {{
              pending = false;
              schedule();
            }}
          }});
        }}
        function schedule() {{
          if (applying) {{
            pending = true;
            return;
          }}
          if (scheduled) return;
          scheduled = true;
          win.requestAnimationFrame(() => {{
            scheduled = false;
            apply();
          }});
        }}
        installReactLock();
        apply();
        win.addEventListener("resize", schedule);
        new MutationObserver(schedule).observe(doc.body, {{childList: true, subtree: true, attributes: true}});
        win.setTimeout(schedule, 50);
        win.setTimeout(schedule, 250);
        </script>
        """,
        height=0,
    )


def explorer_map_title(channel, shift_value, value_kind):
    """Descriptive map title for the current Map explorer channel."""
    if channel == cd.INTEGRATED_LABEL:
        return "Where the integrated 50–600 cm⁻¹ intensity<br>is higher or lower across the flake"
    if value_kind == "ratio":
        ratio_name = channel.replace(" ratio", "")
        return f"Where the {ratio_name} ratio<br>is higher or lower across the flake"
    label = f"{shift_value:.1f} cm⁻¹" if channel == cd.CUSTOM_LABEL else channel
    return f"Where the {label} intensity<br>is higher or lower across the flake"


def slice_figure(scan, frame, title, ix, iy, flip_y, value_kind="counts", display_title=None):
    """Map with the horizontal lineout above it and the vertical lineout beside it."""
    extent = cd.map_extent(scan)
    size = slice_figure_size(scan)
    map_w, map_h = size["map_w"], size["map_h"]
    left, right, top, bottom = size["left"], size["right"], size["top"], size["bottom"]
    gap_x, gap_y = size["gap_x"], size["gap_y"]
    top_h = size["top_h"]
    fig_w, fig_h = size["fig_w"], size["fig_h"]
    plot_w = fig_w - left - right
    plot_h = fig_h - top - bottom
    map_x1 = map_w / plot_w
    map_y1 = map_h / plot_h
    top_y0 = (map_h + gap_y) / plot_h
    side_x0 = (map_w + gap_x) / plot_w

    iy_grid, ix_grid = np.indices(frame.shape)
    custom = np.dstack([ix_grid, iy_grid])
    pick_x = np.tile(scan["x"], scan["ny"])
    pick_y = np.repeat(scan["y"], scan["nx"])
    pick_ix = np.tile(np.arange(scan["nx"]), scan["ny"])
    pick_iy = np.repeat(np.arange(scan["ny"]), scan["nx"])
    pick_custom = np.column_stack([pick_ix, pick_iy, frame[pick_iy, pick_ix]])
    low, high = cd.percentile_limits(frame, 2.0)
    x_sel = float(scan["x"][ix])
    y_sel = float(scan["y"][iy])
    y_range = [extent["y1"], extent["y0"]] if flip_y else [extent["y0"], extent["y1"]]
    value_format = ".0f" if value_kind == "counts" else ".3f"
    value_name = "counts" if value_kind == "counts" else title
    axis_label = "Counts" if value_kind == "counts" else ("Ratio" if value_kind == "ratio" else "Normalized intensity")

    figure = make_subplots(rows=2, cols=2, specs=[[{}, None], [{}, {}]])
    figure.add_trace(
        go.Scatter(
            x=scan["x"],
            y=frame[iy, :],
            mode="lines+markers",
            line=dict(color="#1f4e79", width=1.6),
            marker=dict(size=5),
            hovertemplate="x = %{x:.2f} µm<br>" + value_name + " = %{y:" + value_format + "}<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Heatmap(
            x=scan["x"],
            y=scan["y"],
            z=frame,
            customdata=custom,
            colorscale="Viridis",
            zmin=low,
            zmax=high,
            colorbar=dict(
                title=axis_label,
                thickness=14,
                lenmode="pixels",
                len=top_h - 28,
                x=(left + map_w + gap_x + 6) / fig_w,
                xanchor="left",
                y=1.0 - (top + top_h / 2) / fig_h,
                yanchor="middle",
            ),
            hovertemplate=(
                "pixel (%{customdata[0]}, %{customdata[1]})<br>"
                "x = %{x:.3f} µm<br>y = %{y:.3f} µm<br>"
                + title
                + " = %{z:"
                + value_format
                + "}<extra></extra>"
            ),
            showscale=True,
        ),
        row=2,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=pick_x,
            y=pick_y,
            mode="markers",
            marker=dict(size=18, color="rgba(0,0,0,0)"),
            customdata=pick_custom,
            hovertemplate=(
                "pixel (%{customdata[0]}, %{customdata[1]})<br>"
                "x = %{x:.3f} µm<br>y = %{y:.3f} µm<br>"
                + title
                + " = %{customdata[2]:"
                + value_format
                + "}<extra></extra>"
            ),
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=frame[:, ix],
            y=scan["y"],
            mode="lines+markers",
            line=dict(color="#1f4e79", width=1.6),
            marker=dict(size=5),
            hovertemplate="y = %{y:.2f} µm<br>" + value_name + " = %{x:" + value_format + "}<extra></extra>",
            showlegend=False,
        ),
        row=2,
        col=2,
    )
    figure.add_trace(
        go.Scatter(
            x=[x_sel],
            y=[y_sel],
            mode="markers",
            marker=dict(size=11, color="rgba(0,0,0,0)", line=dict(color="#111111", width=2)),
            hoverinfo="skip",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    figure.update_xaxes(domain=[0.0, map_x1], range=[extent["x0"], extent["x1"]], row=1, col=1)
    figure.update_yaxes(domain=[top_y0, 1.0], title_text=axis_label, row=1, col=1)
    figure.update_xaxes(
        domain=[0.0, map_x1],
        range=[extent["x0"], extent["x1"]],
        title_text="x (µm)",
        row=2,
        col=1,
    )
    figure.update_yaxes(domain=[0.0, map_y1], range=y_range, title_text="y (µm)", row=2, col=1)
    figure.update_xaxes(domain=[side_x0, 1.0], title_text=axis_label, row=2, col=2)
    figure.update_yaxes(domain=[0.0, map_y1], range=y_range, showticklabels=False, row=2, col=2)

    figure.add_vline(x=x_sel, line=dict(color="crimson", width=1.3), row=1, col=1)
    figure.add_vline(x=x_sel, line=dict(color="#111111", width=1), row=2, col=1)
    figure.add_hline(y=y_sel, line=dict(color="#111111", width=1), row=2, col=1)
    figure.add_hline(y=y_sel, line=dict(color="crimson", width=1.3), row=2, col=2)

    figure.update_layout(
        template="plotly_white",
        autosize=False,
        width=fig_w,
        height=fig_h,
        margin=dict(l=left, r=right, t=top, b=bottom, autoexpand=False),
        title=dict(
            text=title if display_title is None else display_title,
            x=0.0,
            xanchor="left",
            font=dict(size=15),
        ),
        dragmode=False,
        clickmode="event+select",
        hovermode="closest",
    )
    figure.update_xaxes(showticklabels=False, row=1, col=1)
    figure.update_xaxes(matches=None, fixedrange=True)
    figure.update_yaxes(matches=None, fixedrange=True)
    return figure


def intensity_axis_title(reference):
    if reference == cd.NORM_COUNTS:
        return "Counts"
    return "Normalized intensity"


def spectrum_figure(scan, peaks, ix, iy, shift_value, show_mean, reference):
    spectrum = cd.normalize_spectrum(scan, peaks, scan["cube"][iy, ix], reference)
    mean = cd.normalize_spectrum(scan, peaks, scan["mean"], reference)
    mask = scan["shift"] >= 50.0
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=scan["shift"][mask],
            y=spectrum[mask],
            mode="lines",
            name=f"pixel ({ix}, {iy})",
            line=dict(color="#1f4e79", width=1.6),
        )
    )
    if show_mean:
        figure.add_trace(
            go.Scatter(
                x=scan["shift"][mask],
                y=mean[mask],
                mode="lines",
                name="map mean",
                line=dict(color="#888888", width=1.2, dash="dash"),
            )
        )
    for peak in peaks:
        figure.add_vline(x=peak["shift"], line=dict(color="#cccccc", width=1))
    if shift_value is not None:
        figure.add_vline(x=shift_value, line=dict(color="crimson", width=1.4))
        index = cd.nearest_index(scan["shift"], shift_value)
        figure.add_trace(
            go.Scatter(
                x=[scan["shift"][index]],
                y=[spectrum[index]],
                mode="markers",
                name="selected shift",
                marker=dict(color="crimson", size=8),
            )
        )
    figure.update_layout(
        template="plotly_white",
        height=430,
        margin=dict(l=50, r=20, t=74, b=78),
        title=dict(
            text="What the Raman spectrum<br>of the selected pixel looks like",
            x=0.0,
            xanchor="left",
            font=dict(size=15),
        ),
        xaxis_title="Raman shift (cm⁻¹)",
        yaxis_title=intensity_axis_title(reference),
        legend=dict(orientation="h", yanchor="top", y=-0.22, x=0),
        xaxis=dict(range=[50, 600]),
    )
    return figure


def overview_spectrum(scan, peaks, reference):
    mask = (scan["shift"] >= 50.0) & (scan["shift"] <= 600.0)
    mean = cd.normalize_spectrum(scan, peaks, scan["mean"], reference)
    median = cd.normalize_spectrum(scan, peaks, scan["median"], reference)
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=scan["shift"][mask],
            y=mean[mask],
            mode="lines",
            name="Mean",
            line=dict(color="#1f4e79", width=2),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=scan["shift"][mask],
            y=median[mask],
            mode="lines",
            name="Median",
            line=dict(color="#c47b17", width=1.4),
        )
    )
    for peak in peaks:
        figure.add_vline(x=peak["shift"], line=dict(color="#bbbbbb", width=1))
        figure.add_annotation(
            x=peak["shift"],
            y=float(mean[peak["index"]]),
            text=f"{peak['shift']:.0f}",
            showarrow=False,
            yshift=10,
            font=dict(size=10, color="#333333"),
        )
    figure.update_layout(
        template="plotly_white",
        height=420,
        margin=dict(l=50, r=20, t=20, b=45),
        xaxis_title="Raman shift (cm⁻¹)",
        yaxis_title=intensity_axis_title(reference),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return figure


def metadata_table(scan):
    header = scan["header"]
    rows = [
        ("Sample / title", cd.header_value(header, "Title")),
        ("Formula", cd.FORMULA),
        ("Date", cd.header_value(header, "Date", "Acquired")),
        ("Instrument", cd.header_value(header, "Instrument")),
        ("Laser", cd.header_value(header, "Laser")),
        ("Filter", cd.header_value(header, "Filter")),
        ("Objective", cd.header_value(header, "Objective")),
        ("Grating", cd.header_value(header, "Grating")),
        ("Acquisition time (s)", cd.header_value(header, "Acq. time (s)")),
        ("Laser polarization", cd.header_value(header, "Laser pol")),
        ("Raman polarization", cd.header_value(header, "Raman pol")),
        ("Spectral resolution (cm⁻¹)", cd.header_value(header, "Spectral res.(cm-¹)", "Spectral res.(cm-1)")),
        ("Map size", f"{scan['nx']} × {scan['ny']}  ({scan['nx'] * scan['ny']} spectra)"),
        ("x range (µm)", f"{scan['x'][0]:.2f} to {scan['x'][-1]:.2f}"),
        ("y range (µm)", f"{scan['y'][0]:.2f} to {scan['y'][-1]:.2f}"),
        ("Step (µm)", f"{np.median(np.diff(scan['x'])):.2f} × {np.median(np.diff(scan['y'])):.2f}"),
        ("Shift range (cm⁻¹)", f"{scan['shift'][0]:.1f} to {scan['shift'][-1]:.1f}"),
    ]
    return pd.DataFrame(rows, columns=["Field", "Value"])


def peak_table(peaks):
    return pd.DataFrame(
        [
            {
                "Peak": peak["label"],
                "Measured (cm⁻¹)": round(peak["shift"], 1),
                "Assignment": peak["assignment"],
                "Mean counts": round(peak["mean"], 1),
                "Map CV": round(peak["cv"], 3),
            }
            for peak in peaks
        ]
    )


def render_overview(scan, peaks, spikes, integrated):
    left, right = st.columns([1.05, 1.2], gap="large")
    with left:
        st.subheader("Acquisition")
        st.dataframe(metadata_table(scan), width="stretch", hide_index=True)
        st.subheader("Map QC")
        integ_mean = float(integrated.mean())
        integ_cv = float(integrated.std() / integ_mean) if integ_mean else float("nan")
        st.write(
            f"Integrated 50–600 cm⁻¹ mean {integ_mean:.0f} counts, CV {integ_cv:.3f}. "
            f"{int(spikes.sum())} of {spikes.size} pixels have a spike ≥ 400 counts above 800 cm⁻¹."
        )
        if spikes.any():
            flagged = np.argwhere(spikes)
            labels = [
                f"pixel ({int(ix)}, {int(iy)}) at x={scan['x'][int(ix)]:.2f} µm, y={scan['y'][int(iy)]:.2f} µm"
                for iy, ix in flagged
            ]
            st.caption("Flagged pixels: " + "; ".join(labels))
    with right:
        st.subheader("Mean spectrum")
        st.plotly_chart(
            overview_spectrum(scan, peaks, st.session_state.norm_ref),
            width="stretch",
            theme=None,
            config=PLOT,
        )
        st.caption(
            "This chart shows the mean and median Raman spectra of the mapped area from 50 to 600 cm⁻¹. "
            "The markers label the named peaks, and the intensity scale follows the \"Normalize by\" user selection."
        )
        st.dataframe(peak_table(peaks), width="stretch", hide_index=True)

    st.subheader("Optical images")
    st.caption(
        "These are the optical images of the flake and the LabSpec views recorded with the Raman map. "
        "They show the sample shape, surface banding, and the mapped area."
    )
    images = cd.image_paths()
    for start in range(0, len(images), 4):
        cols = st.columns(4)
        for col, (path, caption) in zip(cols, images[start : start + 4]):
            col.image(str(path), caption=caption, width="stretch")


def ratio_map_size(scan, top=36):
    map_w, map_h = cd.map_view_size(scan, max_side=360)
    left, right, bottom = 58, 72, 48
    return map_w, map_h, left + map_w + right, top + map_h + bottom


def ratio_map_figure(
    scan,
    frame,
    title,
    ix,
    iy,
    flip_y,
    colorbar_title="Ratio",
    value_format=".3f",
    line=None,
    hover_label=None,
    top=36,
    title_size=None,
):
    """Compact ratio map with the shared pixel marked."""
    extent = cd.map_extent(scan)
    map_w, map_h, fig_w, fig_h = ratio_map_size(scan, top=top)
    left, right, bottom = 58, 72, 48
    hover_name = title if hover_label is None else hover_label
    title_font = {} if title_size is None else {"size": title_size}
    iy_grid, ix_grid = np.indices(frame.shape)
    pick_x = np.tile(scan["x"], scan["ny"])
    pick_y = np.repeat(scan["y"], scan["nx"])
    pick_ix = np.tile(np.arange(scan["nx"]), scan["ny"])
    pick_iy = np.repeat(np.arange(scan["ny"]), scan["nx"])
    pick_custom = np.column_stack([pick_ix, pick_iy, frame[pick_iy, pick_ix]])
    low, high = cd.percentile_limits(frame, 2.0)
    y_range = [extent["y1"], extent["y0"]] if flip_y else [extent["y0"], extent["y1"]]
    figure = go.Figure()
    figure.add_trace(
        go.Heatmap(
            x=scan["x"],
            y=scan["y"],
            z=frame,
            customdata=np.dstack([ix_grid, iy_grid]),
            colorscale="Viridis",
            zmin=low,
            zmax=high,
            colorbar=dict(title=colorbar_title, thickness=12, len=0.78, x=1.02, xanchor="left"),
            hovertemplate=(
                "pixel (%{customdata[0]}, %{customdata[1]})<br>"
                "x = %{x:.3f} µm<br>y = %{y:.3f} µm<br>"
                + hover_name
                + " = %{z:"
                + value_format
                + "}<extra></extra>"
            ),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=pick_x,
            y=pick_y,
            mode="markers",
            marker=dict(size=14, color="rgba(0,0,0,0)"),
            customdata=pick_custom,
            hovertemplate=(
                "pixel (%{customdata[0]}, %{customdata[1]})<br>"
                "x = %{x:.3f} µm<br>y = %{y:.3f} µm<br>"
                + hover_name
                + " = %{customdata[2]:"
                + value_format
                + "}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[float(scan["x"][ix])],
            y=[float(scan["y"][iy])],
            mode="markers",
            marker=dict(size=11, color="rgba(0,0,0,0)", line=dict(color="#111111", width=2)),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    if line is not None:
        figure.add_trace(
            go.Scatter(
                x=[float(scan["x"][line[0]]), float(scan["x"][line[2]])],
                y=[float(scan["y"][line[1]]), float(scan["y"][line[3]])],
                mode="lines+markers",
                line=dict(color="crimson", width=2),
                marker=dict(size=8, color="crimson"),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    figure.update_layout(
        template="plotly_white",
        autosize=False,
        width=fig_w,
        height=fig_h,
        margin=dict(l=left, r=right, t=top, b=bottom, autoexpand=False),
        title=dict(text=title, x=0.0, xanchor="left", font=title_font),
        dragmode=False,
        clickmode="event+select",
        xaxis=dict(title="x (µm)", range=[extent["x0"], extent["x1"]], fixedrange=True, constrain="domain"),
        yaxis=dict(
            title="y (µm)",
            range=y_range,
            fixedrange=True,
            scaleanchor="x",
            scaleratio=1,
            constrain="domain",
        ),
    )
    return figure


def scatter_figure(x_values, y_values, custom, selected, x_title, y_title, spikes, hide_spikes, title=None):
    x_plot = np.asarray(x_values, dtype=float).copy()
    y_plot = np.asarray(y_values, dtype=float).copy()
    if hide_spikes:
        x_plot[spikes] = np.nan
        y_plot[spikes] = np.nan
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=x_plot.ravel(),
            y=y_plot.ravel(),
            mode="markers",
            marker=dict(size=8, color="#1f4e79"),
            customdata=custom,
            hovertemplate=(
                "pixel (%{customdata[0]}, %{customdata[1]})<br>"
                + x_title
                + " = %{x:.3f}<br>"
                + y_title
                + " = %{y:.3f}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    ix, iy = selected
    if not (hide_spikes and spikes[iy, ix]):
        figure.add_trace(
            go.Scatter(
                x=[float(x_values[iy, ix])],
                y=[float(y_values[iy, ix])],
                mode="markers",
                marker=dict(size=13, color="rgba(0,0,0,0)", line=dict(color="crimson", width=2)),
                customdata=[[ix, iy]],
                hoverinfo="skip",
                showlegend=False,
            )
        )
    figure.update_layout(
        template="plotly_white",
        height=390,
        margin=dict(l=58, r=20, t=58, b=48),
        title=dict(
            text=f"{y_title} vs {x_title}" if title is None else title,
            x=0.0,
            xanchor="left",
            font=dict(size=14),
        ),
        xaxis_title=x_title,
        yaxis_title=y_title,
        dragmode=False,
        clickmode="event+select",
    )
    figure.update_xaxes(fixedrange=True)
    figure.update_yaxes(fixedrange=True)
    return figure


def render_shared_controls(scan):
    st.caption(
        "Pixel, Flip Y axis, and Hide spikes are shared by the map tabs. "
        "The \"Normalize by\" user selection sets the intensity maps and spectra to Counts or to a 0–1 scale divided by the chosen reference."
    )
    controls = st.columns([0.8, 0.8, 0.8, 0.8, 1.4])
    with controls[0]:
        st.slider("x pixel", 0, scan["nx"] - 1, key="ix")
    with controls[1]:
        st.slider("y pixel", 0, scan["ny"] - 1, key="iy")
    with controls[2]:
        st.checkbox(
            "Flip Y axis",
            key="flip_y",
            help="LabSpec draws the map with y increasing downward. Turn this off for y increasing upward.",
        )
    with controls[3]:
        st.checkbox("Hide spikes", key="hide_spikes")
    with controls[4]:
        st.selectbox(
            "Normalize by",
            list(cd.NORM_CHOICES),
            key="norm_ref",
            help="Counts keeps raw intensities. The other choices divide each intensity map and spectrum by that reference, so the display is a normalized intensity near 0 to 1. Ratio maps do not change, because both peaks are divided by the same reference.",
        )


def render_phase(scan, peaks, spikes):
    ix = int(st.session_state.ix)
    iy = int(st.session_state.iy)
    reference = st.session_state.norm_ref
    hide_spikes = bool(st.session_state.hide_spikes)
    flip_y = bool(st.session_state.flip_y)
    ratio_104 = cd.ratio_frame(scan, peaks, "104 cm⁻¹", "136 cm⁻¹")
    ratio_315 = cd.ratio_frame(scan, peaks, "315 cm⁻¹", "136 cm⁻¹")
    if hide_spikes:
        ratio_104 = ratio_104.copy()
        ratio_315 = ratio_315.copy()
        ratio_104[spikes] = np.nan
        ratio_315[spikes] = np.nan
    st.caption(
        f"pixel ({ix}, {iy})  ·  x = {scan['x'][ix]:.2f} µm  ·  y = {scan['y'][iy]:.2f} µm  ·  "
        f"104/136 = {format_map_value(ratio_104[iy, ix], 'ratio')}  ·  "
        f"315/136 = {format_map_value(ratio_315[iy, ix], 'ratio')}"
        + ("  ·  spike pixel" if spikes[iy, ix] else "")
    )
    st.markdown(
        "These charts look for regions of the flake where the relative strengths of the 104, 136, and 315 cm⁻¹ peaks change. "
        "The 100× optical images show surface banding, and these maps test whether that banding also appears in the Raman intensities."
    )
    st.markdown(
        "Each ratio map divides one peak intensity by the 136 cm⁻¹ intensity at the same pixel. "
        "136 cm⁻¹ is the reference because its fitted position stays nearly the same across the map. "
        "A higher ratio means that peak is strong compared with 136 cm⁻¹ at that pixel. "
        "The ratio maps use the measured peak intensities, so the \"Normalize by\" user selection does not change them. "
        "Compare the two ratio maps with each other: the same bands on both maps mean the 104 cm⁻¹ and 315 cm⁻¹ peaks are changing together relative to 136 cm⁻¹."
    )
    st.markdown(
        "The scatter plots place every map pixel by two normalized peak intensities. "
        "Pixels that stay in one tight cloud have a similar balance of those peaks. "
        "A spread into separate groups means some regions have a different peak balance. "
        "Counts plots those scatter axes relative to 268 cm⁻¹. The other choices use the \"Normalize by\" user selection as the scatter reference."
    )

    phase_top = 64
    map_w, map_h, fig_w, fig_h = ratio_map_size(scan, top=phase_top)
    map_cols = st.columns(2, gap="large")
    for col, frame, title, hover, key in (
        (
            map_cols[0],
            ratio_104,
            "Where the 104 cm⁻¹ peak is strong<br>or weak compared with 136 cm⁻¹",
            "104/136 ratio",
            "phase-ratio-104",
        ),
        (
            map_cols[1],
            ratio_315,
            "Where the 315 cm⁻¹ peak is strong<br>or weak compared with 136 cm⁻¹",
            "315/136 ratio",
            "phase-ratio-315",
        ),
    ):
        with col:
            st.plotly_chart(
                ratio_map_figure(
                    scan,
                    frame,
                    title,
                    ix,
                    iy,
                    flip_y,
                    hover_label=hover,
                    top=phase_top,
                    title_size=14,
                ),
                width="content",
                height="content",
                theme=None,
                config={"displaylogo": False, "scrollZoom": False, "responsive": False},
                on_select="rerun",
                selection_mode="points",
                key=key,
            )
            lock_slice_view(fig_w, fig_h, key, map_axis_ranges(scan, flip_y))
            if key == "phase-ratio-104":
                st.caption(
                    "This is a map of the 104 cm⁻¹ intensity divided by the 136 cm⁻¹ intensity at each pixel. "
                    "The open circle marks the selected pixel."
                )
            else:
                st.caption(
                    "This is a map of the 315 cm⁻¹ intensity divided by the 136 cm⁻¹ intensity at each pixel. "
                    "The open circle marks the selected pixel."
                )

    scatter_ref = cd.NORM_268 if reference == cd.NORM_COUNTS else reference
    x_104 = cd.normalized_frame(scan, peaks, "104 cm⁻¹", scatter_ref)
    y_136 = cd.normalized_frame(scan, peaks, "136 cm⁻¹", scatter_ref)
    y_315 = cd.normalized_frame(scan, peaks, "315 cm⁻¹", scatter_ref)
    iy_grid, ix_grid = np.indices(ratio_104.shape)
    custom = np.column_stack([ix_grid.ravel(), iy_grid.ravel()])
    ref_short = "268 cm⁻¹" if scatter_ref == cd.NORM_268 else "integrated"
    scatter_cols = st.columns(2, gap="large")
    with scatter_cols[0]:
        st.plotly_chart(
            scatter_figure(
                x_104,
                y_136,
                custom,
                (ix, iy),
                f"104 cm⁻¹ / {ref_short}",
                f"136 cm⁻¹ / {ref_short}",
                spikes,
                hide_spikes,
                title="How the 104 cm⁻¹ and 136 cm⁻¹<br>intensities compare from pixel to pixel",
            ),
            width="stretch",
            theme=None,
            config={"displaylogo": False, "scrollZoom": False},
            on_select="rerun",
            selection_mode="points",
            key="phase-scatter-104-136",
        )
        st.caption(
            "Each point is one map pixel, plotted by its normalized 104 cm⁻¹ and 136 cm⁻¹ intensities. "
            "The open circle marks the selected pixel."
        )
    with scatter_cols[1]:
        st.plotly_chart(
            scatter_figure(
                x_104,
                y_315,
                custom,
                (ix, iy),
                f"104 cm⁻¹ / {ref_short}",
                f"315 cm⁻¹ / {ref_short}",
                spikes,
                hide_spikes,
                title="How the 104 cm⁻¹ and 315 cm⁻¹<br>intensities compare from pixel to pixel",
            ),
            width="stretch",
            theme=None,
            config={"displaylogo": False, "scrollZoom": False},
            on_select="rerun",
            selection_mode="points",
            key="phase-scatter-315-104",
        )
        st.caption(
            "Each point is one map pixel, plotted by its normalized 104 cm⁻¹ and 315 cm⁻¹ intensities. "
            "The open circle marks the selected pixel."
        )
    st.caption("Click a ratio-map pixel or a scatter point to select that pixel.")


def render_explorer(scan, peaks, spikes, integrated):
    st.session_state.peak_table = peaks
    shift_options = [float(value) for value in scan["shift"] if 50.0 <= value <= 600.0]
    controls = st.columns([1.4, 1.2])
    with controls[0]:
        st.selectbox(
            "Map channel",
            channel_choices(peaks),
            key="channel",
            on_change=on_channel_change,
        )
    with controls[1]:
        st.select_slider(
            "Raman shift (cm⁻¹)",
            options=shift_options,
            key="shift_value",
            on_change=on_shift_change,
            format_func=lambda value: f"{value:.1f}",
            disabled=st.session_state.channel == cd.INTEGRATED_LABEL
            or cd.derived_channel(st.session_state.channel) is not None,
        )

    ix = int(st.session_state.ix)
    iy = int(st.session_state.iy)
    frame, title, shift_value, value_kind = current_frame(scan, peaks, spikes, integrated)
    st.caption(
        f"pixel ({ix}, {iy})  ·  x = {scan['x'][ix]:.2f} µm  ·  y = {scan['y'][iy]:.2f} µm  ·  "
        f"{title}  ·  {format_map_value(frame[iy, ix], value_kind)}"
        + ("  ·  spike pixel" if spikes[iy, ix] else "")
    )

    fig_w, fig_h = slice_figure_size(scan)["fig_w"], slice_figure_size(scan)["fig_h"]
    extent = cd.map_extent(scan)
    y_range = [extent["y1"], extent["y0"]] if st.session_state.flip_y else [extent["y0"], extent["y1"]]
    map_col, spectrum_col = st.columns([1.32, 1.0], gap="large")
    with map_col:
        st.plotly_chart(
            slice_figure(
                scan,
                frame,
                title,
                ix,
                iy,
                st.session_state.flip_y,
                value_kind,
                display_title=explorer_map_title(
                    st.session_state.channel, st.session_state.shift_value, value_kind
                ),
            ),
            width="content",
            height="content",
            theme=None,
            config={"displaylogo": False, "scrollZoom": False, "responsive": False},
            on_select="rerun",
            selection_mode="points",
            key="cips-map",
        )
        lock_slice_view(
            fig_w,
            fig_h,
            ranges={
                "xaxis.range": [extent["x0"], extent["x1"]],
                "xaxis2.range": [extent["x0"], extent["x1"]],
                "yaxis2.range": y_range,
                "yaxis3.range": y_range,
            },
        )
        if value_kind == "ratio":
            map_caption = (
                f"This is a Raman map of the {title}. Each pixel is that peak ratio at one map position. "
            )
        elif st.session_state.channel == cd.INTEGRATED_LABEL:
            map_caption = (
                "This is a Raman map of the integrated 50–600 cm⁻¹ intensity. "
                "Each pixel is that integrated intensity, shown in Counts or as a normalized intensity according to the \"Normalize by\" user selection. "
            )
        else:
            map_caption = (
                "This is a Raman map of the sample. Each pixel is the intensity of the chosen Raman shift, "
                "shown in Counts or as a normalized intensity according to the \"Normalize by\" user selection. "
            )
        st.caption(
            map_caption
            + "The horizontal and vertical lines are crosshairs through the selected pixel, and the traces above and beside the map are the profiles along those lines."
        )
        st.caption("Click a map pixel or use the sliders to move the crosshairs.")
    with spectrum_col:
        st.checkbox("Overlay map mean", key="show_mean")
        st.plotly_chart(
            spectrum_figure(
                scan, peaks, ix, iy, shift_value, st.session_state.show_mean, st.session_state.norm_ref
            ),
            width="stretch",
            theme=None,
            config=PLOT,
        )
        st.caption(
            "This is the Raman spectrum of the selected pixel. "
            "The dashed trace is the map mean when that overlay is on, and the red marker is the Raman shift shown on the map. "
            "The intensity scale follows the \"Normalize by\" user selection."
        )

    st.markdown(
        "This tab inspects one Raman channel and one pixel at a time. "
        "The map shows how that channel changes across the flake. "
        "Map channel chooses a named peak, the integrated 50–600 cm⁻¹ intensity, a custom Raman shift, or a 104/136 or 315/136 ratio. "
        "For intensity channels, the \"Normalize by\" user selection sets the map to Counts or to a normalized intensity. "
        "Ratio maps use the measured peak intensities, so that selection does not change them."
    )
    st.markdown(
        "The black lines are crosshairs through the selected pixel. "
        "The trace above the map is the intensity along the horizontal line through that pixel, and the trace beside the map is the intensity along the vertical line. "
        "Together they show whether the selected pixel sits on a bright band, a dark band, or a local peak or dip."
    )
    st.markdown(
        "The spectrum beside the map is the Raman spectrum of the selected pixel from 50 to 600 cm⁻¹. "
        "The red marker is the Raman shift shown on the map. "
        "When Overlay map mean is on, the dashed trace is the average spectrum of the mapped area, so the selected pixel can be compared with the rest of the flake. "
        "The intensity scale follows the \"Normalize by\" user selection. "
        "The images below are the 100× view of the mapped area and the LabSpec map grid, for placing the selected pixel relative to the flake and the optical banding."
    )

    st.markdown("Where the mapped area sits on the flake")
    optical = cd.DATA_DIR / "CIPS_250515A_map.jpg"
    grid = cd.DATA_DIR / "CIPS_RamanMap.png"
    image_cols = st.columns(2, gap="large")
    with image_cols[0]:
        if optical.exists():
            st.image(str(optical), caption="100× mapped area", width="stretch")
    with image_cols[1]:
        if grid.exists():
            st.image(str(grid), caption="LabSpec map grid", width="stretch")


@st.cache_data(show_spinner="Fitting peak positions and FWHM")
def cached_fits():
    scan, _peaks, _spikes, _integrated = cached_scan()
    return cd.fit_peak_maps(scan)


@st.cache_data(show_spinner=False)
def cached_optical():
    scan, _peaks, _spikes, _integrated = cached_scan()
    return cd.optical_registration(scan)


def blank_spikes(frame, spikes):
    if not st.session_state.hide_spikes:
        return frame
    out = np.asarray(frame, dtype=float).copy()
    out[spikes] = np.nan
    return out


def show_locked_map(
    scan,
    frame,
    title,
    ix,
    iy,
    key,
    colorbar_title,
    value_format=".3f",
    line=None,
    hover_label=None,
    top=36,
    title_size=None,
):
    _map_w, _map_h, fig_w, fig_h = ratio_map_size(scan, top=top)
    st.plotly_chart(
        ratio_map_figure(
            scan,
            frame,
            title,
            ix,
            iy,
            st.session_state.flip_y,
            colorbar_title=colorbar_title,
            value_format=value_format,
            line=line,
            hover_label=hover_label,
            top=top,
            title_size=title_size,
        ),
        width="content",
        height="content",
        theme=None,
        config={"displaylogo": False, "scrollZoom": False, "responsive": False},
        on_select="rerun",
        selection_mode="points",
        key=key,
    )
    lock_slice_view(fig_w, fig_h, key, map_axis_ranges(scan, st.session_state.flip_y))


def fit_spectrum_figure(scan, peaks, ix, iy, label, reference):
    raw = scan["cube"][iy, ix]
    scale = cd.spectrum_reference(scan, peaks, raw, reference)
    spectrum = cd.normalize_spectrum(scan, peaks, raw, reference)
    low, high = cd.fit_display_window(label)
    mask = (scan["shift"] >= low) & (scan["shift"] <= high)
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=scan["shift"][mask],
            y=spectrum[mask],
            mode="lines+markers",
            name=f"pixel ({ix}, {iy})",
            line=dict(color="#1f4e79", width=1.6),
        )
    )
    curve = cd.fitted_curve(scan, raw, label)
    if curve is not None:
        curve_y = curve[1] if reference == cd.NORM_COUNTS or not np.isfinite(scale) or scale == 0 else curve[1] / scale
        figure.add_trace(
            go.Scatter(
                x=curve[0],
                y=curve_y,
                mode="lines",
                name="fit",
                line=dict(color="crimson", width=1.6),
            )
        )
    figure.update_layout(
        template="plotly_white",
        height=360,
        margin=dict(l=50, r=20, t=72, b=45),
        title=dict(
            text="Check that the fitted curve follows the selected-pixel spectrum",
            x=0.0,
            xanchor="left",
            font=dict(size=16),
        ),
        xaxis_title="Raman shift (cm⁻¹)",
        yaxis_title=intensity_axis_title(reference),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return figure


def render_fits(scan, peaks, spikes):
    position, width = cached_fits()
    ix = int(st.session_state.ix)
    iy = int(st.session_state.iy)
    st.selectbox("Fitted peak", list(cd.FIT_PEAKS), key="fit_peak")
    label = st.session_state.fit_peak
    pos_map = blank_spikes(position[label], spikes)
    width_map = blank_spikes(width[label], spikes)
    st.caption(
        f"pixel ({ix}, {iy})  ·  x = {scan['x'][ix]:.2f} µm  ·  y = {scan['y'][iy]:.2f} µm  ·  "
        f"{label} position {format_map_value(pos_map[iy, ix], 'fit')} cm⁻¹  ·  "
        f"FWHM {format_map_value(width_map[iy, ix], 'fit')} cm⁻¹"
        + ("  ·  spike pixel" if spikes[iy, ix] else "")
    )
    st.markdown(
        "These charts show where the chosen peak sits on the Raman shift axis, and what its FWHM is, "
        "at every map pixel. FWHM is the full width at half maximum. "
        "The intensity maps on the other tabs show how strong a peak is. "
        "A change in peak position can come from a change in local bonding, composition, or strain. "
        "A larger FWHM means a less uniform local environment, or extra overlap from neighboring peaks."
    )
    st.markdown(
        "Compare these maps with the 104/136 ratio map on the Phase contrast tab. "
        "The same spatial bands on a position or FWHM map mean the peak shape is changing in those regions. "
        "Even position and FWHM maps, together with bands on the ratio map, mean those bands are mainly a change in relative intensity. "
        "The lower chart checks the fit for the selected pixel: the blue points are the measured spectrum, "
        "and the red curve is the model used for that pixel’s position and FWHM."
    )
    st.markdown(
        "104, 122, and 136 cm⁻¹ come from a three-peak fit across 90–150 cm⁻¹. "
        "The 104 cm⁻¹ peak is a shoulder beside the stronger 122 cm⁻¹ peak, so its fitted FWHM is less tightly constrained. "
        "248 and 268 cm⁻¹ come from a three-peak fit across 236–290 cm⁻¹, because those bands overlap and the 268 cm⁻¹ peak has a high-shift shoulder. "
        "The named 248 cm⁻¹ channel is the intensity on the low-shift side of that group, and the fitted center of that band sits near 254 cm⁻¹. "
        "556 cm⁻¹ comes from a two-peak fit that also includes the neighboring band near 578 cm⁻¹. "
        "The other named peaks use a single-peak fit in a window around each peak. "
        "The stated spectral resolution is 18.6 cm⁻¹, so FWHM differences smaller than that are limited by the measurement."
    )
    fit_top = 64
    cols = st.columns(2, gap="large")
    with cols[0]:
        show_locked_map(
            scan,
            pos_map,
            f"Where the {label} peak sits<br>on the Raman shift axis",
            ix,
            iy,
            "fit-position",
            "cm⁻¹",
            ".2f",
            hover_label=f"{label} position",
            top=fit_top,
            title_size=14,
        )
        st.caption(
            f"This map shows the fitted center of the {label} peak at each pixel, in cm⁻¹. "
            "The open circle marks the selected pixel."
        )
    with cols[1]:
        show_locked_map(
            scan,
            width_map,
            f"How large the {label} peak FWHM is",
            ix,
            iy,
            "fit-width",
            "FWHM",
            ".2f",
            hover_label=f"{label} FWHM",
            top=fit_top,
            title_size=14,
        )
        st.caption(
            f"This map shows the fitted FWHM of the {label} peak at each pixel, in cm⁻¹. "
            "The open circle marks the selected pixel."
        )
    st.plotly_chart(
        fit_spectrum_figure(scan, peaks, ix, iy, label, st.session_state.norm_ref),
        width="stretch",
        theme=None,
        config=PLOT,
    )
    st.caption(
        "This is the selected-pixel spectrum in the fitting window, with the fitted curve drawn over the measured points. "
        "The intensity scale follows the \"Normalize by\" user selection."
    )
    st.caption("Click a position or FWHM map to select that pixel.")


def line_profile_figure(distance, ratio_104, ratio_315, pos_104):
    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            "How the peak ratios change along the line",
            "How the 104 cm⁻¹ peak position changes along the line",
        ),
    )
    figure.add_trace(
        go.Scatter(x=distance, y=ratio_104, mode="lines+markers", name="104/136 ratio", line=dict(width=1.6)),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(x=distance, y=ratio_315, mode="lines+markers", name="315/136 ratio", line=dict(width=1.6)),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=distance,
            y=pos_104,
            mode="lines+markers",
            name="104 cm⁻¹ position",
            line=dict(width=1.6, color="#1f4e79"),
        ),
        row=2,
        col=1,
    )
    figure.update_yaxes(title_text="Ratio", row=1, col=1, fixedrange=True)
    figure.update_yaxes(title_text="Position (cm⁻¹)", row=2, col=1, fixedrange=True)
    figure.update_xaxes(title_text="Distance along line (µm)", row=2, col=1, fixedrange=True)
    figure.update_xaxes(fixedrange=True, row=1, col=1)
    figure.update_layout(
        template="plotly_white",
        height=600,
        margin=dict(l=55, r=20, t=78, b=78),
        title=dict(
            text="How the Raman contrast changes along the chosen line",
            x=0.0,
            xanchor="left",
            font=dict(size=16),
        ),
        legend=dict(orientation="h", yanchor="top", y=-0.16, x=0),
    )
    return figure


def render_line(scan, peaks, spikes):
    position, _width = cached_fits()
    ix = int(st.session_state.ix)
    iy = int(st.session_state.iy)
    controls = st.columns([1.2, 0.8, 0.7, 0.7, 0.7, 0.7])
    with controls[0]:
        st.selectbox("Profile channel", ["104/136 ratio", "315/136 ratio"], key="line_channel")
    with controls[1]:
        st.radio("Next map click sets", ["Start", "End"], key="line_target", horizontal=True)
    with controls[2]:
        st.slider("Start x", 0, scan["nx"] - 1, key="line_x0")
    with controls[3]:
        st.slider("Start y", 0, scan["ny"] - 1, key="line_y0")
    with controls[4]:
        st.slider("End x", 0, scan["nx"] - 1, key="line_x1")
    with controls[5]:
        st.slider("End y", 0, scan["ny"] - 1, key="line_y1")

    channel = st.session_state.line_channel
    if channel == "104/136 ratio":
        frame = cd.ratio_frame(scan, peaks, "104 cm⁻¹", "136 cm⁻¹")
    else:
        frame = cd.ratio_frame(scan, peaks, "315 cm⁻¹", "136 cm⁻¹")
    frame = blank_spikes(frame, spikes)
    line = (
        int(st.session_state.line_x0),
        int(st.session_state.line_y0),
        int(st.session_state.line_x1),
        int(st.session_state.line_y1),
    )
    pixels = cd.line_pixels(*line)
    distance = []
    ratio_104 = []
    ratio_315 = []
    pos_104 = []
    start_x = float(scan["x"][line[0]])
    start_y = float(scan["y"][line[1]])
    ratio_104_map = blank_spikes(cd.ratio_frame(scan, peaks, "104 cm⁻¹", "136 cm⁻¹"), spikes)
    ratio_315_map = blank_spikes(cd.ratio_frame(scan, peaks, "315 cm⁻¹", "136 cm⁻¹"), spikes)
    pos_map = blank_spikes(position["104 cm⁻¹"], spikes)
    for px, py in pixels:
        distance.append(float(np.hypot(scan["x"][px] - start_x, scan["y"][py] - start_y)))
        ratio_104.append(float(ratio_104_map[py, px]))
        ratio_315.append(float(ratio_315_map[py, px]))
        pos_104.append(float(pos_map[py, px]))

    st.caption(
        f"line from pixel ({line[0]}, {line[1]}) to ({line[2]}, {line[3]})  ·  "
        f"{len(pixels)} pixels  ·  selected pixel ({ix}, {iy})"
    )
    st.markdown(
        "This tab follows one straight path across the flake and shows how the Raman contrast changes along that path. "
        "The map shows the selected ratio and the line from the start pixel to the end pixel. "
        "The chart below reads the pixels that fall under that line."
    )
    st.markdown(
        "The upper panel plots the 104/136 and 315/136 ratios against distance in µm. "
        "A step, or a repeating rise and fall, means the relative peak strengths change along the line. "
        "A nearly flat trace means those ratios stay similar along that path. "
        "The lower panel plots the fitted 104 cm⁻¹ position along the same line, so a ratio change can be compared with a shift in where the 104 cm⁻¹ peak sits."
    )
    st.markdown(
        "Profile channel chooses which ratio is drawn on the map. "
        "The profile chart always shows both ratios and the 104 cm⁻¹ position. "
        "Click the map, or use the sliders, to move the start or end of the line."
    )
    ratio_name = "104/136" if channel == "104/136 ratio" else "315/136"
    show_locked_map(
        scan,
        frame,
        f"Where the profile line crosses<br>the {ratio_name} ratio map",
        ix,
        iy,
        "line-map",
        "Ratio",
        ".3f",
        line=line,
        hover_label=channel,
        top=64,
        title_size=14,
    )
    st.caption(
        "This is the selected ratio map, with the profile line drawn from the start pixel to the end pixel. "
        "The open circle marks the selected pixel."
    )
    st.plotly_chart(
        line_profile_figure(distance, ratio_104, ratio_315, pos_104),
        width="stretch",
        theme=None,
        config=PLOT,
    )
    st.caption(
        "The upper panel plots the 104/136 and 315/136 ratios along the line, against distance in µm. "
        "The lower panel plots the fitted 104 cm⁻¹ position along that same line."
    )
    st.caption("Click the map to move the start or end of the line. The sliders set the same endpoints.")


def optical_figure(scan, optical, ix, iy, flip_y):
    extent = cd.map_extent(scan)
    map_w, _map_h = cd.map_view_size(scan, max_side=360)
    scale = map_w / extent["x_span"]
    image_w = max(1, int(round(optical["x_span"] * scale)))
    image_h = max(1, int(round(optical["y_span"] * scale)))
    left, right, top, bottom = 58, 28, 36, 48
    fig_w = left + image_w + right
    fig_h = top + image_h + bottom
    x1 = optical["x0"] + optical["x_span"]
    y1 = optical["y0"] + optical["y_span"]
    y_range = [y1, optical["y0"]] if flip_y else [optical["y0"], y1]
    pick_x = np.tile(scan["x"], scan["ny"])
    pick_y = np.repeat(scan["y"], scan["nx"])
    pick_ix = np.tile(np.arange(scan["nx"]), scan["ny"])
    pick_iy = np.repeat(np.arange(scan["ny"]), scan["nx"])
    figure = go.Figure()
    figure.add_trace(
        go.Image(
            z=optical["image"],
            x0=optical["x0"],
            dx=optical["dx"],
            y0=optical["y0"],
            dy=optical["dy"],
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=pick_x,
            y=pick_y,
            mode="markers",
            marker=dict(size=12, color="rgba(0,0,0,0)"),
            customdata=np.column_stack([pick_ix, pick_iy]),
            hovertemplate="pixel (%{customdata[0]}, %{customdata[1]})<br>x = %{x:.3f} µm<br>y = %{y:.3f} µm<extra></extra>",
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[float(scan["x"][ix])],
            y=[float(scan["y"][iy])],
            mode="markers",
            marker=dict(size=11, color="rgba(0,0,0,0)", line=dict(color="#111111", width=2)),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_shape(
        type="rect",
        x0=extent["x0"],
        x1=extent["x1"],
        y0=extent["y0"],
        y1=extent["y1"],
        line=dict(color="#111111", width=1.5),
        fillcolor="rgba(0,0,0,0)",
    )
    figure.update_layout(
        template="plotly_white",
        autosize=False,
        width=fig_w,
        height=fig_h,
        margin=dict(l=left, r=right, t=top, b=bottom, autoexpand=False),
        title=dict(text="LabSpec optical view", x=0.0, xanchor="left"),
        dragmode=False,
        clickmode="event+select",
        xaxis=dict(title="x (µm)", range=[optical["x0"], x1], fixedrange=True, constrain="domain"),
        yaxis=dict(
            title="y (µm)",
            range=y_range,
            fixedrange=True,
            scaleanchor="x",
            scaleratio=1,
            constrain="domain",
        ),
    )
    return figure, fig_w, fig_h


def render_optical(scan, peaks, spikes):
    optical = cached_optical()
    ix = int(st.session_state.ix)
    iy = int(st.session_state.iy)
    frame = blank_spikes(cd.ratio_frame(scan, peaks, "104 cm⁻¹", "136 cm⁻¹"), spikes)
    st.caption(
        f"pixel ({ix}, {iy})  ·  x = {scan['x'][ix]:.2f} µm  ·  y = {scan['y'][iy]:.2f} µm  ·  "
        f"104/136 = {format_map_value(frame[iy, ix], 'ratio')}"
        + ("  ·  spike pixel" if spikes[iy, ix] else "")
    )
    st.caption(
        "The optical view is the LabSpec camera frame, scaled from the green map grid onto the Raman stage axes. "
        "Both panels use µm and keep the same physical aspect. The rectangle marks the mapped Raman area."
    )
    cols = st.columns([1.35, 1.0], gap="large")
    with cols[0]:
        figure, fig_w, fig_h = optical_figure(scan, optical, ix, iy, st.session_state.flip_y)
        st.plotly_chart(
            figure,
            width="content",
            height="content",
            theme=None,
            config={"displaylogo": False, "scrollZoom": False, "responsive": False},
            on_select="rerun",
            selection_mode="points",
            key="optical-view",
        )
        lock_slice_view(
            fig_w,
            fig_h,
            "optical-view",
            {
                "xaxis.range": [optical["x0"], optical["x0"] + optical["x_span"]],
                "yaxis.range": [optical["y0"] + optical["y_span"], optical["y0"]]
                if st.session_state.flip_y
                else [optical["y0"], optical["y0"] + optical["y_span"]],
            },
        )
        st.caption(
            "This is the LabSpec camera view, placed on the Raman stage axes in µm. "
            "The rectangle marks the mapped area, and the open circle marks the selected pixel."
        )
    with cols[1]:
        show_locked_map(scan, frame, "104/136 ratio", ix, iy, "optical-ratio", "Ratio", ".3f")
        st.caption(
            "This is the 104/136 ratio map on the same micrometer scale as the optical view. "
            "The open circle marks the selected pixel."
        )
    st.caption("Click the optical view or the ratio map to select that mapped pixel.")


def main():
    scan, peaks, spikes, integrated = cached_scan()
    st.session_state.peak_table = peaks
    init_state(scan, peaks)
    apply_chart_clicks()
    render_shared_controls(scan)
    (
        overview_tab,
        explorer_tab,
        phase_tab,
        fits_tab,
        line_tab,
        optical_tab,
    ) = st.tabs(
        [
            "Overview",
            "Map explorer",
            "Phase contrast",
            "Peak fits",
            "Line profile",
            "Optical overlay",
        ]
    )
    with overview_tab:
        render_overview(scan, peaks, spikes, integrated)
    with explorer_tab:
        render_explorer(scan, peaks, spikes, integrated)
    with phase_tab:
        render_phase(scan, peaks, spikes)
    with fits_tab:
        render_fits(scan, peaks, spikes)
    with line_tab:
        render_line(scan, peaks, spikes)
    with optical_tab:
        render_optical(scan, peaks, spikes)


if __name__ == "__main__":
    main()
