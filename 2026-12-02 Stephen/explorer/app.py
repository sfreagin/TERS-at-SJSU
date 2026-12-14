"""Interactive explorer for the 2 Dec 2026 MoS2 TERS maps.

Run from this directory with the research-group virtualenv:

    streamlit run app.py
"""

import json

import altair as alt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import ters_data as td

PALETTE = ["#e45756", "#4c78a8", "#54a24b", "#f58518", "#b279a2", "#72b7b2", "#eeca3b", "#ff9da6"]
REGION_COLOR = {"A": "#4c78a8", "B": "#e45756"}
PLOT = {"scrollZoom": True, "displaylogo": False}

CHANNELS = {
    "height": ("Height", "nm", "Viridis", False),
    "phase": ("Phase", "deg", "RdBu_r", True),
    "amplitude": ("Amplitude", "a.u.", "Viridis", False),
    "a1_height": ("A₁ height", "counts", "Viridis", False),
    "e_height": ("E height", "counts", "Viridis", False),
    "e_pos": ("E position", "cm⁻¹", "RdBu_r", True),
    "a1_pos": ("A₁ position", "cm⁻¹", "RdBu_r", True),
    "separation": ("A₁ − E", "cm⁻¹", "RdBu_r", True),
    "ratio": ("E / A₁ height", "", "Viridis", False),
}
WINDOWS = {
    "phonon": "Phonon window (350–450 cm⁻¹)",
    "stokes": "Stokes, from 50 cm⁻¹",
    "full": "Full range (laser line hidden)",
}
SCALES = {
    "raw": "Raw counts",
    "max": "Divide by the maximum in view",
    "a1": "Divide by A₁ height",
}
LINE_MODES = {
    "spectrum": "Choose spectra",
    "start": "Set line start",
    "end": "Set line end",
}


@st.cache_data(show_spinner=False)
def cached_overview():
    return td.load_overview()


@st.cache_data(show_spinner=False)
def cached_frames():
    return td.scan_frames()


@st.cache_data(show_spinner=False)
def cached_scan(name):
    return td.load_scan(name)


def init_state():
    st.session_state.setdefault("scan", "TERS1")
    st.session_state.setdefault("picks", {name: [] for name in td.SCANS})
    st.session_state.setdefault("last_sig", {})
    st.session_state.setdefault("region_a", None)
    st.session_state.setdefault("region_b", None)
    st.session_state.setdefault("line", {name: {"start": None, "end": None} for name in td.SCANS})
    st.session_state.setdefault("line_mode", "spectrum")
    st.session_state.setdefault("channel", "height")
    st.session_state.setdefault("overview_channel", "phase")


def channel_choices(name):
    choices = []
    if td.SCANS[name]["staged"]:
        choices.extend(["height", "phase", "amplitude"])
    choices.extend(["a1_height", "e_height", "e_pos", "a1_pos", "separation", "ratio"])
    return choices


def finite_limits(values, tail):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 1.0, 0.5
    low = float(np.percentile(finite, tail))
    high = float(np.percentile(finite, 100.0 - tail))
    if high <= low:
        high = low + 1.0
    mid = float(np.median(finite))
    return low, high, mid


def _dedupe(pixels):
    seen = set()
    ordered = []
    for pixel in pixels:
        if pixel not in seen:
            seen.add(pixel)
            ordered.append(pixel)
    return ordered


def _interval_box(value):
    """Return (x_range, y_range) from an Altair interval selection, if it has one."""
    if isinstance(value, list):
        value = value[0] if value else None
    if not isinstance(value, dict):
        return None
    x_range, y_range = value.get("x"), value.get("y")
    if not x_range or not y_range or len(x_range) < 2 or len(y_range) < 2:
        return None
    return (float(x_range[0]), float(x_range[1])), (float(y_range[0]), float(y_range[1]))


def _point_pixels(value):
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        return []
    pixels = []
    for item in value:
        if isinstance(item, dict) and "ix" in item and "iy" in item:
            pixels.append((int(item["ix"]), int(item["iy"])))
    return _dedupe(pixels)


def apply_map_selection(scan, selection):
    """Copy the Altair selection into the pixel list. An empty event leaves it alone."""
    picked = selection["picked"] if "picked" in selection else []
    boxed = selection["boxed"] if "boxed" in selection else {}
    signature = json.dumps({"picked": picked, "boxed": boxed}, sort_keys=True, default=str)
    name = scan["name"]
    if signature == st.session_state.last_sig.get(name):
        return
    st.session_state.last_sig[name] = signature
    box = _interval_box(boxed)
    if box:
        pixels = td.pixels_inside(scan, box[0], box[1])
    else:
        pixels = _point_pixels(picked)
    if not pixels:
        return
    st.session_state.picks[name] = pixels
    mode = st.session_state.get("line_mode", "spectrum")
    if len(pixels) == 1 and mode in {"start", "end"} and st.session_state.line[name][mode] != pixels[0]:
        st.session_state.line[name][mode] = pixels[0]
    st.rerun()


def color_grid(scan, channel, cutoff):
    values = np.array(scan[channel], dtype=float, copy=True)
    if cutoff > 0:
        values[~(np.isfinite(scan["a1_height"]) & (scan["a1_height"] >= cutoff))] = np.nan
    return values


def map_chart(scan, values, title, unit, zmin, zmax, zmid, diverging):
    """Clickable map. Streamlit only reports box and lasso events from Plotly, so this is Altair."""
    iy, ix = np.indices(values.shape)
    half_x = 0.5 * (scan["x"][1] - scan["x"][0]) if scan["nx"] > 1 else 0.5
    half_y = 0.5 * (scan["y"][1] - scan["y"][0]) if scan["ny"] > 1 else 0.5
    chosen = set(st.session_state.picks[scan["name"]])
    frame = pd.DataFrame(
        {
            "ix": ix.ravel(),
            "iy": iy.ravel(),
            "x0": scan["x"][ix].ravel() - half_x,
            "x1": scan["x"][ix].ravel() + half_x,
            "y0": scan["y"][iy].ravel() - half_y,
            "y1": scan["y"][iy].ravel() + half_y,
            "xc": scan["x"][ix].ravel(),
            "yc": scan["y"][iy].ravel(),
            "z": values.ravel(),
        }
    )
    frame["on"] = [(int(a), int(b)) in chosen for a, b in zip(frame["ix"], frame["iy"])]
    y_domain = [scan["y1"], scan["y0"]] if st.session_state.get("flip_y") else [scan["y0"], scan["y1"]]
    if diverging:
        scale = alt.Scale(domain=[zmin, zmax], domainMid=zmid, scheme="redblue", clamp=True)
    else:
        scale = alt.Scale(domain=[zmin, zmax], scheme="viridis", clamp=True)
    picked = alt.selection_point("picked", fields=["ix", "iy"], toggle="event.shiftKey")
    boxed = alt.selection_interval("boxed", encodings=["x", "y"])
    rects = (
        alt.Chart(frame)
        .mark_rect(strokeWidth=1)
        .encode(
            x=alt.X("x0:Q", scale=alt.Scale(domain=[scan["x0"], scan["x1"]], zero=False), title=f"x ({scan['unit']})"),
            x2="x1:Q",
            y=alt.Y("y0:Q", scale=alt.Scale(domain=y_domain, zero=False), title=f"y ({scan['unit']})"),
            y2="y1:Q",
            color=alt.Color("z:Q", scale=scale, title=unit or title),
            stroke=alt.condition(alt.datum.on, alt.value("#111111"), alt.value("transparent")),
            tooltip=[
                alt.Tooltip("xc:Q", format=".3f", title=f"x ({scan['unit']})"),
                alt.Tooltip("yc:Q", format=".3f", title=f"y ({scan['unit']})"),
                alt.Tooltip("z:Q", format=".4g", title=title),
            ],
        )
        .add_params(picked, boxed)
        .properties(title=title, height=480)
    )
    layers = [rects]
    ends = st.session_state.line[scan["name"]]
    if ends["start"] and ends["end"]:
        start, end = ends["start"], ends["end"]
        line = pd.DataFrame(
            {
                "x": [scan["x"][start[0]], scan["x"][end[0]]],
                "y": [scan["y"][start[1]], scan["y"][end[1]]],
            }
        )
        layers.append(
            alt.Chart(line).mark_line(color="#111111", strokeWidth=2).encode(x="x:Q", y="y:Q")
        )
    return alt.layer(*layers).configure_view(strokeWidth=0)


def overview_figure(overview, frames, channel):
    values = overview[channel]
    low, high, mid = finite_limits(values, 2.0)
    diverging = channel == "phase"
    if diverging:
        span = max(mid - low, high - mid)
        low, high = mid - span, mid + span
    figure = go.Figure()
    figure.add_trace(
        go.Heatmap(
            x=overview["x"],
            y=overview["y"],
            z=values,
            colorscale="RdBu_r" if diverging else "Viridis",
            zmin=low,
            zmax=high,
            colorbar=dict(title="deg" if channel == "phase" else "nm", len=0.8),
            **({"zmid": mid} if diverging else {}),
            hovertemplate="x %{x:.2f} µm<br>y %{y:.2f} µm<br>%{z:.3g}<extra></extra>",
        )
    )
    selected = st.session_state.scan
    for name, frame in frames.items():
        active = name == selected
        figure.add_shape(
            type="rect",
            x0=frame["x0"],
            x1=frame["x1"],
            y0=frame["y0"],
            y1=frame["y1"],
            line=dict(color="#111111" if active else "#f7f7f7", width=3 if active else 1.5),
        )
        figure.add_trace(
            go.Scatter(
                x=[0.5 * (frame["x0"] + frame["x1"])],
                y=[0.5 * (frame["y0"] + frame["y1"])],
                mode="markers+text",
                marker=dict(size=18, color="rgba(0,0,0,0.55)"),
                text=[name],
                textfont=dict(color="white", size=12),
                textposition="middle center",
                customdata=[name],
                showlegend=False,
                hovertemplate=frame["label"] + "<extra></extra>",
            )
        )
    figure.update_layout(
        template="plotly_white",
        height=520,
        title="Full sample",
        margin=dict(l=10, r=10, t=48, b=10),
        uirevision="overview-" + channel + selected,
    )
    figure.update_xaxes(title="x (µm)", range=[overview["x0"], overview["x1"]])
    figure.update_yaxes(title="y (µm)", range=[overview["y0"], overview["y1"]])
    return figure


def where_text(scan, ix, iy):
    if scan["unit"] == "µm":
        return f"{scan['x'][ix]:.3f} µm, {scan['y'][iy]:.3f} µm"
    return f"column {ix}, row {iy}"


def curve_for(scan, pixels, kind, baseline, scale):
    """Return shift, y, and a display name for one pixel or a mean."""
    counts = td.gather(scan, pixels)
    mean = counts.mean(axis=0)
    if len(pixels) == 1:
        ix, iy = pixels[0]
        a1_height = float(scan["a1_height"][iy, ix])
        name = where_text(scan, ix, iy)
    else:
        a1_height = td.a1_of_curve(scan["shift"], mean)
        name = f"Mean of {len(pixels)}"
    shift, y = td.prepare_curve(scan["shift"], mean if len(pixels) != 1 else counts[0], kind, baseline, scale, a1_height)
    return shift, y, name, mean


def spectrum_figure(scan, kind, baseline, scale):
    picks = st.session_state.picks[scan["name"]]
    figure = go.Figure()
    if not picks:
        figure.update_layout(title="Click a pixel", template="plotly_white", height=380)
        return figure
    show_each = picks if len(picks) <= 8 else []
    for index, pixel in enumerate(show_each):
        shift, y, name, _mean = curve_for(scan, [pixel], kind, baseline, scale)
        figure.add_trace(
            go.Scatter(
                x=shift,
                y=y,
                mode="lines",
                name=name,
                line=dict(color=PALETTE[index % len(PALETTE)], width=1.6),
            )
        )
    if len(picks) > 1:
        shift, y, name, _mean = curve_for(scan, picks, kind, baseline, scale)
        figure.add_trace(
            go.Scatter(
                x=shift,
                y=y,
                mode="lines",
                name=name,
                line=dict(color="#222222", width=2.4, dash="dash"),
            )
        )
    y_title = "Counts"
    if scale == "max":
        y_title = "Counts / maximum"
    elif scale == "a1":
        y_title = "Counts / A₁ height"
    figure.update_layout(
        template="plotly_white",
        height=420,
        hovermode="x unified",
        title=WINDOWS[kind],
        margin=dict(l=10, r=10, t=48, b=10),
        legend=dict(orientation="h", yanchor="top", y=-0.25),
        xaxis_title="Raman shift (cm⁻¹)",
        yaxis_title=y_title,
    )
    return figure


def fit_figure(scan, third):
    picks = st.session_state.picks[scan["name"]]
    counts = td.gather(scan, picks)
    n_peaks = 3 if third else 2
    fit = td.fit_phonons(scan["shift"], counts, n_peaks=n_peaks)
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=fit["x"], y=fit["y"], mode="lines", name="Corrected", line=dict(color="#9e9e9e", width=1.5)))
    for peak, component in zip(fit["peaks"], fit["components"]):
        figure.add_trace(
            go.Scatter(
                x=fit["x"],
                y=component,
                mode="lines",
                name=peak["name"],
                line=dict(width=1.2, dash="dot"),
            )
        )
    figure.add_trace(go.Scatter(x=fit["x"], y=fit["curve"], mode="lines", name="Fit", line=dict(color="#111111", width=2)))
    for peak in fit["peaks"]:
        figure.add_vline(x=peak["center"], line_width=1, line_dash="dot", line_color="#bbbbbb")
    figure.update_layout(
        template="plotly_white",
        height=360,
        hovermode="x unified",
        title=f"Fit of {fit['n_spectra']} spectrum" if fit["n_spectra"] == 1 else f"Fit of the mean of {fit['n_spectra']}",
        margin=dict(l=10, r=10, t=48, b=10),
        legend=dict(orientation="h", yanchor="top", y=-0.25),
        xaxis_title="Raman shift (cm⁻¹)",
        yaxis_title="Counts above the shoulder line",
    )
    return figure, fit


def fast_summary(scan, pixels):
    if not pixels:
        return ""
    ix = np.array([pair[0] for pair in pixels])
    iy = np.array([pair[1] for pair in pixels])
    e_pos = scan["e_pos"][iy, ix].astype(float)
    a_pos = scan["a1_pos"][iy, ix].astype(float)
    return (
        f"Fast pick on {len(pixels)} pixel{'s' if len(pixels) != 1 else ''}: "
        f"E {np.nanmedian(e_pos):.2f} cm⁻¹, "
        f"A₁ {np.nanmedian(a_pos):.2f} cm⁻¹, "
        f"A₁ − E {np.nanmedian(a_pos - e_pos):.2f} cm⁻¹. "
        "The map uses the nearest channel, about 3 cm⁻¹ apart; the fit below is the sharper number."
    )


def pick_table(scan):
    picks = st.session_state.picks[scan["name"]]
    if not picks or len(picks) > 12:
        return None
    rows = []
    for ix, iy in picks:
        row = {
            "Where": where_text(scan, ix, iy),
            "E (cm⁻¹)": _round(scan["e_pos"][iy, ix]),
            "A₁ (cm⁻¹)": _round(scan["a1_pos"][iy, ix]),
            "A₁ − E": _round(scan["separation"][iy, ix]),
            "A₁ height": _round(scan["a1_height"][iy, ix], 0),
        }
        if scan["height"] is not None:
            row["Height (nm)"] = _round(scan["height"][iy, ix], 1)
            row["Phase (deg)"] = _round(scan["phase"][iy, ix], 2)
        rows.append(row)
    return rows


def _round(value, digits=2):
    value = float(value)
    if not np.isfinite(value):
        return None
    return round(value, digits)


def region_pixels_from_cutoff(scan, cutoff, above):
    mask = np.isfinite(scan["a1_height"]) & (
        scan["a1_height"] >= cutoff if above else scan["a1_height"] < cutoff
    )
    iy, ix = np.where(mask)
    return [(int(x_index), int(y_index)) for x_index, y_index in zip(ix, iy)]


def region_figure():
    regions = []
    for key, label in (("region_a", "Region A"), ("region_b", "Region B")):
        region = st.session_state.get(key)
        if region and region["pixels"]:
            regions.append((label, region))
    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=("Shoulder-corrected mean", "Same mean, divided by its A₁ height"),
    )
    if not regions:
        figure.update_layout(title="Save a selection as region A or B", template="plotly_white", height=520)
        return figure, []
    summaries = []
    for label, region in regions:
        scan = cached_scan(region["map"])
        counts = td.gather(scan, region["pixels"]).mean(axis=0)
        color = REGION_COLOR["A" if label.endswith("A") else "B"]
        name = f"{label} · {td.SCANS[region['map']]['label'].split('—')[0].strip()} · {len(region['pixels'])}"
        shift, corrected = td.prepare_curve(scan["shift"], counts, "phonon", True, "raw", None)
        _shift, scaled = td.prepare_curve(scan["shift"], counts, "phonon", True, "a1", td.a1_of_curve(scan["shift"], counts))
        figure.add_trace(go.Scatter(x=shift, y=corrected, mode="lines", name=name, line=dict(color=color, width=2)), row=1, col=1)
        figure.add_trace(
            go.Scatter(x=_shift, y=scaled, mode="lines", name=name, line=dict(color=color, width=2), showlegend=False),
            row=2,
            col=1,
        )
        ix = np.array([pair[0] for pair in region["pixels"]])
        iy = np.array([pair[1] for pair in region["pixels"]])
        summaries.append(
            {
                "Region": name,
                "E (cm⁻¹)": _round(np.nanmedian(scan["e_pos"][iy, ix])),
                "A₁ (cm⁻¹)": _round(np.nanmedian(scan["a1_pos"][iy, ix])),
                "A₁ − E": _round(np.nanmedian(scan["separation"][iy, ix])),
            }
        )
    figure.update_layout(
        template="plotly_white",
        height=640,
        hovermode="x unified",
        title="Region comparison",
        legend=dict(orientation="h", y=-0.12),
    )
    figure.update_xaxes(title_text="Raman shift (cm⁻¹)", row=2, col=1)
    figure.update_yaxes(title_text="Counts", row=1, col=1)
    figure.update_yaxes(title_text="Counts / A₁", row=2, col=1)
    return figure, summaries


def line_figure(scan):
    ends = st.session_state.line[scan["name"]]
    start, end = ends["start"], ends["end"]
    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.14,
        row_heights=[0.42, 0.58],
        specs=[[{"secondary_y": True}], [{}]],
        subplot_titles=("Along the line", "Phonon window along the line"),
    )
    if start is None or end is None:
        figure.update_layout(
            title="Set a start and an end, then click the map",
            template="plotly_white",
            height=640,
        )
        return figure
    ix, iy = td.segment_pixels(start, end)
    x = scan["x"][ix]
    y = scan["y"][iy]
    distance = np.hypot(x - x[0], y - y[0])
    if scan["height"] is not None:
        figure.add_trace(
            go.Scatter(x=distance, y=scan["height"][iy, ix], mode="lines", name="Height", line=dict(color="#4c78a8", width=2)),
            row=1,
            col=1,
            secondary_y=False,
        )
    figure.add_trace(
        go.Scatter(x=distance, y=scan["e_pos"][iy, ix], mode="lines+markers", name="E", marker=dict(size=5), line=dict(color="#f58518")),
        row=1,
        col=1,
        secondary_y=True,
    )
    figure.add_trace(
        go.Scatter(x=distance, y=scan["a1_pos"][iy, ix], mode="lines+markers", name="A₁", marker=dict(size=5), line=dict(color="#e45756")),
        row=1,
        col=1,
        secondary_y=True,
    )
    band = (scan["shift"] >= td.PHONON[0]) & (scan["shift"] <= td.PHONON[1])
    corrected = td.local_baseline(scan["shift"][band], scan["counts"][iy, ix][:, band])
    figure.add_trace(
        go.Heatmap(
            x=scan["shift"][band],
            y=distance,
            z=corrected,
            colorscale="Viridis",
            colorbar=dict(title="counts", len=0.4, y=0.22),
            hovertemplate="shift %{x:.1f} cm⁻¹<br>distance %{y:.3f}<br>%{z:.0f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    unit = scan["unit"]
    figure.update_xaxes(title_text=f"Distance ({unit})", row=1, col=1)
    figure.update_xaxes(title_text="Raman shift (cm⁻¹)", row=2, col=1)
    if scan["height"] is not None:
        figure.update_yaxes(title_text="Height (nm)", row=1, col=1, secondary_y=False)
    figure.update_yaxes(title_text="Position (cm⁻¹)", row=1, col=1, secondary_y=True)
    figure.update_yaxes(title_text=f"Distance ({unit})", row=2, col=1)
    figure.update_layout(
        template="plotly_white",
        height=760,
        hovermode="x unified",
        title="Line cut",
        legend=dict(orientation="h", y=1.08),
    )
    return figure


def main():
    st.set_page_config(page_title="TERS explorer", layout="wide")
    init_state()
    st.header("Raman / TERS / AFM for the Smallwood Research Group at SJSU")
    st.title("TERS explorer")
    st.markdown(
        "These maps were collected on 2 Dec 2026. They are TERS and AFM "
        "measurements of strained MoS₂ from the University of Rochester sample. "
        "The overview shows where each scan sits, and the charts show the "
        "topography and the E and A₁ phonon maps, plus the spectrum at a pixel, "
        "a selected region, or a line."
    )
    st.caption(
        "Open a scan from the boxes under the overview. "
        "Click a pixel to read its spectrum. Shift-click adds another. Drag a box to average a region."
    )

    shown_scan = st.session_state.scan
    overview = cached_overview()
    frames = cached_frames()
    overview_choice = st.radio("Overview", ["phase", "height"], horizontal=True, format_func=lambda name: name.capitalize(), key="overview_channel")
    st.plotly_chart(
        overview_figure(overview, frames, overview_choice),
        width="stretch",
        theme=None,
        config=PLOT,
        key="overview",
    )
    jump = st.columns(3)
    for column, name in zip(jump, ("TERS1", "TERS2", "TERS3")):
        if column.button(td.SCANS[name]["label"], width="stretch", key=f"open-{name}"):
            st.session_state.scan = name
            st.rerun()

    choices = channel_choices(st.session_state.scan)
    if st.session_state.channel not in choices:
        st.session_state.channel = choices[0]
    st.sidebar.selectbox("Scan", list(td.SCANS), format_func=lambda name: td.SCANS[name]["label"], key="scan")
    if st.session_state.scan != shown_scan:
        st.rerun()
    st.sidebar.selectbox("Color", choices, format_func=lambda name: CHANNELS[name][0], key="channel")
    tail = st.sidebar.slider("Color clip, percent each side", 0.5, 10.0, 2.0, 0.5)

    with st.spinner(f"Loading {td.SCANS[st.session_state.scan]['label']}…"):
        scan = cached_scan(st.session_state.scan)

    a1_top = float(np.nanpercentile(scan["a1_height"], 99))
    step = 10.0 if a1_top >= 500 else 1.0
    cutoff_max = max(step, np.ceil(a1_top / step) * step)
    cutoff = st.sidebar.slider(
        "Hide pixels with A₁ below",
        0.0,
        float(cutoff_max),
        0.0,
        step,
        help="Uses the shoulder-corrected A₁ height. Zero shows every pixel.",
    )
    kind = st.sidebar.selectbox("Spectrum range", list(WINDOWS), format_func=lambda name: WINDOWS[name])
    scale = st.sidebar.selectbox("Vertical scale", list(SCALES), format_func=lambda name: SCALES[name])
    baseline = st.sidebar.checkbox("Baseline-correct the phonon window", value=True)
    fit_on = st.sidebar.checkbox("Fit E and A₁ on the selection", value=False)
    third = st.sidebar.checkbox("Allow a second E peak", value=False, disabled=not fit_on)
    st.sidebar.checkbox("Flip map vertically", key="flip_y")
    st.sidebar.radio("A click on the map", list(LINE_MODES), format_func=lambda name: LINE_MODES[name], key="line_mode")
    if st.sidebar.button("Clear selected pixels"):
        st.session_state.picks[scan["name"]] = []
        st.session_state.last_sig[scan["name"]] = None
        st.rerun()

    label, unit, colorscale, diverging = CHANNELS[st.session_state.channel]
    values = color_grid(scan, st.session_state.channel, cutoff)
    low, high, mid = finite_limits(values, tail)
    if diverging:
        span = max(mid - low, high - mid)
        low, high = mid - span, mid + span
    shown = int(np.isfinite(values).sum())
    median = float(np.nanmedian(values)) if shown else float("nan")
    st.caption(
        f"{scan['label']}. {shown} pixels in the color scale. "
        f"Median {label} {median:.4g} {unit}. "
        + ("Blue is below that median." if diverging else "")
    )

    map_col, side_col = st.columns([1.15, 1.0], gap="large")
    with map_col:
        map_event = st.altair_chart(
            map_chart(scan, values, label, unit, low, high, mid, diverging),
            width="stretch",
            on_select="rerun",
            key=f"map-{scan['name']}",
        )
        apply_map_selection(scan, map_event.selection)
    with side_col:
        spectrum_tab, region_tab, line_tab = st.tabs(["Spectrum", "Regions", "Line"])
        with spectrum_tab:
            st.plotly_chart(spectrum_figure(scan, kind, baseline, scale), width="stretch", theme=None, config=PLOT)
            picks = st.session_state.picks[scan["name"]]
            if picks:
                st.caption(fast_summary(scan, picks))
                rows = pick_table(scan)
                if rows:
                    st.dataframe(rows, width="stretch", hide_index=True)
                elif len(picks) > 12:
                    st.caption("The dashed curve is the mean. The dotted box on the map is the selection.")
            if fit_on and picks:
                try:
                    figure, fit = fit_figure(scan, third)
                except Exception as exc:
                    st.warning(f"The fit did not settle ({exc}). The fast pick above is still usable.")
                else:
                    st.plotly_chart(figure, width="stretch", theme=None, config=PLOT)
                    if any(peak["pinned"] for peak in fit["peaks"]):
                        st.warning("A peak sat on the edge of the allowed range. Don't trust this fit.")
                    st.dataframe(
                        [
                            {
                                "Peak": peak["name"],
                                "Center (cm⁻¹)": round(peak["center"], 2),
                                "FWHM (cm⁻¹)": round(peak["fwhm"], 2),
                                "Area": round(peak["area"], 1),
                            }
                            for peak in fit["peaks"]
                        ],
                        width="stretch",
                        hide_index=True,
                    )
                    st.caption(f"Residual rms {fit['rms']:.1f} counts, after the shoulder line was removed.")
            elif not picks:
                st.info("Click a pixel. Shift-click adds another. Drag a box to average that area. Clear the list from the sidebar.")
        with region_tab:
            save_a, save_b = st.columns(2)
            with save_a:
                if st.button("Save selection as region A", width="stretch"):
                    st.session_state.region_a = {"map": scan["name"], "pixels": list(st.session_state.picks[scan["name"]])}
                    st.rerun()
                if st.button("A₁ at or above the cutoff → A", width="stretch"):
                    st.session_state.region_a = {"map": scan["name"], "pixels": region_pixels_from_cutoff(scan, cutoff, True)}
                    st.rerun()
            with save_b:
                if st.button("Save selection as region B", width="stretch"):
                    st.session_state.region_b = {"map": scan["name"], "pixels": list(st.session_state.picks[scan["name"]])}
                    st.rerun()
                if st.button("A₁ below the cutoff → B", width="stretch"):
                    st.session_state.region_b = {"map": scan["name"], "pixels": region_pixels_from_cutoff(scan, cutoff, False)}
                    st.rerun()
            st.caption("Regions can come from different scans. The comparison uses the phonon window.")
            figure, summaries = region_figure()
            st.plotly_chart(figure, width="stretch", theme=None, config=PLOT)
            if summaries:
                st.dataframe(summaries, width="stretch", hide_index=True)
        with line_tab:
            ends = st.session_state.line[scan["name"]]
            start = where_text(scan, *ends["start"]) if ends["start"] else "not set"
            end = where_text(scan, *ends["end"]) if ends["end"] else "not set"
            st.caption(f"Start: {start}. End: {end}. Choose “Set line start” or “Set line end” in the sidebar, then click the map.")
            if st.button("Clear line"):
                st.session_state.line[scan["name"]] = {"start": None, "end": None}
                st.rerun()
            st.plotly_chart(line_figure(scan), width="stretch", theme=None, config=PLOT)


if __name__ == "__main__":
    main()
