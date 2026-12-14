"""Compare one polarization geometry across hockeystick Raman spots."""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import raman_compare as rc

SPOT_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
]
RANGE_RAMAN = "Raman spectrum (from 50 cm⁻¹)"
RANGE_PHONON = "Phonon window (300–500 cm⁻¹)"
SCALE_RAW = "Raw counts"
SCALE_MAX = "Divide by this spectrum's maximum"
SCALE_A1 = "Divide by this spot's parallel A₁ area"

st.set_page_config(page_title="Raman comparison", layout="wide")
st.header("Raman / TERS / AFM for the Smallwood Research Group at SJSU")
st.title("Compare polarization runs")
st.markdown(
    "These spectra were collected on 20 Nov 2026. They are far-field polarized "
    "Raman measurements of strained MoS₂ at the hockeystick spots. The charts "
    "compare one polarization geometry across those spots, and the table shows "
    "the E and A₁ positions and areas for the linear polarizations."
)
st.caption("Same geometry, several spots. The laser line at 0 cm⁻¹ is left off the charts.")


@st.cache_data(show_spinner=False)
def cached_spot(spot):
    """Spectra plus the shared two-peak centers and areas."""
    shift, by_geometry = rc.load_spot(spot)
    fit = rc.fit_linear_peaks(shift, by_geometry)
    return shift, by_geometry, fit


def view_limits(shift, phonon_window):
    if phonon_window:
        return rc.PHONON_WINDOW
    return 50.0, float(shift[-1])


def scale_counts(counts, shift, xmin, xmax, mode, a1_area):
    view = (shift >= xmin) & (shift <= xmax)
    y = counts.astype(float).copy()
    if mode == SCALE_MAX:
        shown = y[view]
        peak = float(shown.max()) if shown.size else 1.0
        y = y / (peak if peak > 0 else 1.0)
    elif mode == SCALE_A1:
        y = y / a1_area if a1_area else y
    return y


def y_title(mode):
    if mode == SCALE_MAX:
        return "Counts / maximum"
    if mode == SCALE_A1:
        return "Counts / parallel A₁ area"
    return "Counts"


def add_traces(fig, spots, geometry, mode, phonon_window, row):
    missing = []
    for spot in spots:
        shift, by_geometry, fit = cached_spot(spot)
        counts = by_geometry.get(geometry)
        if counts is None:
            missing.append(spot)
            continue
        xmin, xmax = view_limits(shift, phonon_window)
        a1_area = rc.parallel_a1_area(geometry, fit["areas"])
        y = scale_counts(counts, shift, xmin, xmax, mode, a1_area)
        view = (shift >= xmin) & (shift <= xmax)
        color = SPOT_COLORS[rc.discover_spots().index(spot) % len(SPOT_COLORS)]
        fig.add_trace(
            go.Scatter(
                x=shift[view],
                y=y[view],
                name=spot,
                legendgroup=spot,
                showlegend=(row == 1),
                mode="lines",
                line=dict(color=color, width=1.6),
            ),
            row=row,
            col=1,
        )
    return missing


def build_figure(spots, geometries, mode, phonon_window):
    titles = [geometry for geometry in geometries]
    fig = make_subplots(rows=len(geometries), cols=1, shared_xaxes=True, subplot_titles=titles, vertical_spacing=0.08)
    missing = []
    for row, geometry in enumerate(geometries, start=1):
        missing.extend(add_traces(fig, spots, geometry, mode, phonon_window, row))
    fig.update_xaxes(title_text="Raman shift (cm⁻¹)", row=len(geometries), col=1, title_standoff=12)
    fig.update_yaxes(title_text=y_title(mode))
    fig.update_layout(
        template="plotly_white",
        hovermode="x unified",
        height=480 if len(geometries) == 1 else 820,
        legend=dict(orientation="h", yanchor="top", y=-0.22, x=0.5, xanchor="center"),
        margin=dict(b=130, t=50),
    )
    return fig, missing


def result_rows(spots, geometries):
    rows = []
    for spot in spots:
        _shift, _counts, fit = cached_spot(spot)
        row = {
            "Spot": spot,
            "E center (cm⁻¹)": round(fit["e_center"], 2),
            "A₁ center (cm⁻¹)": round(fit["a1_center"], 2),
        }
        for geometry in geometries:
            areas = rc.geometry_areas(geometry, fit["areas"])
            label = geometry if len(geometries) > 1 else ""
            e_key = f"E area {label}".strip()
            a_key = f"A₁ area {label}".strip()
            if areas is None:
                row[e_key] = None
                row[a_key] = None
            else:
                row[e_key] = round(areas[0], 1)
                row[a_key] = round(areas[1], 1)
        rows.append(row)
    return rows


spots = rc.discover_spots()
if not spots:
    st.error("No hockeystick measurement folders were found next to this app.")
    st.stop()

with st.sidebar:
    st.header("Spots")
    selected = st.multiselect("Spots", spots, default=spots)

if not selected:
    st.info("Select at least one spot.")
    st.stop()

geometry = st.selectbox("Geometry", rc.GEOMETRY_ORDER, index=0)
compare_second = st.checkbox("Second geometry", value=False)
partner = rc.CROSSED_PARTNER.get(geometry, rc.GEOMETRY_ORDER[1])
geometry_2 = None
if compare_second:
    geometry_2 = st.selectbox(
        "Second geometry",
        rc.GEOMETRY_ORDER,
        index=rc.GEOMETRY_ORDER.index(partner),
    )
window = st.radio("Range", [RANGE_RAMAN, RANGE_PHONON], horizontal=True)
scale = st.radio("Vertical scale", [SCALE_RAW, SCALE_MAX, SCALE_A1], horizontal=True)
geometries = [geometry] if geometry_2 is None else [geometry, geometry_2]
figure, missing = build_figure(selected, geometries, scale, window == RANGE_PHONON)
st.plotly_chart(figure, width="stretch")
if missing:
    st.warning("No spectrum for this geometry in: " + ", ".join(missing))
st.subheader("Fitted peaks")
st.caption("Centers come from the shared two-peak fit of the four linear geometries. Areas are blank for circular and open-analyzer spectra, which are not in that fit.")
st.dataframe(result_rows(selected, geometries), width="stretch", hide_index=True)
