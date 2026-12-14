"""Compare one polarization geometry across the 17 Nov Raman runs."""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import raman_compare as rc

RUN_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
    "#393b79",
    "#637939",
]
RANGE_RAMAN = "Raman spectrum (from 50 cm⁻¹)"
RANGE_PHONON = "Phonon window (300–500 cm⁻¹)"
SCALE_RAW = "Raw counts"
SCALE_MAX = "Divide by this spectrum's maximum"
SCALE_A1 = "Divide by this run's A₁ area"

st.set_page_config(page_title="Raman comparison", layout="wide")
st.header("Raman / TERS / AFM for the Smallwood Research Group at SJSU")
st.title("Compare polarization runs")
st.markdown(
    "These spectra were collected on 17 Nov 2026. They are far-field Raman "
    "measurements of bulk and exfoliated MoS₂ at several laser wavelengths "
    "and polarizations. The charts compare one polarization geometry across "
    "runs, and the table shows where the E and A₁ peaks sit and how strong they are."
)
st.caption("Same geometry, several runs. The laser line at 0 cm⁻¹ is left off the charts. Each wavelength has its own shift axis, so the chart stays on one wavelength.")


@st.cache_data(show_spinner=False)
def cached_load(run_id):
    shift, by_geometry, _spectra = rc.load_run(run_id)
    return shift, by_geometry


@st.cache_data(show_spinner=False)
def cached_fit(run_id):
    """Shared two-peak centers and areas for one run."""
    shift, by_geometry = cached_load(run_id)
    return rc.fit_shared(shift, by_geometry, n_peaks=2)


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
        return "Counts / A₁ area"
    return "Counts"


def add_traces(fig, runs, geometry, mode, phonon_window, row):
    missing = []
    failed = []
    catalog = rc.discover_runs()
    color_of = {run["id"]: RUN_COLORS[i % len(RUN_COLORS)] for i, run in enumerate(catalog)}
    for run in runs:
        shift, by_geometry = cached_load(run["id"])
        counts = by_geometry.get(geometry)
        if counts is None:
            missing.append(run["label"])
            continue
        try:
            fit = cached_fit(run["id"])
        except Exception:
            failed.append(run["label"])
            continue
        xmin, xmax = view_limits(shift, phonon_window)
        a1_area = rc.reference_a1_area(geometry, fit["order"], fit["areas"])
        y = scale_counts(counts, shift, xmin, xmax, mode, a1_area)
        view = (shift >= xmin) & (shift <= xmax)
        fig.add_trace(
            go.Scatter(
                x=shift[view],
                y=y[view],
                name=run["label"],
                legendgroup=run["label"],
                showlegend=(row == 1),
                mode="lines",
                line=dict(color=color_of[run["id"]], width=1.6),
            ),
            row=row,
            col=1,
        )
    return missing, failed


def build_figure(runs, geometries, mode, phonon_window):
    fig = make_subplots(
        rows=len(geometries),
        cols=1,
        shared_xaxes=True,
        subplot_titles=geometries,
        vertical_spacing=0.08,
    )
    missing, failed = [], []
    for row, geometry in enumerate(geometries, start=1):
        row_missing, row_failed = add_traces(fig, runs, geometry, mode, phonon_window, row)
        missing.extend(row_missing)
        failed.extend(row_failed)
    fig.update_xaxes(title_text="Raman shift (cm⁻¹)", row=len(geometries), col=1, title_standoff=12)
    fig.update_yaxes(title_text=y_title(mode))
    fig.update_layout(
        template="plotly_white",
        hovermode="x unified",
        height=480 if len(geometries) == 1 else 820,
        legend=dict(orientation="h", yanchor="top", y=-0.22, x=0.5, xanchor="center"),
        margin=dict(b=130, t=50),
    )
    return fig, missing, failed


def result_rows(runs, geometries):
    rows = []
    for run in runs:
        try:
            fit = cached_fit(run["id"])
        except Exception:
            continue
        row = {
            "Run": run["label"],
            "E center (cm⁻¹)": round(fit["e_center"], 2),
            "A₁ center (cm⁻¹)": round(fit["a1_center"], 2),
        }
        for geometry in geometries:
            areas = rc.geometry_areas(geometry, fit["order"], fit["areas"])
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


runs = rc.discover_runs()
if not runs:
    st.error("No measurement folders with txt spectra were found next to this app.")
    st.stop()

wavelength = st.radio("Wavelength", rc.WAVELENGTHS, horizontal=True)
visible = [run for run in runs if run["wavelength"] == wavelength]

with st.sidebar:
    st.header("Runs")
    selected_labels = st.multiselect(
        "Runs",
        [run["label"] for run in visible],
        default=[run["label"] for run in visible],
        key=f"runs-{wavelength}",
    )

selected = [run for run in visible if run["label"] in selected_labels]
if not selected:
    st.info("Select at least one run.")
    st.stop()

present = set()
for run in visible:
    _shift, by_geometry = cached_load(run["id"])
    present.update(by_geometry)
available = [name for name in rc.GEOMETRY_ORDER if name in present]
available += [name for name in sorted(present) if name not in available]
default_geometry = "Vertical / None" if "Vertical / None" in available else available[0]

geometry = st.selectbox("Geometry", available, index=available.index(default_geometry))
compare_second = st.checkbox("Second geometry", value=False)
partner = rc.CROSSED_PARTNER.get(geometry, available[0])
if partner not in available:
    partner = available[0]
geometry_2 = None
if compare_second:
    geometry_2 = st.selectbox("Second geometry", available, index=available.index(partner))
window = st.radio("Range", [RANGE_RAMAN, RANGE_PHONON], horizontal=True)
scale = st.radio("Vertical scale", [SCALE_RAW, SCALE_MAX, SCALE_A1], horizontal=True)
geometries = [geometry] if geometry_2 is None else [geometry, geometry_2]
figure, missing, failed = build_figure(selected, geometries, scale, window == RANGE_PHONON)
st.plotly_chart(figure, width="stretch")
if missing:
    st.warning("No spectrum for this geometry in: " + ", ".join(dict.fromkeys(missing)))
if failed:
    st.warning("The peak fit did not converge for: " + ", ".join(dict.fromkeys(failed)))
st.subheader("Fitted peaks")
st.caption("Centers come from a shared two-peak fit of the spectra in that run. Areas are blank when the run does not include that geometry.")
st.dataframe(result_rows(selected, geometries), width="stretch", hide_index=True)
