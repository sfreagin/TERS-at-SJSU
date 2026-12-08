"""Load polarized LabSpec spectra and fit the two first-order MoS2 peaks."""

from pathlib import Path
import re

import numpy as np
from scipy.optimize import curve_fit

DATA_ROOT = Path(__file__).resolve().parent
INDEX_RE = re.compile(r"_(\d{3})_\d+nm")
PARALLEL = {
    ("Vertical", "Vertical"): "VV",
    ("Horizontal", "Horizontal"): "HH",
    ("Vertical", "Horizontal"): "VH",
    ("Horizontal", "Vertical"): "HV",
}
LINEAR_ORDER = ["VV", "HH", "VH", "HV"]
GEOMETRY_ORDER = LINEAR_ORDER + [
    "Vertical / None",
    "Horizontal / None",
    "Circular / Vertical",
    "Circular / Horizontal",
    "Circular / None",
]
CROSSED_PARTNER = {
    "VV": "VH",
    "VH": "VV",
    "HH": "HV",
    "HV": "HH",
    "Circular / Vertical": "Circular / Horizontal",
    "Circular / Horizontal": "Circular / Vertical",
    "Vertical / None": "Horizontal / None",
    "Horizontal / None": "Vertical / None",
}
PHONON_WINDOW = (300.0, 500.0)


def discover_spots(root=DATA_ROOT):
    spots = []
    for path in sorted(root.iterdir()):
        txt = path / "txt"
        if path.is_dir() and path.name.startswith("hockeystick") and txt.is_dir() and any(txt.glob("*.txt")):
            spots.append(path.name)
    return spots


def _load_labspec_txt(path):
    header = {}
    shift, counts = [], []
    for line in Path(path).read_bytes().decode("latin-1").splitlines():
        if line.startswith("#"):
            body = line[1:]
            if "=" in body:
                key, value = body.split("=", 1)
                key, value = key.strip(), value.strip()
                if key in header:
                    key = f"{key}_2"
                header[key] = value
        elif line.strip():
            x_text, y_text = line.split("\t")
            shift.append(float(x_text))
            counts.append(float(y_text))
    match = INDEX_RE.search(Path(path).name)
    laser = header.get("Laser pol", "")
    raman = header.get("Raman pol", "")
    return {
        "index": int(match.group(1)) if match else None,
        "shift": np.asarray(shift),
        "counts": np.asarray(counts, dtype=float),
        "laser_pol": laser,
        "raman_pol": raman,
        "geometry": PARALLEL.get((laser, raman), f"{laser} / {raman}"),
    }


def load_spot(spot, root=DATA_ROOT):
    """Return shift and a geometry -> counts map for one measurement directory."""
    paths = sorted((Path(root) / spot / "txt").glob("*.txt"))
    spectra = [_load_labspec_txt(path) for path in paths]
    spectra.sort(key=lambda item: (item["index"] is None, item["index"] or 0))
    if not spectra:
        raise FileNotFoundError(f"no spectra in {spot}")
    shift = spectra[0]["shift"]
    mismatched = [item["geometry"] for item in spectra[1:] if not np.allclose(item["shift"], shift)]
    if mismatched:
        raise ValueError(f"{spot} shift axis differs for {', '.join(mismatched)}")
    by_geometry = {item["geometry"]: item["counts"] for item in spectra}
    return shift, by_geometry


def asymmetric_poly_baseline(x, y, order=3, niter=12, p=0.02):
    y = np.asarray(y, dtype=float)
    weight = np.ones_like(y)
    baseline = np.zeros_like(y)
    for _ in range(niter):
        coeff = np.polyfit(x, y, order, w=np.sqrt(weight))
        baseline = np.polyval(coeff, x)
        weight = np.where(y > baseline, p, 1 - p)
    return baseline


def lorentzian(x, amplitude, center, hwhm):
    return amplitude * hwhm**2 / ((x - center) ** 2 + hwhm**2)


def _peak_guesses(x, y_mean, n_peaks):
    band = (x >= 350) & (x <= 430)
    xb, yb = x[band], y_mean[band]
    peaks = []
    for i in range(1, xb.size - 1):
        if yb[i] >= yb[i - 1] and yb[i] > yb[i + 1] and yb[i] > 0.15 * yb.max():
            peaks.append((yb[i], xb[i]))
    peaks.sort(reverse=True)
    if len(peaks) >= 2:
        centers = sorted(center for _, center in peaks[:2])
    else:
        centers = [383.0, 408.0]
    half_max = 0.5 * y_mean.max()
    above = np.where(y_mean > half_max)[0]
    width = 4.0 if above.size < 2 else 0.5 * (x[above[-1]] - x[above[0]]) / n_peaks
    width = float(np.clip(width, 1.5, 12.0))
    return centers[:n_peaks], [width] * n_peaks, float(max(y_mean.max(), 1.0) / n_peaks)


def fit_linear_peaks(shift, by_geometry):
    """Shared-center two-Lorentzian fit of VV, HH, VH, and HV.

    Returns centers (E, A1) and areas with shape (4, 2) in LINEAR_ORDER.
    """
    missing = [name for name in LINEAR_ORDER if name not in by_geometry]
    if missing:
        raise ValueError("missing linear geometries: " + ", ".join(missing))
    mask = (shift >= PHONON_WINDOW[0]) & (shift <= PHONON_WINDOW[1])
    x = shift[mask]
    corrected = []
    for name in LINEAR_ORDER:
        raw = by_geometry[name][mask]
        corrected.append(raw - asymmetric_poly_baseline(x, raw))
    y_stack = np.vstack(corrected)
    n_spec, n_peaks = y_stack.shape[0], 2
    centers, widths, height = _peak_guesses(x, y_stack.mean(axis=0), n_peaks)

    def model(_x, *params):
        center = params[:n_peaks]
        width = params[n_peaks : 2 * n_peaks]
        amplitudes = np.asarray(params[2 * n_peaks :]).reshape(n_spec, n_peaks)
        pieces = []
        for amp in amplitudes:
            curve = np.zeros_like(x)
            for a, c, g in zip(amp, center, width):
                curve += lorentzian(x, a, c, g)
            pieces.append(curve)
        return np.concatenate(pieces)

    p0 = list(centers) + list(widths) + [height] * (n_spec * n_peaks)
    lower = [350, 395, 1.0, 1.0] + [0.0] * (n_spec * n_peaks)
    upper = [400, 425, 15.0, 15.0] + [1e4] * (n_spec * n_peaks)
    params, _ = curve_fit(model, x, y_stack.ravel(), p0=p0, bounds=(lower, upper), maxfev=60000)
    hwhm = params[n_peaks : 2 * n_peaks]
    amplitudes = params[2 * n_peaks :].reshape(n_spec, n_peaks)
    return {
        "e_center": float(params[0]),
        "a1_center": float(params[1]),
        "areas": amplitudes * hwhm * np.pi,
    }


def parallel_a1_area(geometry, areas):
    """A1 area of the parallel geometry that shares this spectrum's laser."""
    by_name = dict(zip(LINEAR_ORDER, areas))
    if geometry in ("HH", "HV", "Horizontal / None"):
        return float(by_name["HH"][1])
    if geometry in ("VV", "VH", "Vertical / None"):
        return float(by_name["VV"][1])
    return float(0.5 * (by_name["VV"][1] + by_name["HH"][1]))


def geometry_areas(geometry, areas):
    if geometry not in LINEAR_ORDER:
        return None
    row = dict(zip(LINEAR_ORDER, areas))[geometry]
    return float(row[0]), float(row[1])
