"""Load the 17 Nov LabSpec spectra and fit the two first-order MoS2 peaks."""

from pathlib import Path
import re

import numpy as np
from scipy.optimize import curve_fit

DATA_ROOT = Path(__file__).resolve().parent
INDEX_RE = re.compile(r"_(\d{3})_\d+nm")
STAMP_RE = re.compile(r"_20261117_(\d{4})_")
WAVELENGTH_RE = re.compile(r"_(\d+nm)_")
PARALLEL = {
    ("Vertical", "Vertical"): "VV",
    ("Horizontal", "Horizontal"): "HH",
    ("Vertical", "Horizontal"): "VH",
    ("Horizontal", "Vertical"): "HV",
}
LINEAR_ORDER = ["VV", "HH", "VH", "HV"]
GEOMETRY_ORDER = LINEAR_ORDER + ["Vertical / None", "Horizontal / None"]
CROSSED_PARTNER = {
    "VV": "VH",
    "VH": "VV",
    "HH": "HV",
    "HV": "HH",
    "Vertical / None": "Horizontal / None",
    "Horizontal / None": "Vertical / None",
}
PHONON_WINDOW = (300.0, 500.0)
WAVELENGTHS = ["532 nm", "638 nm", "785 nm"]


def discover_runs(root=DATA_ROOT):
    """One run is one sample folder, clock time, and laser wavelength."""
    grouped = {}
    for path in sorted(Path(root).glob("*/txt/*.txt")):
        stamp = STAMP_RE.search(path.name)
        wavelength = WAVELENGTH_RE.search(path.name)
        if stamp is None or wavelength is None:
            continue
        key = (path.parent.parent.name, stamp.group(1), wavelength.group(1))
        grouped.setdefault(key, []).append(path)
    runs = []
    for folder, stamp, tag in sorted(grouped, key=lambda item: (item[2], item[1], item[0])):
        runs.append(
            {
                "id": f"{folder}|{stamp}|{tag}",
                "label": f"{folder} {stamp}",
                "folder": folder,
                "stamp": stamp,
                "wavelength": tag.replace("nm", " nm"),
                "wavelength_tag": tag,
            }
        )
    return runs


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
        "acquired": header.get("Acquired", ""),
        "resolution_cm": header.get("Spectral res.(cm-¹)", ""),
    }


def load_run(run_id, root=DATA_ROOT):
    """Return shift and a geometry -> counts map for one run id."""
    folder, stamp, tag = run_id.split("|")
    paths = sorted((Path(root) / folder / "txt").glob(f"*_{stamp}_*_{tag}_*.txt"))
    spectra = [_load_labspec_txt(path) for path in paths]
    spectra.sort(key=lambda item: (item["index"] is None, item["index"] or 0))
    if not spectra:
        raise FileNotFoundError(f"no spectra for {run_id}")
    shift = spectra[0]["shift"]
    mismatched = [item["geometry"] for item in spectra[1:] if not np.allclose(item["shift"], shift)]
    if mismatched:
        raise ValueError(f"{run_id} shift axis differs for {', '.join(mismatched)}")
    by_geometry = {item["geometry"]: item["counts"] for item in spectra}
    return shift, by_geometry, spectra


def geometries_in_order(by_geometry):
    names = [name for name in GEOMETRY_ORDER if name in by_geometry]
    names += [name for name in by_geometry if name not in names]
    return names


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


def _band_top(x, y, lo, hi, default):
    band = (x >= lo) & (x <= hi)
    if not np.any(band):
        return default
    return float(x[band][np.argmax(y[band])])


def _peak_guesses(x, y_mean, n_peaks):
    e_center = _band_top(x, y_mean, 370, 395, 383.0)
    a_center = _band_top(x, y_mean, 400, 420, 408.0)
    centers = [e_center - 6.0, e_center, a_center] if n_peaks == 3 else [e_center, a_center]
    half_max = 0.5 * y_mean.max()
    above = np.where(y_mean > half_max)[0]
    width = 4.0 if above.size < 2 else 0.5 * (x[above[-1]] - x[above[0]]) / n_peaks
    width = float(np.clip(width, 1.5, 12.0))
    height = float(np.clip(max(y_mean.max(), 1.0) / n_peaks, 0.0, 1e6))
    return centers[:n_peaks], [width] * n_peaks, height


def fit_shared(shift, by_geometry, n_peaks=2):
    """Shared-center Lorentzian fit of every geometry in the run.

    Areas has shape (n_spectra, n_peaks), in geometries_in_order.
    """
    order = geometries_in_order(by_geometry)
    mask = (shift >= PHONON_WINDOW[0]) & (shift <= PHONON_WINDOW[1])
    x = shift[mask]
    corrected = [by_geometry[name][mask] - asymmetric_poly_baseline(x, by_geometry[name][mask]) for name in order]
    y_stack = np.vstack(corrected)
    n_spec = y_stack.shape[0]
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

    if n_peaks == 3:
        lower = [350, 370, 395, 1, 1, 1] + [0.0] * (n_spec * 3)
        upper = [390, 405, 425, 15, 15, 15] + [1e6] * (n_spec * 3)
    else:
        lower = [350, 395, 1.0, 1.0] + [0.0] * (n_spec * n_peaks)
        upper = [400, 425, 15.0, 15.0] + [1e6] * (n_spec * n_peaks)
    p0 = np.clip(list(centers) + list(widths) + [height] * (n_spec * n_peaks), lower, upper)
    params, _ = curve_fit(model, x, y_stack.ravel(), p0=p0, bounds=(lower, upper), maxfev=60000)
    hwhm = params[n_peaks : 2 * n_peaks]
    amplitudes = params[2 * n_peaks :].reshape(n_spec, n_peaks)
    fitted = model(x, *params).reshape(n_spec, -1)
    residual = y_stack.ravel() - fitted.ravel()
    return {
        "order": order,
        "x": x,
        "corrected": y_stack,
        "fitted": fitted,
        "centers": params[:n_peaks],
        "hwhm": hwhm,
        "amplitudes": amplitudes,
        "areas": amplitudes * hwhm * np.pi,
        "e_center": float(params[0] if n_peaks == 2 else params[1]),
        "a1_center": float(params[1] if n_peaks == 2 else params[2]),
        "chi2": float(np.sum(residual**2)),
        "rms": float(np.sqrt(np.mean(residual**2))),
        "n_params": int(params.size),
    }


def reference_a1_area(geometry, order, areas):
    """A1 area used to scale a spectrum onto the rest of its run."""
    by_name = {name: areas[i] for i, name in enumerate(order)}
    if "VV" in by_name and "HH" in by_name:
        if geometry in ("HH", "HV", "Horizontal / None"):
            return float(by_name["HH"][1])
        if geometry in ("VV", "VH", "Vertical / None"):
            return float(by_name["VV"][1])
        return float(0.5 * (by_name["VV"][1] + by_name["HH"][1]))
    if "Vertical / None" in by_name:
        return float(by_name["Vertical / None"][1])
    if geometry in by_name:
        return float(by_name[geometry][1])
    return None


def geometry_areas(geometry, order, areas):
    if geometry not in order:
        return None
    row = areas[order.index(geometry)]
    return float(row[0]), float(row[1])
