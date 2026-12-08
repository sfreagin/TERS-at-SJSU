"""Load the 2 Dec 2026 TERS maps and pick the MoS2 phonon peaks.

Spectra share one spectrometer axis. Raman shift is computed from the
637.89 nm laser stored on the first line of each SpecData file. AFM text
grids are in the same stage frame as the full-sample overview.
"""

from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path(__file__).resolve().parent / ".cache"

PHONON = (350.0, 450.0)
FIT_WINDOW = (360.0, 430.0)
E_BAND = (368.0, 399.0)
A1_BAND = (400.0, 425.0)
LASER_GAP = 30.0
# Shoulders used for the line under the two phonons. The laser tail and the
# photoluminescence are both steep, so a wide polynomial eats the peaks.
SHOULDERS = ((352.0, 368.0), (428.0, 448.0))
CACHE_VERSION = "v2"

SCANS = {
    "TERS1": {
        "label": "TERS1 — lower-right flake",
        "spectra": ROOT / "TERS1" / "TERS1_SpecData.txt",
        "afm": ROOT / "TERS1" / "TERS1",
        "staged": True,
    },
    "TERS2": {
        "label": "TERS2 — upper-left cliff",
        "spectra": ROOT / "TERS2" / "TERS2_SpecData.txt",
        "afm": ROOT / "TERS2" / "TERS2",
        "staged": True,
    },
    "TERS3": {
        "label": "TERS3 — cliff below TERS2",
        "spectra": ROOT / "TERS3" / "TERS3_SpecData.txt",
        "afm": ROOT / "TERS3" / "TERS3",
        "staged": True,
    },
    "extra": {
        "label": "TERS extra — no stage position",
        "spectra": ROOT / "TERS_extra" / "TERS_extra_SpecData.txt",
        "afm": None,
        "staged": False,
    },
}

OVERVIEW_DIR = ROOT / "Full_Sample" / "AFM"
AFM_FILES = {
    "height": "Height(Sen).txt",
    "phase": "Phase.txt",
    "amplitude": "Mag.txt",
}


def _read_afm(path):
    meta = {}
    skip = 0
    with open(path) as handle:
        for line in handle:
            if "=" in line and line[:1].isalpha():
                key, value = line.split("=", 1)
                meta[key.strip()] = value.strip()
                skip += 1
            else:
                break
    raw = np.loadtxt(path, skiprows=skip)
    nx = int(meta["XPoints"])
    ny = int(meta["YPoints"])
    if raw.shape[0] != nx * ny:
        raise ValueError(f"{path.name}: expected {nx * ny} pixels, found {raw.shape[0]}")
    grid = raw[:, 2].reshape(ny, nx)
    origin = (float(meta["XOrigin"]), float(meta["YOrigin"]))
    size = (float(meta["XSize"]), float(meta["YSize"]))
    return grid, origin, size, meta.get("ZUnits", "")


def _axis_centers(origin, size, count):
    pitch = size / count
    return origin + (np.arange(count) + 0.5) * pitch


def scan_frames():
    """Stage windows of the three maps that sit on the overview. No spectra."""
    frames = {}
    for name, spec in SCANS.items():
        if not spec["staged"]:
            continue
        _grid, origin, size, _units = _read_afm(spec["afm"] / AFM_FILES["height"])
        frames[name] = {
            "label": spec["label"],
            "x0": origin[0],
            "y0": origin[1],
            "x1": origin[0] + size[0],
            "y1": origin[1] + size[1],
        }
    return frames


def load_overview():
    """Full-sample AFM. Height, phase, and amplitude share one 15 µm frame."""
    height, origin, size, _units = _read_afm(OVERVIEW_DIR / AFM_FILES["height"])
    phase, _, _, _ = _read_afm(OVERVIEW_DIR / AFM_FILES["phase"])
    amplitude, _, _, _ = _read_afm(OVERVIEW_DIR / AFM_FILES["amplitude"])
    ny, nx = height.shape
    return {
        "nx": nx,
        "ny": ny,
        "x0": origin[0],
        "y0": origin[1],
        "x1": origin[0] + size[0],
        "y1": origin[1] + size[1],
        "x": _axis_centers(origin[0], size[0], nx),
        "y": _axis_centers(origin[1], size[1], ny),
        "height": height,
        "phase": phase,
        "amplitude": amplitude,
        "unit": "µm",
    }


def _read_spectra(path):
    with open(path) as handle:
        nx_text, ny_text, nchan_text, laser_text = handle.readline().split()
        nx, ny, nchan = int(nx_text), int(ny_text), int(nchan_text)
        laser = float(laser_text)
        axis_line = handle.readline().strip()
        separator = "\t" if "\t" in axis_line else " "
        wavelength = np.fromstring(axis_line, sep=separator, dtype=np.float64)
        if wavelength.size != nchan:
            raise ValueError(f"{path.name}: axis has {wavelength.size} channels, header says {nchan}")
        counts = np.empty((ny * nx, nchan), dtype=np.float32)
        for index in range(ny * nx):
            row = np.fromstring(handle.readline(), sep=separator, dtype=np.float32)
            if row.size != nchan:
                raise ValueError(f"{path.name}: spectrum {index} has {row.size} channels")
            counts[index] = row
    shift = 1e7 * (1.0 / laser - 1.0 / wavelength)
    order = np.argsort(shift)
    return nx, ny, laser, shift[order].astype(np.float64), counts[:, order]


def polynomial_baseline(x, spectra, order=3, niter=10, p=0.02):
    """Asymmetric polynomial baseline. spectra has shape (n, m).

    Same idea as the hockeystick fit: points above the curve keep a small
    weight so the polynomial stays under the peaks.
    """
    x = np.asarray(x, dtype=np.float64)
    spectra = np.asarray(spectra, dtype=np.float64)
    if spectra.ndim == 1:
        spectra = spectra[None, :]
    span = float(x[-1] - x[0])
    if span == 0:
        return np.repeat(spectra.mean(axis=1)[:, None], spectra.shape[1], axis=1)
    centered = (x - 0.5 * (x[0] + x[-1])) / (0.5 * span)
    vandermonde = np.vander(centered, N=order + 1, increasing=True)
    weight = np.ones_like(spectra)
    baseline = np.zeros_like(spectra)
    for _ in range(niter):
        weighted = vandermonde[None, :, :] * weight[:, :, None]
        normal = np.einsum("nmp,nmq->npq", weighted, vandermonde[None, :, :], optimize=True)
        moment = np.einsum("nmp,nm->np", weighted, spectra, optimize=True)
        coeff = np.linalg.solve(normal, moment[..., None])[..., 0]
        baseline = np.einsum("mp,np->nm", vandermonde, coeff, optimize=True)
        weight = np.where(spectra > baseline, p, 1.0 - p)
    return baseline


def _parabolic_max(x_band, values):
    """Sub-channel peak position. values has shape (n, m)."""
    count, width = values.shape
    if width == 0:
        return np.full(count, np.nan)
    center = values.argmax(axis=1)
    rows = np.arange(count)
    left = np.clip(center - 1, 0, width - 1)
    right = np.clip(center + 1, 0, width - 1)
    y_left = values[rows, left]
    y_center = values[rows, center]
    y_right = values[rows, right]
    step = (x_band[-1] - x_band[0]) / (width - 1) if width > 1 else 0.0
    delta = np.zeros(count, dtype=np.float64)
    denom = y_left - 2.0 * y_center + y_right
    interior = (center > 0) & (center < width - 1) & (denom != 0)
    delta[interior] = 0.5 * (y_left[interior] - y_right[interior]) / denom[interior]
    delta = np.clip(delta, -1.0, 1.0)
    return x_band[center] + delta * step


def local_baseline(x, spectra):
    """Straight line through the shoulders on either side of E and A1.

    spectra is one spectrum or a stack with shape (n, m). Returns the
    corrected spectra in the same shape.
    """
    spectra = np.asarray(spectra, dtype=np.float64)
    single = spectra.ndim == 1
    if single:
        spectra = spectra[None, :]
    shoulder = np.zeros(x.shape, dtype=bool)
    for start, stop in SHOULDERS:
        shoulder |= (x >= start) & (x <= stop)
    if int(shoulder.sum()) < 4:
        corrected = spectra - polynomial_baseline(x, spectra)
    else:
        xs = x[shoulder]
        ys = spectra[:, shoulder]
        centered = xs - xs.mean()
        slope = (ys * centered).sum(axis=1) / float(np.dot(centered, centered))
        intercept = ys.mean(axis=1)
        line = intercept[:, None] + slope[:, None] * (x - xs.mean())
        corrected = spectra - line
    return corrected[0] if single else corrected


def peak_maps(shift, counts):
    """Fast E and A1 picks for every pixel. counts is (n, channel) or (ny, nx, channel)."""
    shape = counts.shape[:-1]
    flat = np.asarray(counts, dtype=np.float32).reshape(-1, counts.shape[-1])
    window = (shift >= PHONON[0]) & (shift <= PHONON[1])
    x = shift[window]
    corrected = local_baseline(x, flat[:, window])
    e_band = (x >= E_BAND[0]) & (x <= E_BAND[1])
    a_band = (x >= A1_BAND[0]) & (x <= A1_BAND[1])
    e_values = corrected[:, e_band]
    a_values = corrected[:, a_band]
    e_height = e_values.max(axis=1)
    a_height = a_values.max(axis=1)
    e_pos = _parabolic_max(x[e_band], e_values)
    a_pos = _parabolic_max(x[a_band], a_values)
    weak_e = e_height <= 0
    weak_a = a_height <= 0
    e_pos = np.where(weak_e, np.nan, e_pos)
    a_pos = np.where(weak_a, np.nan, a_pos)
    separation = a_pos - e_pos
    ratio = np.where(a_height > 0, e_height / a_height, np.nan)
    def grid(values):
        return values.astype(np.float32).reshape(shape)

    return {
        "e_pos": grid(e_pos),
        "a1_pos": grid(a_pos),
        "e_height": grid(e_height),
        "a1_height": grid(a_height),
        "separation": grid(separation),
        "ratio": grid(ratio),
    }


def _cache_file(name, sources):
    stamp = "-".join(str(int(path.stat().st_mtime)) for path in sources)
    return CACHE / f"{name}-{CACHE_VERSION}-{stamp}.npz"


def load_scan(name):
    """One TERS grid: AFM (when present), raw counts, and peak maps."""
    spec = SCANS[name]
    sources = [spec["spectra"]]
    if spec["afm"] is not None:
        sources.extend(spec["afm"] / filename for filename in AFM_FILES.values())
    cache_file = _cache_file(name, sources)
    if cache_file.is_file():
        return _scan_from_cache(name, cache_file)

    nx, ny, laser, shift, counts = _read_spectra(spec["spectra"])
    counts = counts.reshape(ny, nx, -1)
    peaks = peak_maps(shift, counts)
    if spec["afm"] is None:
        origin = (0.0, 0.0)
        size = (float(nx), float(ny))
        height = phase = amplitude = None
        unit = "pixel"
        staged = False
    else:
        height, origin, size, _units = _read_afm(spec["afm"] / AFM_FILES["height"])
        phase, _, _, _ = _read_afm(spec["afm"] / AFM_FILES["phase"])
        amplitude, _, _, _ = _read_afm(spec["afm"] / AFM_FILES["amplitude"])
        if height.shape != (ny, nx):
            raise ValueError(f"{name}: AFM is {height.shape}, spectra are {(ny, nx)}")
        unit = "µm"
        staged = True

    scan = {
        "name": name,
        "label": spec["label"],
        "staged": staged,
        "unit": unit,
        "laser": laser,
        "nx": nx,
        "ny": ny,
        "x0": origin[0],
        "y0": origin[1],
        "x1": origin[0] + size[0],
        "y1": origin[1] + size[1],
        "x": _axis_centers(origin[0], size[0], nx),
        "y": _axis_centers(origin[1], size[1], ny),
        "shift": shift,
        "counts": counts,
        "height": height,
        "phase": phase,
        "amplitude": amplitude,
        **peaks,
    }
    _write_cache(cache_file, scan)
    return scan


def _write_cache(path, scan):
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        key: np.asarray(value)
        for key, value in scan.items()
        if isinstance(value, np.ndarray)
    }
    meta = {key: value for key, value in scan.items() if not isinstance(value, np.ndarray)}
    for key, value in list(meta.items()):
        if value is None:
            meta[key] = ""
            meta[f"{key}__none"] = "1"
    np.savez(path, **arrays, **{f"meta_{key}": np.asarray(value) for key, value in meta.items()})
    for old in path.parent.glob(f"{scan['name']}-*.npz"):
        if old != path:
            old.unlink()


def _scan_from_cache(name, path):
    stored = np.load(path, allow_pickle=False)
    scan = {"name": name}
    meta_none = set()
    for key in stored.files:
        if key.startswith("meta_") and key.endswith("__none"):
            meta_none.add(key[len("meta_") : -len("__none")])
    for key in stored.files:
        if not key.startswith("meta_"):
            scan[key] = stored[key]
            continue
        meta_key = key[len("meta_") :]
        if meta_key.endswith("__none"):
            continue
        if meta_key in meta_none:
            scan[meta_key] = None
            continue
        value = stored[key]
        if value.shape == ():
            item = value.item()
            if meta_key == "staged":
                item = str(item) in {"True", "1"}
            elif meta_key == "laser":
                item = float(item)
            elif meta_key in {"nx", "ny"}:
                item = int(item)
            elif meta_key in {"x0", "y0", "x1", "y1"}:
                item = float(item)
            else:
                item = str(item)
            scan[meta_key] = item
    stored.close()
    return scan


def lorentzian(x, amplitude, center, hwhm):
    return amplitude * hwhm**2 / ((x - center) ** 2 + hwhm**2)


def fit_phonons(shift, counts, n_peaks=2):
    """Two- or three-Lorentzian fit of one spectrum, or of several.

    Each spectrum is corrected with the shoulder line, then averaged. The
    model is the phonons plus a residual line, fit from 360 to 430 cm⁻¹.
    The third peak is a second E component. A center stuck on a bound is
    marked pinned.
    """
    if n_peaks not in (2, 3):
        raise ValueError("n_peaks must be 2 or 3")
    window = (shift >= PHONON[0]) & (shift <= PHONON[1])
    x = np.asarray(shift[window], dtype=np.float64)
    raw = np.asarray(counts, dtype=np.float64).reshape(-1, shift.size)[:, window]
    corrected = local_baseline(x, raw)
    y = corrected.mean(axis=0)
    view = (x >= FIT_WINDOW[0]) & (x <= FIT_WINDOW[1])
    xx = x[view]
    yy = y[view]

    def guess_center(band, default):
        chosen = (x >= band[0]) & (x <= band[1])
        if not np.any(chosen):
            return default
        center = float(_parabolic_max(x[chosen], y[chosen][None, :])[0])
        return center if np.isfinite(center) else default

    e_guess = guess_center(E_BAND, 385.0)
    a_guess = guess_center(A1_BAND, 408.0)
    if n_peaks == 2:
        center_bounds = [(368.0, 399.0), (400.0, 425.0)]
        centers = [e_guess, a_guess]
    else:
        center_bounds = [(365.0, 390.0), (378.0, 404.0), (400.0, 425.0)]
        centers = [e_guess - 5.0, e_guess + 4.0, a_guess]
    width_bounds = [(1.2, 12.0)] * n_peaks
    centers = [float(np.clip(center, lo, hi)) for center, (lo, hi) in zip(centers, center_bounds)]
    height = float(max(np.nanmax(yy), 1.0) / n_peaks)
    lower = [lo for lo, _hi in center_bounds] + [lo for lo, _hi in width_bounds] + [0.0] * n_peaks + [-2e3, -1e6]
    upper = [hi for _lo, hi in center_bounds] + [hi for _lo, hi in width_bounds] + [1e7] * n_peaks + [2e3, 1e6]
    guess = centers + [5.0] * n_peaks + [height] * n_peaks + [0.0, 0.0]

    def model(x_values, *params):
        center = params[:n_peaks]
        width = params[n_peaks : 2 * n_peaks]
        amplitude = params[2 * n_peaks : 3 * n_peaks]
        slope, intercept = params[-2:]
        curve = slope * x_values + intercept
        for amp, cen, wid in zip(amplitude, center, width):
            curve = curve + lorentzian(x_values, amp, cen, wid)
        return curve

    params, _covariance = curve_fit(model, xx, yy, p0=guess, bounds=(lower, upper), maxfev=30000)
    order = np.argsort(params[:n_peaks])
    names = ["E", "A₁"] if n_peaks == 2 else ["E₁", "E₂", "A₁"]
    peaks = []
    components = []
    phonons = np.zeros_like(xx)
    for name, index in zip(names, order):
        center = float(params[index])
        hwhm = float(params[n_peaks + index])
        amplitude = float(params[2 * n_peaks + index])
        lo, hi = center_bounds[index]
        component = lorentzian(xx, amplitude, center, hwhm)
        components.append(component)
        phonons += component
        width_lo, width_hi = width_bounds[index]
        peaks.append(
            {
                "name": name,
                "center": center,
                "fwhm": 2.0 * hwhm,
                "amplitude": amplitude,
                "area": amplitude * hwhm * np.pi,
                "pinned": center <= lo + 0.4 or center >= hi - 0.4 or hwhm >= width_hi - 0.05,
            }
        )
    slope, intercept = float(params[-2]), float(params[-1])
    curve = phonons + slope * xx + intercept
    residual = yy - curve
    return {
        "x": xx,
        "y": yy,
        "curve": curve,
        "components": components,
        "peaks": peaks,
        "rms": float(np.sqrt(np.mean(residual**2))),
        "n_spectra": int(raw.shape[0]),
    }


def gather(scan, pixels):
    """Raw counts for (ix, iy) pairs, shape (n, channel)."""
    if not pixels:
        return np.empty((0, scan["shift"].size), dtype=np.float32)
    ix = np.fromiter((pair[0] for pair in pixels), dtype=int, count=len(pixels))
    iy = np.fromiter((pair[1] for pair in pixels), dtype=int, count=len(pixels))
    return scan["counts"][iy, ix]


def segment_pixels(start, end):
    """Pixel centers along the segment from start (ix, iy) to end."""
    ix0, iy0 = start
    ix1, iy1 = end
    count = int(max(abs(ix1 - ix0), abs(iy1 - iy0))) + 1
    ix = np.rint(np.linspace(ix0, ix1, count)).astype(int)
    iy = np.rint(np.linspace(iy0, iy1, count)).astype(int)
    keep = np.ones(count, dtype=bool)
    keep[1:] = (ix[1:] != ix[:-1]) | (iy[1:] != iy[:-1])
    return ix[keep], iy[keep]


def pixels_inside(scan, x_range, y_range):
    x0, x1 = sorted(x_range)
    y0, y1 = sorted(y_range)
    ix = np.flatnonzero((scan["x"] >= x0) & (scan["x"] <= x1))
    iy = np.flatnonzero((scan["y"] >= y0) & (scan["y"] <= y1))
    return [(int(x_index), int(y_index)) for y_index in iy for x_index in ix]


def nearest_pixel(scan, x_value, y_value):
    ix = int(np.argmin(np.abs(scan["x"] - x_value)))
    iy = int(np.argmin(np.abs(scan["y"] - y_value)))
    return ix, iy


def window_mask(shift, kind):
    if kind == "phonon":
        return (shift >= PHONON[0]) & (shift <= PHONON[1])
    if kind == "stokes":
        return (shift >= 50.0) & (shift <= shift.max())
    return np.ones(shift.shape, dtype=bool)


def prepare_curve(shift, counts, kind, baseline, scale, a1_height):
    """One display curve. The laser line is removed so it does not set the scale."""
    y = np.asarray(counts, dtype=np.float64).copy()
    if baseline and kind == "phonon":
        band = window_mask(shift, "phonon")
        y[band] = local_baseline(shift[band], y[band])
    y[np.abs(shift) < LASER_GAP] = np.nan
    view = window_mask(shift, kind)
    shown = y[view]
    if scale == "max":
        peak = np.nanmax(shown) if np.isfinite(shown).any() else 1.0
        y = y / peak if peak and np.isfinite(peak) else y
    elif scale == "a1":
        y = y / a1_height if a1_height and np.isfinite(a1_height) and a1_height > 0 else y
    return shift[view], y[view]


def a1_of_curve(shift, counts):
    """Shoulder-corrected A1 height of one spectrum or a mean."""
    band = (shift >= PHONON[0]) & (shift <= PHONON[1])
    x = shift[band]
    corrected = local_baseline(x, np.asarray(counts, dtype=np.float64)[band])
    a_band = (x >= A1_BAND[0]) & (x <= A1_BAND[1])
    return float(np.max(corrected[a_band])) if np.any(a_band) else float("nan")
