"""Load the 10 Dec 2026 CIPS Raman map and derive overview quantities."""

from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "CIPS"
MAP_PATH = DATA_DIR / "CIPS_250515A_ramanmap.txt"
FORMULA = "(Cu0.8Ag0.2)0.4In1.2P2S6"

# Windows around the peaks already visible in the mean map spectrum.
PEAK_WINDOWS = (
    (90.0, 112.0, "104 cm⁻¹", "low-frequency anion / CIPS-like"),
    (112.0, 130.0, "122 cm⁻¹", "low-frequency / IPS-like"),
    (130.0, 148.0, "136 cm⁻¹", "low-frequency / IPS-like"),
    (148.0, 170.0, "157 cm⁻¹", "S–P–P / P₂S₆"),
    (230.0, 250.0, "248 cm⁻¹", "PS₃ bending"),
    (255.0, 285.0, "268 cm⁻¹", "S–P–S"),
    (300.0, 330.0, "315 cm⁻¹", "Cu-related"),
    (360.0, 395.0, "375 cm⁻¹", "P–P"),
    (430.0, 470.0, "449 cm⁻¹", "P–S"),
    (530.0, 580.0, "556 cm⁻¹", "P–P / P–S"),
)

INTEGRATED_LABEL = "Integrated 50–600 cm⁻¹"
CUSTOM_LABEL = "Custom cm⁻¹"
NORM_COUNTS = "Counts"
NORM_268 = "268 cm⁻¹ intensity"
NORM_INTEGRATED = "Integrated 50–600 cm⁻¹"
NORM_CHOICES = (NORM_COUNTS, NORM_268, NORM_INTEGRATED)
NORM_PEAK_LABELS = ("104 cm⁻¹", "122 cm⁻¹", "136 cm⁻¹", "315 cm⁻¹")
RATIO_CHANNELS = (
    ("104/136 ratio", "104 cm⁻¹", "136 cm⁻¹"),
    ("315/136 ratio", "315 cm⁻¹", "136 cm⁻¹"),
)
MAP_WINDOW = (50.0, 600.0)
SPIKE_WINDOW = (800.0, 2400.0)
IMAGE_FILES = (
    ("CIPS_250515A_5xobj.png", "5× overview"),
    ("CIPS_250515A_5xobj2.jpg", "5× close-up"),
    ("CIPS_250515A_5xobj3.jpg", "5× triangular flake"),
    ("CIPS_250515A_10xobj1.jpg", "10× terraces"),
    ("CIPS_250515A_10xobj3.jpg", "10× flake"),
    ("CIPS_250515A_100xobj3.jpg", "100× striations"),
    ("CIPS_250515A_map.jpg", "100× mapped area"),
    ("CIPS_RamanMap.png", "LabSpec map grid"),
)


def _parse_header_line(line):
    text = line[1:].strip()
    if "=" not in text:
        return None, None
    key, value = text.split("=", 1)
    return key.strip(), value.strip()


def load_map(path=MAP_PATH):
    """Return the map cube, axes, and LabSpec header."""
    header = {}
    shift = None
    rows = []
    with Path(path).open(encoding="latin-1") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                key, value = _parse_header_line(line)
                if key:
                    header[key] = value
                continue
            values = np.fromstring(line, sep="\t")
            if values.size < 3:
                values = np.fromstring(line, sep=" ")
            if shift is None:
                shift = values.astype(float)
                continue
            rows.append(values.astype(float))

    table = np.vstack(rows)
    x = np.unique(np.round(table[:, 0], 5))
    y = np.unique(np.round(table[:, 1], 5))
    cube = np.full((y.size, x.size, shift.size), np.nan, dtype=float)
    x_index = {float(value): i for i, value in enumerate(x)}
    y_index = {float(value): i for i, value in enumerate(y)}
    for row in table:
        ix = x_index[float(np.round(row[0], 5))]
        iy = y_index[float(np.round(row[1], 5))]
        cube[iy, ix, :] = row[2:]

    if np.isnan(cube).any():
        raise ValueError("Raman map is missing one or more grid pixels.")

    return {
        "path": Path(path),
        "header": header,
        "shift": shift,
        "x": x.astype(float),
        "y": y.astype(float),
        "cube": cube,
        "nx": int(x.size),
        "ny": int(y.size),
        "mean": cube.mean(axis=(0, 1)),
        "median": np.median(cube, axis=(0, 1)),
    }


def nearest_index(shift, target):
    return int(np.argmin(np.abs(shift - target)))


def window_mask(shift, low, high):
    return (shift >= low) & (shift <= high)


def find_peaks(scan):
    """Locate each named peak at the mean-spectrum maximum in its window."""
    peaks = []
    shift = scan["shift"]
    mean = scan["mean"]
    cube = scan["cube"]
    for low, high, label, assignment in PEAK_WINDOWS:
        mask = window_mask(shift, low, high)
        local = np.flatnonzero(mask)
        index = int(local[np.argmax(mean[mask])])
        frame = cube[:, :, index]
        mean_counts = float(frame.mean())
        peaks.append(
            {
                "label": label,
                "assignment": assignment,
                "index": index,
                "shift": float(shift[index]),
                "mean": mean_counts,
                "median": float(np.median(frame)),
                "cv": float(frame.std() / mean_counts) if mean_counts else float("nan"),
                "window": (low, high),
            }
        )
    return peaks


def integrated_map(scan, low=MAP_WINDOW[0], high=MAP_WINDOW[1]):
    mask = window_mask(scan["shift"], low, high)
    return scan["cube"][:, :, mask].sum(axis=2)


def spike_mask(scan, threshold=400.0):
    """Flag pixels with a sharp spike above 800 cm⁻¹."""
    mask = window_mask(scan["shift"], SPIKE_WINDOW[0], SPIKE_WINDOW[1])
    high = scan["cube"][:, :, mask]
    return high.max(axis=2) >= threshold


def peak_frame(scan, peaks, label):
    peak = next(item for item in peaks if item["label"] == label)
    return np.asarray(scan["cube"][:, :, peak["index"]], dtype=float)


def reference_frame(scan, peaks, reference):
    if reference == NORM_INTEGRATED:
        return np.asarray(integrated_map(scan), dtype=float)
    return peak_frame(scan, peaks, "268 cm⁻¹")


def normalized_label(peak_label):
    return f"{peak_label} / reference"


def normalized_frame(scan, peaks, peak_label, reference):
    return normalize_values(peak_frame(scan, peaks, peak_label), scan, peaks, reference)


def normalize_values(values, scan, peaks, reference):
    """Divide a map by the chosen reference. Counts leaves the values unchanged."""
    values = np.asarray(values, dtype=float)
    if reference == NORM_COUNTS:
        return values.copy()
    reference_values = reference_frame(scan, peaks, reference)
    out = np.full(values.shape, np.nan, dtype=float)
    ok = np.isfinite(reference_values) & (reference_values > 0) & np.isfinite(values)
    out[ok] = values[ok] / reference_values[ok]
    return out


def spectrum_reference(scan, peaks, spectrum, reference):
    """Return the divisor for one spectrum, or 1 when the display stays in counts."""
    spectrum = np.asarray(spectrum, dtype=float)
    if reference == NORM_COUNTS:
        return 1.0
    if reference == NORM_INTEGRATED:
        mask = window_mask(scan["shift"], MAP_WINDOW[0], MAP_WINDOW[1])
        total = float(spectrum[mask].sum())
        return total if total > 0 else np.nan
    index = next(peak["index"] for peak in peaks if peak["label"] == "268 cm⁻¹")
    value = float(spectrum[index])
    return value if value > 0 else np.nan


def normalize_spectrum(scan, peaks, spectrum, reference):
    scale = spectrum_reference(scan, peaks, spectrum, reference)
    spectrum = np.asarray(spectrum, dtype=float)
    if not np.isfinite(scale) or scale == 0:
        return np.full(spectrum.shape, np.nan)
    return spectrum / scale


def ratio_frame(scan, peaks, numerator, denominator):
    top = peak_frame(scan, peaks, numerator)
    bottom = peak_frame(scan, peaks, denominator)
    out = np.full(top.shape, np.nan, dtype=float)
    ok = np.isfinite(top) & np.isfinite(bottom) & (bottom > 0)
    out[ok] = top[ok] / bottom[ok]
    return out


def derived_channel(channel):
    if channel.endswith(" / reference"):
        return "normalized"
    if any(channel == label for label, _, _ in RATIO_CHANNELS):
        return "ratio"
    return None


def channel_map(scan, channel, peaks):
    if channel == INTEGRATED_LABEL:
        return integrated_map(scan), "counts", None
    if channel == CUSTOM_LABEL:
        index = nearest_index(scan["shift"], scan.get("custom_shift", 268.0))
        return scan["cube"][:, :, index], "counts", float(scan["shift"][index])
    for peak in peaks:
        if peak["label"] == channel:
            return scan["cube"][:, :, peak["index"]], "counts", peak["shift"]
    raise KeyError(channel)


def percentile_limits(values, tail=2.0):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 1.0
    low = float(np.percentile(finite, tail))
    high = float(np.percentile(finite, 100.0 - tail))
    if high <= low:
        high = low + 1.0
    return low, high


def map_extent(scan):
    """Return the mapped sample bounds, including half a stage step past each edge pixel."""
    half_x = 0.5 * float(np.median(np.diff(scan["x"]))) if scan["nx"] > 1 else 0.5
    half_y = 0.5 * float(np.median(np.diff(scan["y"]))) if scan["ny"] > 1 else 0.5
    x0 = float(scan["x"][0] - half_x)
    x1 = float(scan["x"][-1] + half_x)
    y0 = float(scan["y"][0] - half_y)
    y1 = float(scan["y"][-1] + half_y)
    return {
        "half_x": half_x,
        "half_y": half_y,
        "x0": x0,
        "x1": x1,
        "y0": y0,
        "y1": y1,
        "x_span": x1 - x0,
        "y_span": y1 - y0,
    }


def map_view_size(scan, max_side=460):
    """Plot size in pixels so 1 µm on x equals 1 µm on y."""
    extent = map_extent(scan)
    scale = float(max_side) / max(extent["x_span"], extent["y_span"])
    width = max(1, int(round(extent["x_span"] * scale)))
    height = max(1, int(round(extent["y_span"] * scale)))
    return width, height


def header_value(header, *keys, default=""):
    for key in keys:
        if key in header and header[key] != "":
            return header[key]
    return default


def image_paths():
    found = []
    for name, caption in IMAGE_FILES:
        path = DATA_DIR / name
        if path.exists():
            found.append((path, caption))
    return found


FIT_PEAKS = tuple(label for _low, _high, label, _assignment in PEAK_WINDOWS)
LABSPEC_MAP = DATA_DIR / "CIPS_RamanMap.png"
CAMERA_CROP = (380, 212, 1397, 1008)

# Display windows are wider than the fit windows so the neighboring spectrum stays visible.
FIT_DISPLAY_WINDOWS = {
    "104 cm⁻¹": (85.0, 155.0),
    "122 cm⁻¹": (85.0, 155.0),
    "136 cm⁻¹": (85.0, 155.0),
    "157 cm⁻¹": (140.0, 182.0),
    "248 cm⁻¹": (225.0, 295.0),
    "268 cm⁻¹": (225.0, 295.0),
    "315 cm⁻¹": (290.0, 340.0),
    "375 cm⁻¹": (350.0, 405.0),
    "449 cm⁻¹": (420.0, 480.0),
    "556 cm⁻¹": (515.0, 600.0),
}

# Overlapped groups are fitted together. Extra components stay internal when they are not named peaks.
FIT_GROUPS = (
    {
        "window": (142.0, 178.0),
        "peaks": (
            {"label": "157 cm⁻¹", "guess": 157.0, "center": (148.0, 168.0), "sigma": (1.5, 25.0)},
        ),
    },
    {
        "window": (236.0, 290.0),
        "peaks": (
            {"label": "248 cm⁻¹", "guess": 248.0, "center": (244.0, 258.0), "sigma": (2.0, 14.0)},
            {"label": "268 cm⁻¹", "guess": 268.1, "center": (262.0, 274.0), "sigma": (2.0, 12.0)},
            {"label": None, "guess": 278.0, "center": (273.0, 286.0), "sigma": (2.0, 12.0)},
        ),
    },
    {
        "window": (355.0, 400.0),
        "peaks": (
            {"label": "375 cm⁻¹", "guess": 374.8, "center": (365.0, 385.0), "sigma": (1.5, 25.0)},
        ),
    },
    {
        "window": (425.0, 475.0),
        "peaks": (
            {"label": "449 cm⁻¹", "guess": 448.9, "center": (438.0, 460.0), "sigma": (1.5, 25.0)},
        ),
    },
    {
        "window": (522.0, 592.0),
        "peaks": (
            {"label": "556 cm⁻¹", "guess": 555.8, "center": (545.0, 568.0), "sigma": (1.5, 25.0)},
            {"label": None, "guess": 578.0, "center": (570.0, 588.0), "sigma": (1.5, 25.0)},
        ),
    },
)


def _gaussian(x, amplitude, center, sigma):
    return amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)


def _fit_low_peaks(shift, spectrum):
    from scipy.optimize import curve_fit

    mask = (shift >= 90.0) & (shift <= 150.0)
    x = shift[mask]
    y = spectrum[mask]

    def model(values, baseline, slope, a1, c1, s1, a2, c2, s2, a3, c3, s3):
        return (
            baseline
            + slope * (values - values.mean())
            + _gaussian(values, a1, c1, s1)
            + _gaussian(values, a2, c2, s2)
            + _gaussian(values, a3, c3, s3)
        )

    start = [float(np.median(y)), 0.0, 400.0, 103.8, 6.0, 800.0, 121.5, 6.0, 500.0, 136.3, 6.0]
    bounds = (
        [-np.inf, -np.inf, 0.0, 96.0, 2.0, 0.0, 114.0, 2.0, 0.0, 130.0, 2.0],
        [np.inf, np.inf, np.inf, 112.0, 18.0, np.inf, 128.0, 18.0, np.inf, 144.0, 18.0],
    )
    fitted, _ = curve_fit(model, x, y, p0=start, bounds=bounds, maxfev=8000)
    return {
        "104 cm⁻¹": (float(fitted[3]), float(2.3548 * abs(fitted[4]))),
        "122 cm⁻¹": (float(fitted[6]), float(2.3548 * abs(fitted[7]))),
        "136 cm⁻¹": (float(fitted[9]), float(2.3548 * abs(fitted[10]))),
    }


def _fit_single_peak(shift, spectrum, low, high, guess):
    from scipy.optimize import curve_fit

    mask = (shift >= low) & (shift <= high)
    x = shift[mask]
    y = spectrum[mask]

    def model(values, baseline, slope, amplitude, center, sigma):
        return baseline + slope * (values - values.mean()) + _gaussian(values, amplitude, center, sigma)

    start = [float(np.median(y)), 0.0, max(float(y.max() - np.median(y)), 1.0), guess, 6.0]
    bounds = ([-np.inf, -np.inf, 0.0, low, 1.5], [np.inf, np.inf, np.inf, high, 25.0])
    fitted, _ = curve_fit(model, x, y, p0=start, bounds=bounds, maxfev=4000)
    return float(fitted[3]), float(2.3548 * abs(fitted[4]))


def _fit_group(shift, spectrum, group):
    """Fit one overlapped peak group and return named centers, FWHM values, and the model curve."""
    from scipy.optimize import curve_fit

    low, high = group["window"]
    mask = (shift >= low) & (shift <= high)
    x = shift[mask]
    y = np.asarray(spectrum[mask], dtype=float)
    peaks = group["peaks"]
    count = len(peaks)

    def model(values, baseline, slope, *params):
        fitted = baseline + slope * (values - values.mean())
        for index in range(count):
            amplitude, center, sigma = params[3 * index : 3 * index + 3]
            fitted = fitted + _gaussian(values, amplitude, center, sigma)
        return fitted

    start = [float(np.median(y)), 0.0]
    lower = [-np.inf, -np.inf]
    upper = [np.inf, np.inf]
    for peak in peaks:
        center_low, center_high = peak["center"]
        sigma_low, sigma_high = peak["sigma"]
        guess = min(max(float(peak["guess"]), center_low + 0.2), center_high - 0.2)
        amplitude = max(float(np.interp(guess, shift, spectrum) - np.min(y)), 1.0)
        start.extend([amplitude, guess, min(max(6.0, sigma_low + 0.2), sigma_high - 0.2)])
        lower.extend([0.0, center_low, sigma_low])
        upper.extend([np.inf, center_high, sigma_high])
    fitted, _ = curve_fit(model, x, y, p0=start, bounds=(lower, upper), maxfev=12000)
    results = {}
    for index, peak in enumerate(peaks):
        if peak["label"] is None:
            continue
        center = float(fitted[3 + 3 * index])
        fwhm = float(2.3548 * abs(fitted[4 + 3 * index]))
        results[peak["label"]] = (center, fwhm)
    return results, x, model(x, *fitted)


def _fit_low_curve(shift, spectrum):
    from scipy.optimize import curve_fit

    mask = (shift >= 90.0) & (shift <= 150.0)
    x = shift[mask]
    y = spectrum[mask]

    def model(values, baseline, slope, a1, c1, s1, a2, c2, s2, a3, c3, s3):
        return (
            baseline
            + slope * (values - values.mean())
            + _gaussian(values, a1, c1, s1)
            + _gaussian(values, a2, c2, s2)
            + _gaussian(values, a3, c3, s3)
        )

    start = [float(np.median(y)), 0.0, 400.0, 103.8, 6.0, 800.0, 121.5, 6.0, 500.0, 136.3, 6.0]
    bounds = (
        [-np.inf, -np.inf, 0.0, 96.0, 2.0, 0.0, 114.0, 2.0, 0.0, 130.0, 2.0],
        [np.inf, np.inf, np.inf, 112.0, 18.0, np.inf, 128.0, 18.0, np.inf, 144.0, 18.0],
    )
    fitted, _ = curve_fit(model, x, y, p0=start, bounds=bounds, maxfev=8000)
    return x, model(x, *fitted)


def _fit_315_curve(shift, spectrum):
    from scipy.optimize import curve_fit

    mask = (shift >= 295.0) & (shift <= 335.0)
    x = shift[mask]
    y = spectrum[mask]

    def single(values, baseline, slope, amplitude, peak, sigma):
        return baseline + slope * (values - values.mean()) + _gaussian(values, amplitude, peak, sigma)

    start = [float(np.median(y)), 0.0, max(float(y.max() - np.median(y)), 1.0), 314.5, 6.0]
    bounds = ([-np.inf, -np.inf, 0.0, 295.0, 1.5], [np.inf, np.inf, np.inf, 335.0, 25.0])
    fitted, _ = curve_fit(single, x, y, p0=start, bounds=bounds, maxfev=4000)
    return x, single(x, *fitted)


def fit_display_window(label):
    return FIT_DISPLAY_WINDOWS[label]


def fit_peak_maps(scan):
    """Fit position and FWHM of every named peak at every map pixel."""
    ny, nx = scan["ny"], scan["nx"]
    position = {label: np.full((ny, nx), np.nan) for label in FIT_PEAKS}
    width = {label: np.full((ny, nx), np.nan) for label in FIT_PEAKS}
    for iy in range(ny):
        for ix in range(nx):
            spectrum = scan["cube"][iy, ix]
            try:
                low = _fit_low_peaks(scan["shift"], spectrum)
                for label in ("104 cm⁻¹", "122 cm⁻¹", "136 cm⁻¹"):
                    position[label][iy, ix], width[label][iy, ix] = low[label]
            except (RuntimeError, ValueError):
                pass
            try:
                position["315 cm⁻¹"][iy, ix], width["315 cm⁻¹"][iy, ix] = _fit_single_peak(
                    scan["shift"], spectrum, 295.0, 335.0, 314.5
                )
            except (RuntimeError, ValueError):
                pass
            for group in FIT_GROUPS:
                try:
                    fitted, _x, _curve = _fit_group(scan["shift"], spectrum, group)
                except (RuntimeError, ValueError):
                    continue
                for label, (center, fwhm) in fitted.items():
                    position[label][iy, ix] = center
                    width[label][iy, ix] = fwhm
    return position, width


def fitted_curve(scan, spectrum, label):
    """Return the fitted curve for one peak window, or None if the fit fails."""
    shift = scan["shift"]
    try:
        if label in ("104 cm⁻¹", "122 cm⁻¹", "136 cm⁻¹"):
            return _fit_low_curve(shift, spectrum)
        if label == "315 cm⁻¹":
            return _fit_315_curve(shift, spectrum)
        for group in FIT_GROUPS:
            if any(peak["label"] == label for peak in group["peaks"]):
                _fitted, x, curve = _fit_group(shift, spectrum, group)
                return x, curve
    except (RuntimeError, ValueError):
        return None
    return None


def _group_centers(profile, low, high, min_count):
    index = np.flatnonzero(profile >= min_count)
    index = index[(index >= low) & (index <= high)]
    if index.size == 0:
        return []
    groups = []
    start = previous = int(index[0])
    for value in index[1:]:
        value = int(value)
        if value > previous + 2:
            groups.append(0.5 * (start + previous))
            start = value
        previous = value
    groups.append(0.5 * (start + previous))
    return groups


def optical_registration(scan):
    """Crop the LabSpec camera view and place it on the Raman stage axes."""
    from PIL import Image

    image = np.asarray(Image.open(LABSPEC_MAP).convert("RGB"))
    x0, y0, x1, y1 = CAMERA_CROP
    crop = image[y0:y1, x0:x1]
    green = (crop[:, :, 1] > 170) & (crop[:, :, 1] > crop[:, :, 0] + 40) & (crop[:, :, 1] > crop[:, :, 2] + 40)
    x_centers = _group_centers(green[270:680, :].sum(axis=0), 400, 680, 6)
    y_centers = _group_centers(green[:, 400:680].sum(axis=1), 270, 680, 6)
    if len(x_centers) != scan["nx"] or len(y_centers) != scan["ny"]:
        raise ValueError("LabSpec map grid was not found in the optical screenshot.")
    dx = (float(scan["x"][-1]) - float(scan["x"][0])) / (x_centers[-1] - x_centers[0])
    dy = (float(scan["y"][-1]) - float(scan["y"][0])) / (y_centers[-1] - y_centers[0])
    return {
        "image": crop,
        "x0": float(scan["x"][0] - x_centers[0] * dx),
        "y0": float(scan["y"][0] - y_centers[0] * dy),
        "dx": float(dx),
        "dy": float(dy),
        "x_span": float(crop.shape[1] * dx),
        "y_span": float(crop.shape[0] * dy),
    }


def line_pixels(ix0, iy0, ix1, iy1):
    """Nearest map pixels along the line from the start pixel to the end pixel."""
    steps = int(max(abs(ix1 - ix0), abs(iy1 - iy0))) + 1
    xs = np.rint(np.linspace(ix0, ix1, steps)).astype(int)
    ys = np.rint(np.linspace(iy0, iy1, steps)).astype(int)
    pixels = []
    for ix, iy in zip(xs, ys):
        if not pixels or pixels[-1] != (int(ix), int(iy)):
            pixels.append((int(ix), int(iy)))
    return pixels


def pca_result(scan, spikes, hide_spikes=False, shape_norm=True, n_components=3):
    """PCA of the 50–600 cm⁻¹ spectra, with optional spike exclusion and shape normalization."""
    from sklearn.decomposition import PCA

    mask = window_mask(scan["shift"], MAP_WINDOW[0], MAP_WINDOW[1])
    spectra = np.asarray(scan["cube"][:, :, mask], dtype=float).reshape(-1, int(mask.sum()))
    if shape_norm:
        totals = spectra.sum(axis=1, keepdims=True)
        spectra = np.divide(spectra, totals, out=np.zeros_like(spectra), where=totals > 0)
    flat_spikes = np.asarray(spikes, dtype=bool).ravel()
    fit_rows = ~flat_spikes if hide_spikes else np.ones(spectra.shape[0], dtype=bool)
    model = PCA(n_components=n_components)
    model.fit(spectra[fit_rows])
    scores = model.transform(spectra)
    loadings = model.components_.copy()
    for index in range(n_components):
        peak = int(np.argmax(np.abs(loadings[index])))
        if loadings[index, peak] < 0:
            loadings[index] *= -1
            scores[:, index] *= -1
    score_maps = scores.reshape(scan["ny"], scan["nx"], n_components)
    if hide_spikes:
        score_maps = score_maps.copy()
        score_maps[spikes] = np.nan
    return {
        "shift": scan["shift"][mask],
        "loadings": loadings,
        "scores": score_maps,
        "variance": model.explained_variance_ratio_,
    }
