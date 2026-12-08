# 17 Nov 2026 — Stephen Elias

Polarized Raman of bulk and exfoliated MoS2 on the Horiba XploRA Plus (100× VIS, 1200 gr/mm grating centered at 750 nm, 100 µm slit, 300 µm hole). Acquisitions are 50 s at 0.1% laser power. The lasers used are 532, 638, and 785 nm.

The comparison app is [sjsu-ters-2026-11-17](https://sjsu-ters-2026-11-17.streamlit.app).

## How a spot is stored

Each sample is its own folder. Inside it, `txt/` holds the LabSpec text export and `l6s/` holds the matching LabSpec file. A filename records the spot, clock time, spectrum index, wavelength, power, exposure, laser polarization, and analyzer setting. `H300_S100` is the 300 µm hole and 100 µm slit.

`raman_compare.py` treats one run as one sample folder, one clock time, and one laser wavelength. It reads `*/txt/*.txt` in this directory and fits the two first-order MoS2 peaks between 300 and 500 cm⁻¹. Parallel geometries are labeled VV, HH, VH, and HV from the laser and analyzer directions. Leave these folder names as they are: the script discovers runs from the folder name and the filename.

## Spots

| Folder | What was measured |
| --- | --- |
| `bulk_MoS2` | Eight spectra. At 532 nm the set is both laser directions with analyzer none, vertical, and horizontal. At 638 and 785 nm there is one spectrum each, laser vertical and analyzer none. |
| `exfoiliated_MoS2` | Four spectra, kept under the spelling used at export. Two clock times (10:13 and 10:33), 532 nm only, laser vertical and horizontal, analyzer none. |
| `exfoliated_MoS2` | Ten spectra at 532, 638, and 785 nm. Each wavelength has laser vertical and horizontal with the analyzer out; 638 and 785 nm were repeated at a second clock time. `exfoliated_MoS2.png` is the optical image. |
| `exfoliated_MoS2_blue1` … `blue5` | One pair each: 532 nm, laser vertical and horizontal, analyzer none. `exfoliated_MoS2_blue1.png` is the optical image for blue1. |
| `exfoliated_MoS2_edge` | Same 532 nm pair, taken on the flake edge. |

## Analysis in this folder

`Analysis.ipynb` plots the exfoliated and bulk spectra. `app.py` is the Streamlit app: it compares one polarization geometry across runs, and it imports `raman_compare.py`, so run it from this directory with `streamlit run app.py`.
