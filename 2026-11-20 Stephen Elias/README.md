# 20 Nov 2026 — Stephen Elias

Polarized Raman and Raman maps of a strained MoS2 flake. Filenames call the flake `Strained_MoS2_3r1`. Spectra were taken on the Horiba XploRA Plus with the 532 nm laser, 100× VIS objective, 1200 gr/mm grating, 100 µm slit, and 300 µm hole.

Optical images at the top of this folder are `Strained_MoS2_3r1.png`, `Strained_MoS2_3r1_100x.png`, and `hockeystick_Strained_MoS2_3r1.png`.

The comparison app is [sjsu-ters-11-20](https://sjsu-ters-11-20.streamlit.app).

## Point spectra

Each point-spectrum folder has `txt/` and `l6s/` exports. `raman_compare.py` loads only folders whose names start with `hockeystick`, fits the two first-order MoS2 peaks between 300 and 500 cm⁻¹, and labels linear polarizations VV, HH, VH, and HV.

| Folder | What was measured |
| --- | --- |
| `setup` | Thirteen spectra used while choosing power and exposure. Most are 0.1% for 50 s or 30 s; two are 1% for 15 s. Laser vertical or horizontal, analyzer out. The Streamlit app does not load this folder. |
| `hockeystick1_foot` | Nine spectra at 0.1% for 30 s. Laser circular, vertical, and horizontal, each with analyzer vertical, horizontal, and none. |
| `hockeystick2_redhandle` | Same nine-geometry set. |
| `hockeystick2_bluehandle` | Same nine-geometry set. |
| `hockeystick4_palebluehandle` | Same nine-geometry set. |
| `hockeystick4_overlapbluehandle` | Same nine-geometry set. |

The nine hockeystick filenames share the clock time of that spot, so the index `001`–`009` is the polarization, not a repeat.

## Raman maps

Both maps are 532 nm, 1% filter, 10 s per pixel, circular laser, analyzer out. The LabSpec title field on both exports reads `Selenophosphate-532nm-165deg`. Each folder has the text export, a png, and the LabSpec `.l6m` and `.l6p` files.

| Folder | Map |
| --- | --- |
| `MoS2_RamanMap` | Main map, 10 by 10 pixels. Stage span about X −2.52 to 1.42 µm and Y −1.91 to 2.16 µm. Text file: `MoS2_RamanMap_txt.txt`. |
| `MoS2_RamanMap_foot` | Foot map, 5 by 10 pixels, on a different part of the stage. |

`MapAnalysis.ipynb` averages pixels inside each map. It treats a pixel as off the flake when the A₁ peak is below 1,000 counts, and splits the remaining pixels into the lower-X half and the higher-X half.

## Analysis in this folder

`Analysis.ipynb` starts from the hockeystick 1 foot spectra. `app.py` compares one polarization geometry across the hockeystick spots. Run it from this directory with `streamlit run app.py`.
