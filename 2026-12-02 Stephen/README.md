# 2 Dec 2026 — Stephen

TERS and AFM of the University of Rochester MoS2 sample. Every spectrum cube uses a 637.89 nm laser and 1,568 spectral channels. The first line of a `SpecData` file is x pixels, y pixels, channel count, and laser wavelength in nm. Raman shift in `explorer/ters_data.py` is computed from that wavelength.

The explorer app is [sjsu-ters-2026-12-02](https://sjsu-ters-2026-12-02.streamlit.app).

AFM text grids are height, phase, and amplitude in the same stage frame as the full-sample overview. Height is in nm and the lateral axes are in µm. Each scan's grids sit in a nested folder of the same name (`TERS1/TERS1/`, and likewise for TERS2, TERS3, and `Full_Sample/AFM/`). The files are `Height(Sen).txt`, `Phase.txt`, and `Mag.txt`, with a png next to each.

## Scans

| Folder | Spectra | AFM | Where it sits |
| --- | --- | --- | --- |
| `TERS1` | 100 × 100, `TERS1_SpecData.txt` (about 73 MB) | 100 × 100 over 5.0 µm, origin (52.56, 46.30) µm | Lower-right flake |
| `TERS2` | 80 × 80, `TERS2_SpecData.txt` | 80 × 80 over 4 µm, origin (43.65, 57.20) µm | Upper-left cliff |
| `TERS3` | 60 × 60, `TERS3_SpecData.txt` | 60 × 60 over 3 µm, origin (44.39, 54.50) µm | Cliff below TERS2 |
| `TERS_extra` | 30 × 25, `TERS_extra_SpecData.txt` | No text grid and no stage position. The folder has AFM pngs and `U_Rochester_sample_TERS_extra_selection.aist`. | Selection without a stage coordinate |
| `Full_Sample` | None | 300 × 300 over 15 µm, origin (43.62, 46.20) µm | Overview that the smaller scans sit on |

`TERS3` also holds pngs named `TERS2_AFM_height1.png`, `TERS2_AFM_height2.png`, `TERS2_AFM_height3.png`, `TERS2_AFM_mag.png`, and `TERS2_AFM_phase.png`. Those are image exports stored with this scan. The TERS3 height, phase, and amplitude grids are the text files in `TERS3/TERS3/`. Rendered overview images in `Full_Sample` are `U_Rochester_AFM_height.png`, `U_Rochester_AFM_mag.png`, `U_Rochester_AFM_phase.png`, and `3D_AFM_height.png`.

## Explorer

`explorer/app.py` is the Streamlit app. `explorer/ters_data.py` reads the sibling scan folders, fits the E and A₁ phonons, and places each AFM grid on the full-sample stage frame. TERS1, TERS2, and TERS3 have stage positions. TERS extra does not. Run the app from `explorer/` with `streamlit run app.py`.

`explorer/.cache/` holds derived arrays and is not in git. The phonon fit uses a baseline on 352–368 and 428–448 cm⁻¹, then peaks in 368–399 cm⁻¹ (E) and 400–425 cm⁻¹ (A₁).
