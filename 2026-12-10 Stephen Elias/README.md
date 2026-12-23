# 10 Dec 2026 — Stephen Elias

Far-field Raman of CIPS-family flake `CIPS_250515A`, formula `(Cu0.8Ag0.2)0.4In1.2P2S6`. The map text export records a 638 nm laser, 1% filter, 100× VIS objective, 600 gr/mm grating, 3 s per pixel, and circular laser polarization.

The CIPS files sit in `CIPS/`. `CIPS_250515A_ramanmap.txt` is the 21 × 21 map. Optical images use the `CIPS_250515A_*` names. LabSpec screenshots are `CIPS_RamanMap.png` and `CIPS_full_RamanMap.png`.

## Explorer

`app.py` is the Streamlit app. `cips_data.py` reads the map export. Run it from this directory with the research-group virtualenv:

```
streamlit run app.py
```

The explorer app is [sjsu-ters-2026-12-10](https://sjsu-ters-2026-12-10.streamlit.app).

On Streamlit Community Cloud, use repository `sfreagin/TERS-at-SJSU`, branch `main`, and main file path `2026-12-10 Stephen Elias/app.py`. Set the Python version to 3.12. The shared `requirements.txt` at the repo root includes Pillow, which the optical overlay uses to read the LabSpec map screenshot.

The Overview tab shows acquisition metadata, the mean spectrum, named peak positions, map QC, and the optical images. Each chart has a short description of what it is showing. The Map explorer tab shows where the chosen Raman channel is higher or lower across the flake, with crosshair profiles through the selected pixel and that pixel’s Raman spectrum. The horizontal lineout sits above the map on the same x axis, and the vertical lineout sits beside the map on the same y axis. Normalize by can leave the intensity maps and spectra in Counts, or divide them by the 268 cm⁻¹ intensity or the integrated 50–600 cm⁻¹ intensity so the display is a normalized intensity near 0 to 1. The channel list also includes 104/136 and 315/136 ratio maps. The Phase contrast tab maps where the 104 cm⁻¹ and 315 cm⁻¹ peaks are strong or weak compared with 136 cm⁻¹, and it shows scatter plots of how those normalized intensities compare from pixel to pixel. The Peak fits tab maps where each named peak sits on the Raman shift axis and what its FWHM is, and it shows the fitted curve for the selected pixel. FWHM is the full width at half maximum. The Line profile tab draws a line between two map pixels and shows how the 104/136 ratio, 315/136 ratio, and 104 cm⁻¹ position change along that line. The Optical overlay tab places the LabSpec camera view and the 104/136 ratio map on the same µm axes, using the green map grid to set the optical scale. Pixel, Flip Y axis, Hide spikes, and Normalize by stay above the tabs, and Overview, Map explorer, and Phase contrast remain the first tabs. Map axes are stage coordinates in µm, and the plotted x–y aspect follows the mapped sample size so a window resize does not stretch the chart. Flip Y axis starts on, matching the LabSpec map where y increases downward, and can be turned off. Normalize by starts on the 268 cm⁻¹ intensity and can be switched to Counts or to the integrated 50–600 cm⁻¹ intensity. The Map explorer starts on the 104 cm⁻¹ channel.
