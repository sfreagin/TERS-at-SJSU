# Smallwood Research Group data

Raw measurements stay in dated folders. Add a new folder for each session and leave older folders where they are. Notebooks and scripts load files by relative path, so moving or renaming a session breaks that day's analysis.

## Adding a session

Create a top-level folder named `YYYY-MM-DD First Last`.

Inside it, keep one folder per sample or scan, with the instrument export left as it came off the tool (`txt`, `l6s`, AFM grids, `SpecData` files). Put that day's notebooks and scripts in the same session folder, next to the data they read.

`Raman_ML` is not a measurement day. It is a compiled set of TERS cubes for `Analysis_PCA_TERS.ipynb`, and that notebook points at this folder by absolute path.

## Sessions

| Folder | Contents |
| --- | --- |
| `2026-11-17 Stephen Elias` | LabSpec Raman of bulk and exfoliated MoS2. `raman_compare.py` and `Analysis.ipynb` read `*/txt/*.txt` in this folder. App: [sjsu-ters-2026-11-17](https://sjsu-ters-2026-11-17.streamlit.app). |
| `2026-11-20 Stephen Elias` | Strained MoS2 polarization series and Raman maps. App: [sjsu-ters-11-20](https://sjsu-ters-11-20.streamlit.app). |
| `2026-12-02 Stephen` | TERS and AFM of the University of Rochester MoS2 sample. `explorer/` reads the sibling `TERS1`, `TERS2`, `TERS3`, `TERS_extra`, and `Full_Sample` folders. App: [sjsu-ters-2026-12-02](https://sjsu-ters-2026-12-02.streamlit.app). |
| `2026-12-10 Stephen Elias` | Far-field Raman of CIPS-family flake `CIPS_250515A`. `app.py` reads `CIPS/CIPS_250515A_ramanmap.txt`. App: [sjsu-ters-2026-12-10](https://sjsu-ters-2026-12-10.streamlit.app). |
| `Raman_ML` | CNT, graphene oxide, and map cubes `03` and `05` for the PCA notebook. |

## GitHub file size

GitHub rejects a single file over 100 MB. `TERS1_SpecData.txt` is about 73 MB, so a larger map from a later session will need [Git LFS](https://git-lfs.com) before it can be pushed.
