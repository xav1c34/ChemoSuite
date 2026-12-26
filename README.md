# ChemoSuite

**English** · [Русский](README_RU.md)

ChemoSuite is a Python application for the chemometric analysis of natural organic matter and industrial sludge lignin. It extracts molecular formulas, spectral indices and other descriptors from instrumental measurements. For samples measured by several methods, ChemoSuite combines the descriptors by sample identifier for multivariate analysis.

[Project website](https://xav1c34.github.io/ChemoSuite/) · [Web application](https://nom-spectra.streamlit.app/) · [Example data](demo_data/) · [Tests](tests/) · [Citation metadata](CITATION.cff)

## First analysis

1. Open the [web application](https://nom-spectra.streamlit.app/) and select **FT-ICR MS** in the sidebar.
2. Upload [sample_A_full.csv](demo_data/fticr_ms/sample_A_full.csv) or use **Open example** if available. The file contains 5,700 experimental peaks with columns `mass` (m/z) and `intensity`.
3. Inspect the peak list and spectrum. Check the mass calibration and intensity threshold before assigning formulas.
4. Assign candidate formulas and inspect the van Krevelen diagram. Each point represents a formula plotted by its atomic O/C and H/C ratios.

**Data provenance.** The experimental spectrum is a separate example. The synthetic classification table contains 12 observations in two groups of six. The groups were designed to be separable. Classification scores on these data cannot establish the origin of an environmental sample.

## Methods and input data

Method | Input | Main outputs
--- | --- | ---
[FT-ICR MS](modules/fticr_core.py) | Peak lists with m/z and intensity | Candidate formulas, mass errors, Kendrick mass defects, van Krevelen diagrams
[IRMS](modules/irms_core.py) | Isotope ratios and reference values | Isotopic composition (δ), two-source mixing estimates
[EEM / UV–Vis](modules/eem_core.py) | Excitation–emission matrices and absorbance spectra | PARAFAC components, fluorescence and absorbance indices
[FTIR](modules/ftir_core.py) | Wavenumber and absorbance or transmittance | Baseline-corrected spectra, band ratios
[Raman](modules/raman_core.py) | Raman shift and intensity | D and G band parameters
[¹³C / ¹H NMR](modules/nmr_core.py) | Chemical shift and intensity | Integrals over chemical shift regions
[Py-GC-MS / TGA](modules/thermal_core.py) | Pyrolysis peak tables or mass as a function of temperature | Pyrolysis marker ratios, mass loss by temperature interval
[SEC / GPC](modules/sec_core.py) | Chromatograms and calibration standards | Molecular mass distributions, Mn, Mw and dispersity
[Ion chromatography](modules/ic_core.py) | Ion concentrations | Charge balance and ion ratios
[CHNS-O](modules/elemental_core.py) | Elemental mass fractions, ash and moisture | Atomic ratios and nominal oxidation state of carbon
[Multiblock analysis](modules/chemo_ml.py) | Matched descriptor tables and class labels for supervised models | PCA projections, PLS-DA and OPLS-DA models, variable importance

## Figure settings

Select **Figure style** in the sidebar. **Interactive** uses a dark background for on-screen analysis. **Publication** uses a white background and dark axes. Both modes retain zoom and hover controls.

In **Figure export**, select PNG (150, 300 or 600 dpi), SVG or PDF. Publication exports support widths of 85 mm and 180 mm. Choose the width required by the journal. Use the download buttons below the plot for these settings. The Plotly camera button saves a browser snapshot.

Plotly figures are redrawn with Matplotlib for export. Check the downloaded layout, especially long labels, legends and 3D projections. Heatmaps may contain raster images in SVG and PDF files.

## Example figures

Analysis | Figures
--- | ---
Molecular composition | [Van Krevelen diagram](assets/fticr_van_krevelen.png) · [Kendrick mass defect](assets/fticr_kmd_plot.png) · [20-cell grid](assets/fticr_vk20_grid.png) · [Mass differences](assets/fticr_tmds_network.png)
Fluorescence | [EEM contour map](assets/eem_contour_map.png) · [PARAFAC profiles](assets/eem_parafac_profiles.png) · [Sample scores](assets/eem_parafac_scores.png)
Classification | [PLS-DA diagnostics](assets/ml_plsda_validation.png) · [Score plot](assets/ml_scores_3d_hotelling.png) · [S-plot](assets/ml_splot_biomarkers.png)

## Interpretation and limitations

- **Mass spectrometry.** Several formulas may fit the same mass tolerance. Record the ionization mode, tolerance in ppm, elemental bounds and isotope checks. A molecular formula alone cannot distinguish structural isomers.
- **Optical spectroscopy.** For inner filter correction, use absorbance and fluorescence measurements at the same dilution. Record the optical path length, scattering masks and number of PARAFAC components.
- **Reference materials.** Verify elemental values labelled with International Humic Substances Society (IHSS) sample names against the corresponding certificates. The example NMR profiles are simulated.
- **Classification.** In the [example table](demo_data/multimodal_ml/chemo_unified_multimodal.csv), use `Sample_ID` to match rows and `Class_Target` as the response. Exclude both from predictors. Keep replicates of each sample in the same validation fold. Evaluate predictive performance on independent experimental samples.

## Local installation

The [CI workflow](.github/workflows/ci.yml) specifies Python 3.10–3.13 on Linux and Windows. Run the following commands from the directory where you want to clone the repository.

```bash
git clone https://github.com/xav1c34/ChemoSuite.git
cd ChemoSuite
python -m venv .venv
```

Activate the environment in the current terminal.

- Windows PowerShell — `.\.venv\Scripts\Activate.ps1`
- Linux / macOS — `source .venv/bin/activate`

Install the [dependencies](requirements.txt) and start the application.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the URL printed by Streamlit, usually [localhost:8501](http://localhost:8501).

### Storage and project files

By default, uploaded spectra use temporary session storage. Save a `.chemo` project archive to resume work later. The [project manager](modules/project_io.py) stores structured data in ZIP archives. For reproducibility, retain the original input files, analysis parameters and Git commit alongside the archive.

For persistent storage in `user_spectra/` and directory imports, set `CHEMOSUITE_LOCAL_MODE=1` before starting Streamlit on your own computer. Leave this option disabled on public servers.

## Software verification

[app.py](app.py) selects the analytical method and interface language. The [views](views/) package contains the Streamlit interface. The [modules](modules/) package contains the numerical routines, file parsers and report generators.

Run the following regression test from the repository root. It checks the number of peaks in the experimental spectrum and runs formula assignment on the first 300 rows at a tolerance of 2 ppm. It also checks elemental and NMR examples.

```bash
python -m pytest -q tests/test_demo_pipelines.py::test_real_samples_and_reference_standards_verification
```

Run the full test suite with `python -m pytest -q`. These tests check software behaviour. Analytical accuracy requires separate validation against reference measurements.

## Version history

Version | Main changes
--- | ---
3.5.0 | Plot export, 20-cell van Krevelen grid and grouped cross-validation
3.0.0 | Eight analytical blocks, batch processing and reports
2.2.0 | OPLS-DA, sparse PLS-DA and project archives
2.1.0 | UV–Vis spectroscopy and integration of three measurement blocks
2.0.0 | EEM-PARAFAC and PLS-DA
1.0.0-fticr | Standalone FT-ICR MS analysis

## Authorship, citation and license

T. O. Bay designed the software architecture and developed the computational methods and web interface. ChemoSuite is distributed under the [MIT License](LICENSE).

The citation below follows [CITATION.cff](CITATION.cff). Cite the version used in your analysis.

Bay, T. O. (2026). *ChemoSuite: Multimodal Chemometrics Platform for Natural Organic Matter and Lignin Analysis* (Version 3.5.0). [GitHub](https://github.com/xav1c34/ChemoSuite).

<details>
<summary>BibTeX</summary>

```bibtex
@software{chemosuite2026,
  author  = {Bay, T. O.},
  title   = {{ChemoSuite: Multimodal Chemometrics Platform for Natural Organic Matter and Lignin Analysis}},
  year    = {2026},
  version = {3.5.0},
  url     = {https://github.com/xav1c34/ChemoSuite}
}
```

</details>
