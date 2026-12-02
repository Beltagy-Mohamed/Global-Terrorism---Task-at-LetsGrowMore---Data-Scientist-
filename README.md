# Global Terrorism Database — educational EDA

`Global_Terrorism_pynb.ipynb` explores incident categories, countries, geographic coverage and reported casualties. It is an educational analysis, not a complete census, causal analysis or predictive model. Comparisons depend on source coverage and missingness.

## Data and rights

The original notebook expects **`globalterrorismdb_0718dist.csv`**, which is **not included**. Obtain that version from the Global Terrorism Database's rights holder under terms applicable to you; record the exact source/version, acquisition date and permitted uses. The repository does not establish a right to redistribute it or grant a dataset license. Do not substitute a different version without reviewing its schema and definitions. No source data are downloaded or exported by the notebook.

Put a permitted copy at `data/globalterrorismdb_0718dist.csv`, or set `GTD_DATA_PATH` to its path, and run from the repository root. The notebook reads Latin-1 CSV. Required columns:

```text
country_txt longitude latitude nkill nwound city target1 natlty1_txt
targsubtype1_txt weaptype1_txt iyear iday imonth targtype1_txt gname
region_txt attacktype1_txt success
```

The input must contain at least one incident. Numeric casualty fields must be finite and nonnegative when known; blanks remain unknown. Synthetic tests do not stand in for the absent licensed dataset.

## Cleaning policy

`gtd_cleaning.py` contains the transformations called by the notebook, with regression tests in `tests/test_gtd_cleaning.py`.

- **Population:** bad or missing coordinates do not remove incidents from categorical, country, year or casualty analyses. Only the map uses `geo_df`, which requires both axes.
- **Geography:** raw coordinates are kept in `longitude_raw`/`latitude_raw`. Those reserved raw columns remain authoritative on rerunning the helper, so estimates never silently become observed values or new donors. Out-of-range or nonnumeric axes are flagged as invalid. Missing valid axes may receive that known country's mean observed valid value, independently for latitude and longitude. Valid existing axes are not overwritten. Countries with no usable donors and missing/blank/`Unknown` country names remain unknown; the generic unknown country is not a shared donor group.
- **Honest map labels:** `longitude_imputed`, `latitude_imputed`, `coordinates_imputed` and `coordinate_status` distinguish observed positions, country-mean estimates and unmappable incidents. Country means are coarse plotting estimates, **not recovered precise incident locations**; a mean may not describe a physically plausible incident site. Map coverage and invalid/imputed counts are displayed explicitly. No map-based precision claim is made.
- **Casualties:** nullable `nkill`/`nwound` survive renaming to `killed_number`/`wounded_number`. Presence charts explicitly distinguish **Yes / No / Unknown**. A positive known component proves some casualties; zero plus an unknown component does not prove none.
- **Totals:** `total_victims_num` requires both counts; `known_casualty_lower_bound` sums available components and stays missing if both are unknown. These are casualty counts, not necessarily distinct people. Grouped sums use `min_count=1`, so an entirely unknown group is not displayed as a measured zero. Year/region summaries report total incidents and numbers with unknown killed/wounded counts. Their known-count sums are **lower bounds**, not imputed exact totals; cross-group rankings can still be biased by missingness.

## Run and test

Use Python **3.11**. In PowerShell, from this repository:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python -m ruff check gtd_cleaning.py tests
```

On POSIX, use `source .venv/bin/activate`. Tests use small synthetic DataFrames; they need no GTD CSV, network, profiling package, Basemap or scikit-learn. Dependencies are installed once, not by notebook cells.

After supplying permitted input, choose this environment in your notebook editor or execute without overwriting the committed notebook:

```powershell
python -m ipykernel install --sys-prefix --name python3
python -c "import nbformat; from nbclient import NotebookClient; nb=nbformat.read('Global_Terrorism_pynb.ipynb', as_version=4); NotebookClient(nb, timeout=300, kernel_name='python3').execute(); nbformat.write(nb, 'gtd.executed.ipynb')"
```

The full notebook has **not** been rerun with its missing original dataset. Retained pre-cleaning displays are historical evidence, not fresh results. Outputs from changed cleaning cells and dependent analyses were cleared; no replacement metrics or insights were invented. Historical versions remain in Git. Plotly's geographic rendering may depend on the viewer's map assets; no browser/map-render verification is claimed.
