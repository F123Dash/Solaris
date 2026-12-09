# Reports

Saved results from Solaris, grouped by topic. Each topic folder holds its result tables (metrics) and a `figures/` folder. You can read all of it without the raw data.

**Start with [`final/README.md`](final/README.md).** It is the write-up of the 7 December 2026 run: test-split scores, validation, and figures.

## Layout

```
reports/
├── final/          write-up of the run, test-split tables, class map, PDF day report (2024-10-03)
├── data/           data coverage and quality checks
│   └── figures/        coverage_daily.png, qc/<day>.png
├── sxr/            soft X-ray (SoLEXS) detector: recall vs GOES, injection efficiency, start-rule grid
│   └── figures/        flare shapes, background, hardness, injection efficiency, recall by class
├── hxr/            hard X-ray (HEL1OS) detector
│   ├── eda/            noise per band, Neupert lag, band ratios (train)
│   ├── validation/     train/ and val/ audits vs the HEL1OS L2 catalogue and GOES
│   └── figures/        noise, Neupert lag, band ratios, recall by class
├── catalogue/      master catalogue vs GOES: comparison.csv, summary.json, train/ and val/ cohorts
│   └── figures/        recall by class
├── forecast/       forecast skill per model, class and horizon; alert hysteresis settings
│   └── figures/        reliability and TSS curves (val), TSS by horizon (val, test)
└── temperature/    SoLEXS hard/soft ratio as a temperature proxy vs GOES
    └── figures/        proxy fit (train, val)
```

| Folder | Made by | Split | Status |
| --- | --- | --- | --- |
| `final/` | `scripts/report.py`; the PDF comes from the dashboard (`src/viz/figures.py`) | test | **frozen, scored once** |
| `data/` | `scripts/build_manifest.py`, `scripts/validate_data.py` | all | data checks |
| `sxr/` | `scripts/eda_sxr.py`, `scripts/validate_sxr.py` | train / val | development |
| `hxr/eda/` | `scripts/eda_hxr.py` | train | development |
| `hxr/validation/` | `scripts/validate_hxr.py` (run of 2026-12-07) | train / val | development |
| `catalogue/` | `scripts/validate_master.py` (run of 2026-12-07) | train / val | development |
| `forecast/` | `scripts/forecast.py`, `scripts/forecast_tcn.py` | val; test in `test_metrics.csv` and the test rows of `tcn_metrics.csv` | **frozen** |
| `temperature/` | `scripts/temperature_proxy.py` | train / val | development |
| `*/figures/` with no plotting script of its own | `scripts/report_figures.py`, which draws them from the saved tables above | as the tables | — |

Each validation cohort folder (`hxr/validation/<split>/<cohort>/`, `catalogue/<split>/<cohort>/`) contains:

| File | What it is |
| --- | --- |
| `summary.json`, `summary.csv` | Headline numbers |
| `validation.md` | The same headline numbers as a readable table |
| `recall_per_class.csv` | Recall by flare class |

The per-row audits behind these summaries are large, and they repeat third-party catalogue rows. They are kept locally in `data/archive/` and are not in the repository. That includes every detection and reference flare, the matches, and the provisional master catalogue.

## The test split is scored once

The test split (2026-03-03 → 2026-10-12, see `config/model.yaml`) has been scored one time only.

- The scores are in `forecast/test_metrics.csv`, the `test` rows of `forecast/tcn_metrics.csv`, and `final/*_test.csv`.
- `scripts/forecast.py --score-test` refuses to run while `forecast/test_metrics.csv` exists.
- `scripts/forecast_tcn.py --score-test` refuses to run while `forecast/tcn_metrics.csv` has test rows.
- Because of those two guards, do not move, delete or edit either file.
- `scripts/report_figures.py` only reads the saved test scores. It never computes them again.

## Rebuilding

Each script writes to the folder shown above, and the undated folders are overwritten on every run. `validate_hxr.py` and `validate_master.py` refuse to write into a folder that already exists, so give them a new `--out` each time. Point that `--out` at `data/archive/...` and copy only the summary files listed above into `reports/`, so the large per-row audits stay out of the repository.

All times are UTC.

## Data sources and attribution

Every figure is drawn by this project (matplotlib, plotly, fpdf2). None is copied from a third-party document.

| Source | Where it appears here |
| --- | --- |
| **HEL1OS Level-2 hard X-ray flare catalogue** (ISRO, ISSDC / PRADAN), transcribed into `data/reference/hel1os_hxr_flares.csv` | The reference flares in `hxr/validation/`. Catalogue numbers and classes in `hxr/eda/neupert.csv`, `hxr/eda/band_ratios.csv` and `hxr/validation/*/reference_interval_fluence.csv` |
| **HEL1OS SEP contamination catalogue** (ISRO, ISSDC / PRADAN), transcribed into `data/reference/hel1os_sep_intervals.csv` | SEP flags behind the HXR and catalogue results |
| **GOES XRS flare list** (NOAA SWPC / NCEI) | The reference flares and classes behind every recall table |
| **Aditya-L1 SoLEXS and HEL1OS Level-1 data** (ISRO, ISSDC / PRADAN) | The input to everything here. Only derived values (rates, events, scores) are saved |

If you use these results, credit ISRO / ISSDC for the Aditya-L1 data and NOAA for GOES. Check PRADAN's data-use terms before you reuse the HEL1OS catalogue values.
