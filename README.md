<div align="center">

<img src="assets/banner.svg" width="860" alt="Solaris banner: the title and tagline above the SoLEXS soft X-ray light curve of 3 October 2024, rising through the GOES C, M and X class bands to the X8.8 flare.">

# Solaris

**Solar flare nowcasting and forecasting from India's Aditya-L1 X-ray instruments**

![Python 3.12](https://img.shields.io/badge/python-3.12-blue?style=flat-square)
![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat-square)
![Dashboard: Streamlit](https://img.shields.io/badge/dashboard-Streamlit-orange?style=flat-square)

[Results](#results) • [Get the data](#get-the-data) • [Run the pipeline](#run-the-pipeline) • [Notebooks](#notebooks) • [Reports](reports/README.md)

</div>

Solaris reads soft X-rays from **SoLEXS** and hard X-rays from **HEL1OS**, two instruments on Aditya-L1. It finds flares as they happen (the nowcast), joins them into one flare catalogue, and gives the probability that a C-class or M-class flare starts in the next 10, 30 or 60 minutes (the forecast). GOES-18 X-ray data is the reference it learns from and is scored against.

Every detector is causal: it only sees data up to the current minute. You can replay any archived day minute by minute and watch alerts switch on as they would have live.

<p align="center">
  <img src="reports/data/figures/qc/2024-10-03.png" width="820" alt="One day of data, 3 October 2024: GOES flux, SoLEXS count rates and HEL1OS count rates stacked on a shared time axis, all peaking together at the X8.8 flare just after 12:00 UTC.">
</p>

<p align="center"><sub>3 October 2024, the day of an X8.8 flare: GOES (top), SoLEXS (middle) and HEL1OS (bottom). The shaded band marks where the SoLEXS detector compresses.</sub></p>

## Quick start

You need Python 3.12 and [Poetry](https://python-poetry.org/). No mission data is needed to install, test or read the results:

```bash
git clone https://github.com/F123Dash/Solaris.git
cd Solaris
poetry install --extras "model app"
poetry run pytest
```

Tests that need the processed data skip themselves until you build it. To look at results straight away, open [`reports/`](reports/README.md) or the [notebooks](#notebooks): both are saved with their output and render on GitHub.

## The mission: Aditya-L1

[Aditya-L1](https://www.isro.gov.in/Aditya_L1.html) is ISRO's solar observatory. It launched on PSLV-C57 on 2 September 2023. On 6 January 2024 it [entered a halo orbit](https://www.isro.gov.in/halo-orbit-insertion-adtya-l1.html) around L1, the Sun-Earth Lagrange point about 1.5 million km from Earth.

It carries seven payloads: four observe the Sun remotely and three measure the space around the spacecraft. Solaris uses two of the remote-sensing ones. Both are X-ray spectrometers that see the Sun as a single point of light, so they measure how bright the whole disc is, not where a flare sits.

| Instrument | Measures | How Solaris uses it |
| --- | --- | --- |
| **SoLEXS**, Solar Low Energy X-ray Spectrometer | Soft X-rays, about 2-22 keV, every second | Detects and classifies flares as they rise and decay |
| **HEL1OS**, High Energy L1 Orbiting X-ray Spectrometer | Hard X-rays, about 10-150 keV, binned to 10 s | Catches the impulsive burst that usually comes minutes before the soft X-ray peak |
| **GOES-18 XRS** (NOAA, for reference) | 1-8 Å X-ray flux at Earth | Defines the flare classes: C from 10⁻⁶, M from 10⁻⁵, X from 10⁻⁴ W/m² |

Aditya-L1's data reaches ISSDC's [PRADAN](https://pradan.issdc.gov.in/al1/) archive about a day after downlink. So "real time" in Solaris means a minute-by-minute replay of archived Level-1 data, run exactly as a live system would.

## How it works

```mermaid
flowchart LR
    A[SoLEXS Level-1<br/>1 s soft X-rays] --> D[1-min joint table]
    B[HEL1OS Level-1<br/>10 s hard X-rays] --> D
    C[GOES-18 XRS<br/>flux + flare list] --> D
    D --> E[SXR detector<br/>nowcast]
    B --> F[HXR detector]
    E --> G[Master catalogue]
    F --> G
    D --> H[Forecast models<br/>10/30/60 min]
    H --> I[Alerts]
    E --> J[Dashboard replay]
    I --> J
```

1. **Data.** Daily SoLEXS and HEL1OS zips are read in place, without extracting anything. They become a 1-second SoLEXS series, 10-second HEL1OS bins, and a 1-minute table aligned with GOES.
2. **Nowcast.** A state machine on the smoothed 1-minute SoLEXS rate opens an event after 3 rising minutes that lift the rate by at least 20 %. The event closes once the rate falls halfway back to its starting level, or 60 minutes after the peak. A fitted map from peak rate to GOES flux gives each flare its class.
3. **Hard X-rays.** HEL1OS counts are far noisier than Poisson, so the HXR detector uses a robust spread (MAD) instead of a Poisson z-score. Its events usually arrive minutes before the soft X-ray peak.
4. **Catalogue.** SXR and HXR events merge into one row per flare, with energetic-particle (SEP) intervals flagged.
5. **Forecast.** Logistic regression and LightGBM run on 21 causal features. Their probabilities are calibrated, and alerts switch on and off with hysteresis so they don't flicker.

The data is split by time: train (Jul 2024 to Aug 2025), validation (Sep 2025 to Feb 2026) and test (Mar to Oct 2026). Everything was fitted and tuned on train and validation.

## Results

Scores on the test split, which was scored once and never used for tuning (the HXR row covers all splits):

| What | Result |
| --- | --- |
| SXR nowcast, M-class and above found | 98.4 % of 124 flares, median trigger 4 min after the GOES start |
| SXR class letter correct | 92.7 % of flares (94.3 % for M and above) |
| HXR detector vs the HEL1OS flare catalogue (all 120 catalogue flares, every split) | 120/120 overlapped, 119/120 starts within 600 s |
| M+ alert, 30 min ahead | 92 % of M flares caught, 0.87 false alarms per day, median 38.5 min before the peak |
| M+ forecast skill, 30 min (TSS) | 0.43 for LightGBM, 0.51 with the alert hysteresis |

<p align="center">
  <img src="reports/final/class_map.png" width="400" alt="Class map: SoLEXS peak count rate against GOES peak flux, with the fitted normal branch and the compressed branch above 14 000 counts per second.">
  <img src="reports/forecast/figures/test_tss_by_horizon.png" width="420" alt="Forecast skill on the test split: TSS against horizon for C+ and M+ flares, each model drawn as a line; LightGBM and logistic regression sit well above persistence and climatology.">
</p>

<p align="center">
  <img src="reports/hxr/figures/validation_recall.png" width="820" alt="HXR detector recall per GOES class on train and val, against the HEL1OS catalogue (left) and against GOES flares (right).">
</p>
<p align="center">
  <img src="reports/catalogue/figures/recall_per_class.png" width="820" alt="Master catalogue recall per GOES class on train and val, for the SXR component and for the whole catalogue.">
</p>
<p align="center">
  <img src="reports/sxr/figures/injection_efficiency.png" width="400" alt="SXR detection efficiency against injected peak excess rate: about 50 % at 10 counts per second and close to 100 % at 100.">
  <img src="reports/temperature/figures/proxy_fit.png" width="420" alt="SoLEXS hard/soft ratio against the GOES short/long ratio on train and val, with the line fitted on train.">
</p>

<p align="center"><sub>Top to bottom: HXR detector recall per class (train, val); master catalogue recall per class; SXR detection efficiency for injected flares; the SoLEXS temperature proxy against GOES.</sub></p>

<p align="center">
  <img src="reports/sxr/figures/reference_flares.png" width="820" alt="Twenty reference flares from B8 to X8.8: SoLEXS count rate in blue and GOES flux in red, overlaid on twin axes, with the GOES start marked by a dotted line.">
</p>

<p align="center"><sub>Twenty reference flares, B8.7 to X8.8: SoLEXS (blue) tracks GOES (red) across three orders of magnitude.</sub></p>

> [!NOTE]
> Every model beats persistence and climatology, but skill is modest: TSS 0.2 to 0.5. The class letter misses the 95 % target on test, mostly on B flares. See the [run write-up](reports/final/README.md) for every table, the limitations and the HXR and catalogue numbers.

## Get the data

| Data | Where from | Put it in | Size here |
| --- | --- | --- | --- |
| SoLEXS Level-1, daily zips `AL1_SLX_L1_<date>_v*.zip` | [PRADAN](https://pradan.issdc.gov.in/al1/) (account needed) | `data/raw_solexs/` | 850 zips, 4.4 GB |
| HEL1OS Level-1 zips `HLS_<date>_<time>_*sec_lev1_V*.zip` | [PRADAN](https://pradan.issdc.gov.in/al1/) (account needed) | `data/raw_hel1os/level1/` | 2 760 zips, 118 GB |
| GOES-18/19 XRS 1-min flux and flare summaries | NOAA NCEI, downloaded for you by `scripts/fetch_goes.py` | `data/raw_goes/` | 201 MB |
| HEL1OS Level-2 flare and SEP catalogues | Already transcribed in `data/reference/` | nothing to do | 32 KB |

The pipeline finds zips anywhere below those folders, so any sub-folder layout works, for example `data/raw_solexs/2024/10/`. Keep the zips zipped: Solaris reads them in place.

> [!WARNING]
> Never commit raw data or a download script that holds your PRADAN session cookie. `.gitignore` already keeps `data/` (apart from `data/reference/`) and every `*.sh` out of git.

## Run the pipeline

Run these from the repo root, in order. Each step writes the inputs of the next one into `data/`, and its results and figures into `reports/`.

```bash
# 1. Data
poetry run python scripts/build_manifest.py      # index the zips, pick versions, coverage
poetry run python scripts/fetch_goes.py          # GOES 1-min flux and flare lists
poetry run python scripts/process.py             # SoLEXS 1 s and HEL1OS 10 s light curves
poetry run python scripts/build_joint.py         # 1-min joint table with SEP and compression flags
poetry run python scripts/validate_data.py       # acceptance checks and daily QC plots

# 2. Soft X-ray nowcast
poetry run python scripts/eda_sxr.py             # flare shapes and start-rule grid (train only)
poetry run python scripts/detect_sxr.py          # causal SXR detector -> data/catalogue/sxr_events.parquet
poetry run python scripts/validate_sxr.py        # recall vs GOES, injection efficiency

# 3. Hard X-rays and the temperature proxy
poetry run python scripts/eda_hxr.py             # HEL1OS noise, Neupert lag, band ratios (train only)
poetry run python scripts/temperature_proxy.py   # SoLEXS hard/soft ratio vs GOES

# 4. Forecast and report
poetry run python scripts/forecast.py            # models, calibration, val scores
poetry run python scripts/report.py              # test tables and the class map
poetry run python scripts/report_figures.py      # figures drawn from the saved tables
```

> [!IMPORTANT]
> The test split is scored once. `forecast.py --score-test` and `forecast_tcn.py --score-test` refuse to run again while their saved test scores exist in `reports/forecast/`. Don't move or delete those files.

### HXR detector and master catalogue

These scripts take every input and output path as a flag, so each run is explicit. Run any of them with `--help` for its full list.

| Script | What it does |
| --- | --- |
| `detect_hxr.py` | HXR detector on the 10 s HEL1OS counts for one split (train or val) |
| `validate_hxr.py` | Audits the HXR events against the HEL1OS catalogue and GOES |
| `archive_hxr.py` | Runs the frozen HXR detector over the whole archive in one pass |
| `measure_context.py` | Adds coverage, Neupert-lag and SEP context to catalogue rows |
| `build_catalogue.py` | Builds the master catalogue from the SXR and HXR event tables |
| `archive_catalogue.py` | Assembles the whole-archive master catalogue |
| `validate_master.py` | Scores the master catalogue against GOES (train and val) |

The dashboard needs the whole-archive HXR events. After the main steps above, build them and copy the two tables into `data/catalogue/`:

```bash
poetry run python scripts/archive_hxr.py --input data/processed/hel1os_10s.parquet --policy config/hxr.yaml \
  --bands config/bands.yaml --sep data/interim/sep_detected.parquet --out data/catalogue/archive/detector
poetry run python scripts/archive_catalogue.py --sxr data/catalogue/sxr_events.parquet \
  --archive data/catalogue/archive/detector --data data --out data/catalogue/archive/catalogue --policy config/hxr.yaml
cp data/catalogue/archive/catalogue/{hxr_events,master_catalogue}.parquet data/catalogue/
```

Together they took about 21 minutes on the full archive. Both scripts refuse to write into an existing folder, so remove `data/catalogue/archive/` before a second run.

Settings live in `config/hxr.yaml`. Write `validate_hxr.py` and `validate_master.py` output to a new folder under `data/archive/`, then copy only the summary files into `reports/`.

### Optional: the TCN forecast

`scripts/forecast_tcn.py` adds a small temporal convolutional network. It needs PyTorch, which comes with the optional `tcn` extra. Poetry pulls the CPU-only build from PyTorch's own package index, so you don't download the much larger GPU build:

```bash
poetry install --extras "model app tcn"
poetry run python scripts/forecast_tcn.py
```

## Notebooks

Six notebooks walk through the pipeline in order. They read the saved outputs, and they're committed with their results, so you can read them on GitHub without running anything.

| Notebook | Covers |
| --- | --- |
| [`01_data`](notebooks/01_data.ipynb) | The instruments, data coverage, splits and daily quality checks |
| [`02_sxr_nowcast`](notebooks/02_sxr_nowcast.ipynb) | The SoLEXS detector, the class map and its scores against GOES |
| [`03_hxr`](notebooks/03_hxr.ipynb) | HEL1OS noise, the HXR detector and its validation, including the frozen HXR test |
| [`04_master_catalogue_sep`](notebooks/04_master_catalogue_sep.ipynb) | The merged catalogue, SEP intervals and the temperature proxy |
| [`05_forecast_alerts`](notebooks/05_forecast_alerts.ipynb) | Features, forecast models, calibration, alert hysteresis and test scores |
| [`06_day_through_solaris`](notebooks/06_day_through_solaris.ipynb) | 3 October 2024 replayed minute by minute, ending with the PDF day report |

To run them yourself you need the processed data from the pipeline above. Then open them in VS Code or Jupyter with the project's `.venv` as the kernel.

## Dashboard

Solaris comes with a dashboard for exploring the data. Pick any archived day to replay it, look over the whole day with its flare catalogue, check the forecasts, and export figures or a PDF report of the day.

```bash
poetry run streamlit run src/viz/app.py
```

<p align="center">
  <img src="assets/dashboard_replay.png" width="860" alt="The Solaris dashboard replaying 3 October 2024 at 12:00 UTC. A banner reads 'Flare in progress: C7.9' with the chance of a C+ or M+ flare in the next 10, 30 and 60 minutes. Below it, stacked panels show the SoLEXS rate as a dark shadow against amber GOES class bands with labelled flares, HEL1OS counts, hardness ratios and the forecast probabilities.">
</p>

Pick a day, press **Play**, and Solaris replays it minute by minute, at 1 to 120 minutes of data per second. The detector and the forecast see only the minutes already played, just as they would live.

The banner at the top says what is happening now. It names an open flare with its estimated class and uncertainty, and gives the chance of a C+ or M+ flare starting in the next 10, 30 and 60 minutes. The status lamp is fully lit while a flare is open, glows while the M+ 30-minute alert is on, and is off otherwise. After a HEL1OS trigger, the banner adds the expected soft X-ray peak time.

Below the banner, the panels share one time axis:

- **SoLEXS rate**, drawn as a dark shadow against the lit GOES class bands, with each detected flare labelled. Bars run from the first forecast alert to each GOES flare's peak.
- **HEL1OS counts** in its energy bands, with HXR triggers marked.
- **Hardness**, the hard-to-soft ratio for both instruments.
- **Forecast probabilities**, P(C+) and P(M+) for the next 30 minutes.

A blue haze marks solar energetic particle (SEP) intervals, and data gaps and the minutes not yet replayed are covered over. Drag across the plot to open that stretch at full resolution: 1 s SoLEXS and 10 s HEL1OS.

| View | Shows |
| --- | --- |
| Replay | The day minute by minute, as above |
| Archive | The whole day at once, with the master catalogue |
| Forecast | The 10, 30 and 60 min probabilities for the day, plus the test scores |
| Live GOES | NOAA SWPC's real-time X-ray flux; Aditya-L1 itself has no live feed |
| Terms | An overview and a glossary of every term on screen |

**Download PNGs** saves each chart as a white, print-ready figure, and **Day report** downloads the day as a PDF with its figures, event tables and glossary. The dashboard needs the processed data, including the [HXR archive step](#hxr-detector-and-master-catalogue). Without it, the app says which files are missing.

## Project layout

```text
Solaris/
├── config/                 YAML settings
│   ├── bands.yaml              energy bands for SoLEXS and HEL1OS
│   ├── detector.yaml           SXR detector rules and the class map
│   ├── hxr.yaml                HXR detector and catalogue merge
│   ├── model.yaml              splits, forecast labels and horizons
│   └── paths.yaml              where every folder lives
├── src/                    the solaris package
│   ├── config.py               loads config/, split windows, hashing
│   ├── data_io/                read SoLEXS, HEL1OS and GOES straight from zips; manifest and coverage
│   ├── clean/                  running background, interval helpers, SEP detection
│   ├── detect/                 SXR detector, class map, HXR detectors, SXR/HXR merge
│   ├── features/               causal forecast features
│   ├── models/                 labels and skill metrics (TSS, Brier skill)
│   ├── alerts/                 alert hysteresis and the status banner
│   ├── evaluate/               catalogue validation against GOES and the HEL1OS catalogue
│   └── viz/                    dashboard (app.py), replay engine, figures, PDF day report, glossary
├── scripts/                one script per pipeline step (see above)
├── notebooks/              six walk-through notebooks, saved with outputs
├── reports/                saved results and figures, one folder per topic
├── tests/                  pytest suite; data-dependent tests skip without data
├── assets/                 README images
├── data/                   raw and processed data, not in git
│   └── reference/              HEL1OS Level-2 flare and SEP catalogues (in git)
├── .streamlit/             dashboard theme
└── pyproject.toml          Poetry project: dependencies and the model/app extras
```

## Credits and links

Aditya-L1 SoLEXS and HEL1OS data and the HEL1OS Level-2 catalogues come from ISRO through ISSDC's PRADAN portal. GOES X-ray data comes from NOAA. If you use these results, please credit both, and check PRADAN's data-use terms before reusing the catalogue values.

- [Aditya-L1 mission page](https://www.isro.gov.in/Aditya_L1.html) at ISRO
- [Aditya-L1 halo-orbit insertion](https://www.isro.gov.in/halo-orbit-insertion-adtya-l1.html), ISRO's announcement
- [PRADAN](https://pradan.issdc.gov.in/al1/), ISSDC's Aditya-L1 data archive
- [GOES X-ray data](https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes) at NOAA NCEI
- [GOES real-time X-ray flux](https://services.swpc.noaa.gov/json/goes/primary/xrays-1-day.json) from NOAA SWPC, the feed behind the Live GOES view

## Roadmap

- [ ] **`download.py`: data download inside the pipeline.** Today the SoLEXS and HEL1OS zips are downloaded from PRADAN by hand. A planned `scripts/download.py` will read your PRADAN session cookie from a `PRADAN_COOKIE` environment variable, so the cookie never lands in a file. It will fetch only the light-curve, good-time-interval and housekeeping files (`lc`, `gti`, `hk`) that Solaris reads, instead of whole zips. That should cut the HEL1OS download from about 118 GB to roughly 20 GB, an estimate not yet measured on the full archive.

## License

[MIT](LICENSE) covers the code. It does not cover the mission data or catalogue values, including `data/reference/` and the values shown in `reports/`: those belong to ISRO and NOAA, under their own terms.
