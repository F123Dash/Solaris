# Solaris run, 7 December 2026

Aditya-L1 solar flare nowcasting and forecasting with Solaris (this repository).

Data: SoLEXS SDD2 soft X-rays at 1 s (Feb 2024 - Oct 2026) and HEL1OS CdTe/CZT hard X-rays binned to 10 s (Nov 2023 - Oct 2026), Level-1 from PRADAN. GOES-18 XRS and its flare list give the labels and the reference classes.

Splits (`config/model.yaml`, 48 h gap after each boundary): train 2024-07-01 → 2025-09-01, val 2025-09-03 → 2026-03-01, test 2026-03-03 → 2026-10-12. All fitting and tuning used train and val. The forecast test split was scored once (`reports/forecast/test_metrics.csv`). The catalogue and alert tables below score the same test split with the frozen pipeline, and nothing was refitted for them (`scripts/report.py`).

## 1. SXR detector and class map

Causal state machine on the 1-min SoLEXS rate (`detect/sxr.py`); a fresh rise during an open event splits it. Class from a quadratic fit of GOES flux on log peak rate below 14 000 c/s and a separate compressed branch above (Fig. 1). SDD2 does not clip; above ~X2 its response compresses.

| vs GOES-18 | train | val | test |
| --- | --- | --- | --- |
| Flares with SoLEXS coverage | 3 053 | 1 238 | 1 500 |
| M+ recall | 0.956 | 0.961 | 0.984 |
| C / B recall | 0.945 / 0.935 | 0.950 / 0.774 | 0.956 / 0.895 |
| Letter agreement (all / M+) | 0.977 / 0.959 | 0.954 / 0.967 | 0.927 / 0.943 |
| Trigger after GOES start (median) | 4 min | 4 min | 4 min |
| Unmatched events per observed day | 15.5 | 16.4 | 22.8 |

- The class target (≥ 95 % letter agreement) is met on train and val but missed on test (92.7 %). By class on test: B 0.73, C 0.99, M 0.95, X 0.83 (5 of 6). The B losses come from the flat bottom of the class map: there are few B flares to fit, and the background is high (79 % of train days have a GOES background ≥ C1).
- X flares keep the letter but not the number. The 2024-10-03 X8.8 flare reads X5.8 (compressed branch).
- Detection efficiency is 50 % at ~10 c/s injected peak excess (≈ C1) and 98 % at 100 c/s (Fig. 2).
- Unmatched detections are not established false alarms. GOES lists ~11 flares per observed day and misses many small events that SoLEXS sees.

![Fig. 1: class map](class_map.png)

![Fig. 2: injection efficiency](../sxr/figures/injection_efficiency.png)

## 2. HXR detector and master catalogue

Causal empirical-noise detector on HEL1OS 10 s bins (`detect/hxr_compensated_pulse.py`): L+M or M+H above 6 MAD-σ for 3 bins, plus a four-bin compact-pulse rule. HEL1OS counts are over-dispersed (MAD dispersion 2-40× Poisson), so a Poisson z-score is not used.

| Benchmark (HEL1OS L2 catalogue, 120 bright flares) | Result |
| --- | --- |
| Reference flares overlapped by a detection | 120/120 |
| Start within 600 s / within 20 s | 119/120 / 55/120 |
| CZT 40-150 keV fluence within 10 %, catalogue intervals (tests the data pipeline) | 115/120, median ratio 1.013 |
| Fluence within 10 %, detector's own boundaries (frozen HXR test, 20 flares) | 16/20 |
| Neupert lag, CZT 20-40 keV vs d(SoLEXS)/dt | median +10 s, correlation 0.87 |
| Total HXR candidates | 1 119 (team reports ~6 000; definitions differ, not a completeness estimate) |

- The master catalogue (`data/catalogue/master_catalogue.parquet`) joins 20 167 SXR sources and 1 119 HXR candidates into 20 378 rows, with every source linked.
- The five fluence outliers have no gaps, full live time, no change under ±10 s shifts, and none falls during SEP, so they are not data faults. The catalogue's background method could not be reproduced for them (§5).
- The HXR test split was scored once, in October 2026; the table above is the record of its scores.

Re-validation on train and val, 2026-12-07, with the current code and catalogue (`reports/hxr/validation/`, `reports/catalogue/`):

| | train | val |
| --- | --- | --- |
| HXR candidates | 495 | 217 |
| Reference flares associated (600 s) / onset within 20 s | 79/79 / 40 | 20/21 / 8 |
| Fluence within 10 %, catalogue intervals | 74/77 | 19/21 |
| SXR component, full 10 s coverage: M+ recall / class agreement | 0.939 / 0.979 | 0.911 / 0.956 |
| All master rows, union coverage: M+ recall / class agreement | 0.844 / 0.979 | 0.765 / 0.955 |

The HXR numbers equal October's. Class agreement rose from 0.835 (val, October) because October's SXR classes predate the 28 Oct class-map refit. The master-level M+ recall is lower than the SXR-only one because that cohort also scores flares covered only by HEL1OS, where SXR cannot detect them.

![Fig. 3: HXR detector recall per class](../hxr/figures/validation_recall.png)

![Fig. 4: master catalogue recall per class vs GOES](../catalogue/figures/recall_per_class.png)

## 3. Forecasting

21 causal features from SoLEXS (level, excess over the 24 h background, rises, maxima, hard/soft ratio) and HEL1OS (L/M/H/P levels), plus coverage, `compressed`, `sep_flag`, `cdte_epoch`. Labels: a GOES-18 flare of the class or above starts in (t, t+N]; times inside such a flare are masked. Models are fitted on train; calibration uses out-of-fold train predictions; thresholds come from train; hysteresis was tuned on val.

TSS / Brier skill score on the test split (climatology = 0 / 0):

| Target | Persistence | Logistic | LightGBM | LightGBM + hysteresis | TCN |
| --- | --- | --- | --- | --- | --- |
| C+ 10 min | 0.00 / −0.07 | 0.27 / 0.028 | 0.27 / 0.027 | 0.30 | 0.29 / 0.031 |
| C+ 30 min | 0.05 / −0.39 | 0.26 / 0.077 | 0.23 / 0.086 | 0.26 | 0.31 / 0.080 |
| C+ 60 min | 0.15 / −0.39 | 0.24 / 0.134 | 0.21 / 0.145 | 0.21 | 0.29 / 0.112 |
| M+ 10 min | 0.00 / −0.02 | 0.41 / 0.031 | 0.46 / 0.032 | 0.39 | 0.44 / 0.029 |
| M+ 30 min | 0.03 / −0.25 | 0.37 / 0.086 | 0.43 / 0.085 | 0.51 | 0.52 / 0.081 |
| M+ 60 min | 0.09 / −0.34 | 0.35 / 0.152 | 0.35 / 0.146 | 0.44 | 0.38 / 0.105 |

Every model beats persistence and climatology on TSS and Brier skill at every horizon. Test base rates: C+ 3.9 / 10.8 / 19.7 %, M+ 0.43 / 1.3 / 2.4 % at 10 / 30 / 60 min. Val numbers: `reports/forecast/metrics.csv`; reliability and TSS curves: `reports/forecast/figures/val_reliability_tss.png`.

![Fig. 5: test TSS by horizon, from the saved test_metrics.csv](../forecast/figures/test_tss_by_horizon.png)

Per-flare alerts on test (the hysteresis alerts the dashboard shows):

| Target | Flares | TPR | First alert before GOES start | Lead to peak, median (10-90 %) | False alarms / observed day | Alert on |
| --- | --- | --- | --- | --- | --- | --- |
| C+ 10 min | 1 137 | 0.86 | 0.77 | 17 min (10-26) | 16.3 | 38 % |
| C+ 30 min | 1 137 | 0.67 | 0.64 | 37 min (23-45) | 14.8 | 26 % |
| C+ 60 min | 1 137 | 0.51 | 0.50 | 67 min (39-74) | 7.3 | 16 % |
| M+ 10 min | 124 | 0.68 | 0.49 | 18.5 min (3-29) | 0.82 | 7 % |
| M+ 30 min | 124 | 0.92 | 0.69 | 38.5 min (4-51) | 0.87 | 15 % |
| M+ 60 min | 124 | 0.73 | 0.61 | 69 min (5-80) | 0.52 | 11 % |

- Skill is modest: Brier skill 0.03-0.15, TSS 0.2-0.5. Logistic regression is as good as LightGBM for C+; LightGBM is better for M+ at 10 and 30 min.
- The window bounds the lead times. A flare counts as caught when an alert is on between (start − N) and its peak, and on active days the alert is often already on, so the median lead is close to N plus the rise time. The gain over the 4-min nowcast trigger is likewise ~N + 3 min. The lead times say how often an alert is on early; they do not show a precursor detected N minutes ahead.
- The TCN (`scripts/forecast_tcn.py`, 63-min history, 5 dilated causal conv layers) was below LightGBM everywhere on val (C+ 30 min TSS 0.15 vs 0.17; M+ 60 min Brier skill −0.10), so it was not selected. Its single test score is higher on TSS (C+ 30 min 0.31, M+ 30 min 0.52) and similar on Brier skill. The val-to-test swing (M+ 30 min TSS 0.32 → 0.52) shows how much the scores move between six-month periods; differences below ~0.1 TSS are noise.
- C+ alerts give many false alarms (7-16 per day): at C level the Sun flares several times a day and the background is often near C1.

## 4. Dashboard replay

`streamlit run src/viz/app.py` replays a day minute by minute through the causal SXR detector and the forecast alert. The status lamp is lit while a flare is open, dimmer while the M+ 30 min alert is on, and off otherwise. After a HEL1OS trigger it gives the expected SXR-peak time (HXR start + 4.1 min, 1.2-12.3 min). Other views: Archive (the whole day with the master catalogue), Forecast (10/30/60 min probabilities for the day, plus the test scores), Live GOES (NOAA SWPC real-time flux; Aditya-L1 has no live feed) and Terms (glossary). "Day report" downloads the selected day as a PDF (`viz/figures.py`).

- 2024-10-03: red from 12:13 through the X8.8 flare, banner "X5.8 (compressed, ±17 %)"; trigger 5 min after the GOES start.
- 2024-09-14: SEP shading for 234 min; the X4.4 flare is still detected, 3 min after the GOES start.

## 5. SEP and other reproductions

- SEP intervals: the published algorithm, reimplemented on CZT 80-150 keV, recovers 13/13 catalogue intervals with no extra ones; our intervals end ~10 h early (median). This extends SEP flags into 2026.
- CdTe threshold change: 17 Sep 2025 ± 2 d, from the step in the L/GOES ratio; train is entirely before it.
- Temperature proxy (partial): the SoLEXS (5-12)/(2.8-5) keV ratio tracks the GOES short/long ratio, r = 0.82 (train) and 0.73 (val). This is not an isothermal fit.

## 6. Limitations

- No imaging: no flare locations or active-region information.
- Data are downlinked about daily, so "real time" is a replay of archived Level-1 data.
- SDD1 has no data; SDD2 compresses above ~X2, so X classes carry ±17 % (0.068 dex) uncertainty and large X flares are underestimated.
- HEL1OS 1 s rows are packetised (non-zero every 7-8 s); everything uses 10 s bins.
- The CdTe threshold changed in Sept 2025, so CdTe features mean different things before and after; the forecast uses `cdte_epoch` and CZT bands.
- The SoLEXS energy bands use an approximate channel-to-energy formula (the CALDB response needs a PRADAN login); no isothermal T/EM fit.
- Class agreement missed 95 % on test, mostly on B flares. HXR onsets are precise (≤ 20 s) for under half of the reference flares.
- Unmatched detections and false alarms are counted against GOES, which misses small flares, so they overstate the true false-alarm rate.
