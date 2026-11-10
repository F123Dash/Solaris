"""HEL1OS exploratory analysis on the train split: empirical noise model, Neupert lag, band ratios.

Writes reports/hxr_eda/{noise_by_epoch,neupert,band_ratios}.csv and summary.json.
Reads only processed data and the 120-flare HEL1OS catalogue; nothing from val or test.
"""

import json

import numpy as np
import pandas as pd

import config
from detect.hxr import MAD_NORMAL_SCALE

BANDS = ("L", "M", "H", "P")
LAGS_S = np.arange(-120, 121, 10)


def train_flares() -> pd.DataFrame:
    flares = pd.read_csv(
        config.path("reference") / "hel1os_hxr_flares.csv",
        parse_dates=["czt_start", "czt_end", "goes_start", "goes_peak", "goes_end"],
    )
    lo, hi = (t.tz_localize(None) for t in config.split_window("train"))
    return flares[(flares.goes_start >= lo) & (flares.goes_end < hi)]


def quiet_mask(index: pd.DatetimeIndex, flares: pd.DataFrame, sep: pd.DataFrame) -> np.ndarray:
    """True away from reference flares (-15 min, +30 min) and detected SEP intervals."""
    mask = np.ones(len(index), dtype=bool)
    for f in flares.itertuples():
        mask[index.slice_indexer(f.goes_start - pd.Timedelta("15min"), f.goes_end + pd.Timedelta("30min"))] = False
    for s in sep.itertuples():
        mask[index.slice_indexer(s.start, s.end)] = False
    return mask


def noise_by_epoch(hel: pd.DataFrame, quiet: np.ndarray, switch: pd.Timestamp) -> pd.DataFrame:
    """Robust dispersion = MAD-sigma^2 / median level of the residual about a causal 30 min median; Poisson gives 1.

    Plain variance/mean is dominated by the few unlisted flares outside the 120-flare catalogue, so it is not used.
    """
    rows = []
    for band in BANDS:
        counts = hel[band].where(hel.live_s == 10)
        baseline = counts.rolling("30min", closed="left", min_periods=120).median()
        residual = (counts - baseline)[quiet].dropna()
        level = baseline[quiet].reindex(residual.index)
        for epoch, part in residual.groupby(np.where(residual.index < switch, "before", "after")):
            mad_sigma = MAD_NORMAL_SCALE * float(np.median(np.abs(part - part.median())))
            level_now = float(level.loc[part.index].median())
            rows.append(
                {
                    "band": band,
                    "cdte_epoch": epoch,
                    "bins": len(part),
                    "median_counts_per_10s": level_now,
                    "dispersion": mad_sigma**2 / level_now if level_now > 0 else np.nan,
                    "mad_sigma": mad_sigma,
                    "poisson_sigma": float(np.sqrt(level_now)),
                }
            )
    return pd.DataFrame(rows)


def solexs_derivative(start: pd.Timestamp, end: pd.Timestamp) -> pd.Series | None:
    """Positive part of d(SoLEXS)/dt on a 10 s grid; None if the month file or data is missing."""
    path = config.path("processed") / "solexs_1s" / f"{start:%Y-%m}.parquet"
    if not path.exists():
        return None
    counts = pd.read_parquet(path, columns=["counts"]).counts[start:end]
    if counts.count() < 0.9 * len(counts) or counts.empty:
        return None
    smooth = counts.interpolate(limit=30).rolling(30, center=True, min_periods=10).mean()
    return smooth.diff().clip(lower=0).resample("10s").mean()


def neupert(hel: pd.DataFrame, flares: pd.DataFrame) -> pd.DataFrame:
    """Lag at which CZT 20-40 keV best matches d(SoLEXS)/dt; positive lag = SXR derivative follows HXR."""
    rows = []
    for f in flares.itertuples():
        lo, hi = f.czt_start - pd.Timedelta("5min"), f.goes_peak + pd.Timedelta("2min")
        deriv = solexs_derivative(lo, hi)
        hxr = hel.M[lo:hi].where(hel.live_s[lo:hi] == 10)
        if deriv is None or hxr.count() < 0.9 * len(hxr):
            continue
        scores = {
            lag: hxr.corr(deriv.shift(-lag // 10).reindex(hxr.index)) for lag in LAGS_S
        }  # shift(-k) puts deriv[t + k bins] against hxr[t]
        best = max(scores, key=lambda k: -np.inf if np.isnan(scores[k]) else scores[k])
        rows.append({"no": f.no, "goes_class": f.goes_class, "best_lag_s": int(best), "corr": scores[best]})
    return pd.DataFrame(rows)


def band_ratios(hel: pd.DataFrame, flares: pd.DataFrame) -> pd.DataFrame:
    """log10 L/M and M/H, 15-5 min before CZT start versus the CZT burst; uses sums so empty bins do not bias."""
    rows = []
    for f in flares.itertuples():
        before = hel[f.czt_start - pd.Timedelta("15min") : f.czt_start - pd.Timedelta("5min")]
        during = hel[f.czt_start : f.czt_end]
        row = {"no": f.no}
        for name, part in (("before", before), ("during", during)):
            total = part[list(BANDS)].sum()
            row[f"log_L_over_M_{name}"] = np.log10(total.L / total.M) if total.L > 0 and total.M > 0 else np.nan
            row[f"log_M_over_H_{name}"] = np.log10(total.M / total.H) if total.M > 0 and total.H > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    out = config.path("figures").parent / "hxr_eda"
    out.mkdir(parents=True, exist_ok=True)
    hel = pd.read_parquet(config.path("processed") / "hel1os_10s.parquet")
    lo, hi = (t.tz_localize(None) for t in config.split_window("train"))
    hel = hel[lo:hi]
    sep = pd.read_parquet(config.path("interim") / "sep_detected.parquet")
    flares = train_flares()
    switch = pd.Timestamp(config.load("bands")["hel1os"]["cdte_threshold_lowered"])
    noise = noise_by_epoch(hel, quiet_mask(hel.index, flares, sep), switch)
    lags, ratios = neupert(hel, flares), band_ratios(hel, flares)
    noise.to_csv(out / "noise_by_epoch.csv", index=False)
    lags.to_csv(out / "neupert.csv", index=False)
    ratios.to_csv(out / "band_ratios.csv", index=False)
    summary = {
        "train_reference_flares": len(flares),
        "czt_dispersion_median": float(noise[noise.band.isin(["M", "H", "P"])].dispersion.median()),
        "cdte_dispersion_median": float(noise[noise.band == "L"].dispersion.median()),
        "neupert_flares": len(lags),
        "neupert_lag_s": lags.best_lag_s.quantile([0.1, 0.5, 0.9]).tolist(),
        "neupert_corr_median": float(lags["corr"].median()),
        "ratio_shift_dex_median": {
            c: float((ratios[f"{c}_during"] - ratios[f"{c}_before"]).median()) for c in ("log_L_over_M", "log_M_over_H")
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(noise.round(2).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
