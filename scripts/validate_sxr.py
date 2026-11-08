import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import load, path, split_window
from detect.sxr import detect
from evaluate.sxr import covered, match_goes

SPLITS = ("train", "val")
FIXTURES = ["2024-02-12", "2024-07-17", "2024-09-14", "2024-10-03"]
INJECT_RATES = np.concatenate([[0.0], 10 ** np.arange(0, 4.01, 0.25)])
CLASS_TICKS = {"B3": 3e-7, "C1": 1e-6, "M1": 1e-5, "X1": 1e-4}
QUIET_WINDOWS = 60


def load_events() -> pd.DataFrame:
    events = pd.read_parquet(path("catalogue") / "sxr_events.parquet")
    for column in ("start", "peak", "end", "trigger_time"):
        events[column] = events[column].dt.tz_convert(None)
    return events


def letter(goes_class: pd.Series) -> pd.Series:
    return goes_class.str[0]


def score_split(events, flares, valid, split) -> tuple[dict, pd.DataFrame]:
    start, end = (t.tz_localize(None) for t in split_window(split))
    flares = covered(flares[flares.start.between(start, end, inclusive="left")], valid)
    events = events[events.start.between(start, end, inclusive="left")].reset_index(drop=True)
    index = match_goes(events, flares)
    hit = flares[index >= 0].assign(event=index[index >= 0])
    matched = events.loc[hit.event].set_index(hit.index)
    minutes = pd.Timedelta("1min")
    hit = hit.assign(
        rate=matched.peak_rate,
        estimated=matched.goes_class_est,
        start_offset=(matched.start - hit.start) / minutes,
        peak_offset=(matched.peak - hit.peak) / minutes,
        latency=(matched.trigger_time - hit.start) / minutes,
    )
    agree = letter(hit.estimated) == letter(hit.goes_class)
    major = letter(hit.goes_class).isin(["M", "X"])
    observed_days = valid[start:end].sum() / 1440
    summary = {
        "split": split,
        "goes_flares_covered": len(flares),
        **{f"recall_{c}": (index[letter(flares.goes_class).eq(c).to_numpy()] >= 0).mean() for c in "BCMX"},
        "recall_Mplus": (index[letter(flares.goes_class).isin(["M", "X"]).to_numpy()] >= 0).mean(),
        "letter_agreement": agree.mean(),
        "letter_agreement_Mplus": agree[major].mean(),
        "start_offset_median_min": hit.start_offset.median(),
        "peak_offset_median_min": hit.peak_offset.median(),
        "latency_median_min": hit.latency.median(),
        "latency_median_Mplus_min": hit.latency[major].median(),
        "unmatched_events_per_day": (len(events) - hit.event.nunique()) / observed_days,
    }
    return summary, hit


def fit_class_map(train_hits: pd.DataFrame, compressed_from: float) -> tuple[np.ndarray, float]:
    normal = train_hits[train_hits.rate < compressed_from]
    x, y = np.log10(normal.rate), np.log10(normal.peak_flux)
    coefficients = np.polyfit(x, y, 2)
    return coefficients, float((y - np.polyval(coefficients, x)).std())


def rate_for_flux(log_flux: np.ndarray) -> np.ndarray:
    coefficients = load("detector")["sxr"]["class_map"]["normal"]["coefficients"]
    log_rate = np.linspace(-1, 4.2, 2000)
    return 10 ** np.interp(log_flux, np.polyval(coefficients, log_rate), log_rate)


def quiet_starts(joint, flares, valid, rng) -> list[pd.Timestamp]:
    start, end = (t.tz_localize(None) for t in split_window("train"))
    candidates = joint[start:end].index[::60]
    starts = []
    for t0 in rng.permutation(candidates):
        span = slice(t0, t0 + pd.Timedelta("239min"))
        nearby = flares.start.between(t0 - pd.Timedelta("60min"), t0 + pd.Timedelta("240min")).any()
        if valid[span].all() and len(valid[span]) == 240 and not nearby:
            starts.append(t0)
        if len(starts) == QUIET_WINDOWS:
            break
    return starts


def injection_efficiency(joint, starts) -> pd.DataFrame:
    minutes = np.arange(240)
    rise, decay, onset = 8, 8.0, 120
    shape = np.where(
        minutes < onset,
        0,
        np.where(minutes <= onset + rise, (minutes - onset) / rise, np.exp(-(minutes - onset - rise) / decay)),
    )
    rows = []
    for amplitude in INJECT_RATES:
        found = 0
        for t0 in starts:
            frame = joint.loc[t0 : t0 + pd.Timedelta("239min")].copy()
            frame["solexs_counts"] = frame.solexs_counts.to_numpy() + amplitude * shape
            events = detect(frame)
            injected = t0 + pd.Timedelta(minutes=onset)
            found += events.start.between(injected - pd.Timedelta("10min"), injected + pd.Timedelta(minutes=rise)).any()
        rows.append({"excess_rate": amplitude, "efficiency": found / len(starts)})
    return pd.DataFrame(rows)


def plot_efficiency(curve: pd.DataFrame, out) -> None:
    chance, curve = curve.efficiency.iloc[0], curve.iloc[1:]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogx(curve.excess_rate, curve.efficiency, marker="o")
    ax.axhline(chance, color="grey", ls=":", label=f"chance trigger near onset ({chance:.0%})")
    ax.set_xlabel("injected peak excess (SoLEXS c/s)")
    ax.set_ylabel("detection efficiency")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    top = ax.secondary_xaxis("top")
    top.set_xticks(rate_for_flux(np.log10(list(CLASS_TICKS.values()))), list(CLASS_TICKS))
    top.set_xlabel("GOES class with that total peak rate")
    fig.tight_layout()
    fig.savefig(out / "injection_efficiency.png", dpi=110)
    plt.close(fig)


def main() -> None:
    cfg = load("detector")["sxr"]
    reports, figures = path("figures").parent / "sxr_validation", path("figures") / "sxr_validation"
    reports.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    events = load_events()
    flares = pd.read_parquet(path("interim") / "goes_flares.parquet")
    joint = pd.read_parquet(
        path("processed") / "joint_1min.parquet",
        columns=["solexs_counts", "solexs_valid_s", "solexs_compressed", "goes_xrsb"],
    )
    valid = (joint.solexs_valid_s >= cfg["min_valid_s"]).astype(float)

    scored = {split: score_split(events, flares, valid, split) for split in SPLITS}
    summary = pd.DataFrame([s for s, _ in scored.values()])
    summary.to_csv(reports / "summary.csv", index=False)
    print(summary.round(3).T.to_string(header=False))

    compressed_from = load("bands")["solexs"]["compressed_from_cps"]
    coefficients, scatter = fit_class_map(scored["train"][1], compressed_from)
    print(f"class map fit on train: coefficients {np.round(coefficients, 4).tolist()}, scatter {scatter:.3f} dex")
    if not np.allclose(coefficients, cfg["class_map"]["normal"]["coefficients"], atol=1e-3):
        raise SystemExit("config/detector.yaml sxr.class_map.normal is stale: copy the coefficients above into it")

    for day in FIXTURES:
        biggest = flares[flares.start.dt.strftime("%Y-%m-%d") == day].nlargest(1, "peak_flux")
        index = match_goes(events, biggest)[0]
        estimate = events.goes_class_est.iloc[index] if index >= 0 else "missed"
        status = "ok" if estimate[0] == biggest.goes_class.iloc[0][0] else "WRONG"
        print(f"known event {day}: GOES {biggest.goes_class.iloc[0]}, SXR {estimate} [{status}]")

    daily = joint.resample("1D").agg({"solexs_counts": "median", "goes_xrsb": lambda s: s.quantile(0.1)}).dropna()
    low = daily[daily.solexs_counts < 5]
    print(
        f"open item 5: {len(low)} days with SoLEXS median < 5 c/s; their GOES background median "
        f"{low.goes_xrsb.median():.1e} W/m² (max {low.goes_xrsb.max():.1e}) vs {daily.goes_xrsb.median():.1e} overall"
    )

    starts = quiet_starts(joint, flares, valid, np.random.default_rng(0))
    curve = injection_efficiency(joint, starts)
    curve.to_csv(reports / "injection_efficiency.csv", index=False)
    plot_efficiency(curve, figures)
    print(curve.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
