"""Final report tables and the class map on the test split (scored once, nothing is fitted here).

Writes reports/final/{catalogue_test,alerts_test,lead_times_test}.csv and class_map.png."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from alerts import alert_flares, hysteresis
from data_io.goes import CLASS_SCALE

sxr = config.script("validate_sxr.py")
OUT = config.ROOT / "reports/final"


def false_alarms(alert: pd.Series, starts: np.ndarray, horizon: int) -> int:
    onsets = alert.index[alert.to_numpy() & ~np.r_[False, alert.to_numpy()[:-1]]].to_numpy()
    following = np.searchsorted(starts, onsets, "left")
    nxt = np.where(following < len(starts), starts[np.minimum(following, len(starts) - 1)], np.datetime64("NaT"))
    within = (nxt - onsets) <= np.timedelta64(horizon, "m")
    return int((~within).sum())


def class_map_plot(hits: pd.DataFrame, path) -> None:
    cfg = config.load("detector")["sxr"]["class_map"]
    limit = config.load("bands")["solexs"]["compressed_from_cps"]
    rate = np.logspace(0, np.log10(3e4), 300)
    fit = np.where(
        rate < limit,
        np.polyval(cfg["normal"]["coefficients"], np.log10(rate)),
        np.polyval(cfg["compressed"]["coefficients"], np.log10(rate)),
    )
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.loglog(hits.rate, hits.peak_flux, ".", ms=3, alpha=0.4, label="train + val GOES-18 flares")
    ax.loglog(rate, 10**fit, "k-", lw=1.5, label="class map (normal / compressed)")
    ax.axvline(limit, color="grey", ls=":", label="compression limit")
    for letter in "BCMX":
        ax.axhline(CLASS_SCALE[letter], color="grey", lw=0.5)
        ax.text(1.1, CLASS_SCALE[letter] * 1.1, letter, color="grey")
    ax.set(xlabel="SoLEXS SDD2 peak rate (c/s)", ylabel="GOES 1-8 Å peak flux (W/m²)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    events = sxr.load_events()
    flares = pd.read_parquet(config.path("interim") / "goes_flares.parquet")
    flares = flares[flares.satellite == "g18"]
    joint = pd.read_parquet(config.path("processed") / "joint_1min.parquet", columns=["solexs_valid_s"])
    valid = (joint.solexs_valid_s >= config.load("detector")["sxr"]["min_valid_s"]).astype(float)

    summary, hits = sxr.score_split(events, flares, valid, "test")
    letters = hits.goes_class.str[0]
    catalogue = pd.DataFrame([summary]).assign(
        **{f"letter_agreement_{c}": (hits.estimated.str[0] == letters)[letters == c].mean() for c in "BCMX"}
    )
    catalogue.to_csv(OUT / "catalogue_test.csv", index=False)
    print(catalogue.round(3).T.to_string(header=False))

    lo, hi = (t.tz_localize(None) for t in config.split_window("test"))
    test_flares = sxr.covered(flares[(flares.start >= lo) & (flares.start < hi)], valid)
    triggers = hits.start + pd.to_timedelta(hits.latency, "min")  # nowcast trigger per matched GOES flare
    params = json.loads((config.ROOT / "reports/forecast/hysteresis.json").read_text())
    observed_days = valid[lo:hi].sum() / 1440
    grid = pd.date_range(lo, hi, freq="1min", inclusive="left")
    alert_rows, per_flare = [], []
    for horizon in config.load("model")["labels"]["horizons_min"]:
        prob = pd.read_parquet(config.path("processed") / f"predictions_{horizon}min.parquet")
        for letter in config.load("model")["labels"]["target_classes"]:
            p = params[f"{letter}+_{horizon}min"]
            alert = pd.Series(hysteresis(prob[f"p_{letter}"].reindex(grid).to_numpy(), **p), index=grid)
            target = test_flares[test_flares.peak_flux >= CLASS_SCALE[letter]]
            caught = alert_flares(alert, target, triggers, horizon)
            starts = np.sort(flares[flares.peak_flux >= CLASS_SCALE[letter]].start.to_numpy())
            alert_rows.append(
                {
                    "class": f"{letter}+",
                    "horizon_min": horizon,
                    **p,
                    "flares": len(target),
                    "tpr": caught.caught.mean(),
                    "alert_before_start": caught.alert_before_start.mean(),
                    "lead_median_min": caught.lead_min.median(),
                    "lead_p10_min": caught.lead_min.quantile(0.1),
                    "lead_p90_min": caught.lead_min.quantile(0.9),
                    "gain_over_nowcast_median_min": caught.gain_over_nowcast_min.median(),
                    "false_alarms_per_day": false_alarms(alert, starts, horizon) / observed_days,
                    "alert_time_fraction": alert[valid[lo:hi].reindex(grid).fillna(0).astype(bool)].mean(),
                }
            )
            per_flare.append(caught.assign(target=f"{letter}+", horizon_min=horizon, letter=caught.goes_class.str[0]))
    alerts = pd.DataFrame(alert_rows)
    alerts.to_csv(OUT / "alerts_test.csv", index=False)
    leads = pd.concat(per_flare)
    by_class = (
        leads.groupby(["target", "horizon_min", "letter"])
        .agg(flares=("caught", "size"), tpr=("caught", "mean"), lead_median_min=("lead_min", "median"))
        .reset_index()
    )
    by_class.to_csv(OUT / "lead_times_test.csv", index=False)
    print(alerts.round(3).to_string(index=False))
    print(by_class.round(2).to_string(index=False))

    dev = pd.concat([sxr.score_split(events, flares, valid, s)[1] for s in ("train", "val")])
    class_map_plot(dev, OUT / "class_map.png")


if __name__ == "__main__":
    main()
