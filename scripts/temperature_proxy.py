"""S6 cheaper alternative: calibrate the SoLEXS hard/soft band ratio against the GOES XRS ratio (a temperature proxy).

No isothermal fit is made (that needs the SoLEXS CALDB response and Sherpa, see plan S6/S8). Fits on train SXR events
only, at the SoLEXS peak minute, then reports the same fit on val. Writes reports/temperature/summary.json and figures/.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

MIN_GOES_FLUX = 1e-6  # C class and above: below it the GOES short channel is mostly background


def peak_table(events: pd.DataFrame, joint: pd.DataFrame) -> pd.DataFrame:
    """One row per event: log10 SoLEXS hard/soft and log10 GOES short/long over the 3 minutes around the SXR peak."""
    soft, hard = (joint[f"solexs_{b}"].rolling(3, center=True, min_periods=2).mean() for b in ("soft", "hard"))
    goes = (joint.goes_xrsa / joint.goes_xrsb).rolling(3, center=True, min_periods=2).mean()
    peak = events.peak.dt.tz_localize(None)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.log10(hard.reindex(peak).to_numpy() / soft.reindex(peak).to_numpy())
    out = pd.DataFrame(
        {
            "peak": peak.to_numpy(),
            "solexs_ratio": ratio,
            "goes_ratio": np.log10(goes.reindex(peak).to_numpy()),
            "goes_flux": joint.goes_xrsb.reindex(peak).to_numpy(),
        }
    )
    return out[(out.goes_flux >= MIN_GOES_FLUX)].replace([np.inf, -np.inf], np.nan).dropna()


def fit(table: pd.DataFrame) -> tuple[float, float]:
    slope, intercept = np.polyfit(table.solexs_ratio, table.goes_ratio, 1)
    return float(slope), float(intercept)


def score(table: pd.DataFrame, slope: float, intercept: float) -> dict:
    residual = table.goes_ratio - (slope * table.solexs_ratio + intercept)
    return {
        "events": len(table),
        "pearson_r": float(table.solexs_ratio.corr(table.goes_ratio)),
        "rms_dex": float(np.sqrt((residual**2).mean())),
        "goes_ratio_std_dex": float(table.goes_ratio.std()),
    }


def main() -> None:
    joint = pd.read_parquet(
        config.path("processed") / "joint_1min.parquet",
        columns=["solexs_soft", "solexs_hard", "goes_xrsa", "goes_xrsb"],
    )
    events = pd.read_parquet(config.path("catalogue") / "sxr_events.parquet")
    table, summary, parts = peak_table(events, joint), {}, {}
    for name in ("train", "val"):
        lo, hi = (t.tz_localize(None) for t in config.split_window(name))
        part = parts[name] = table[(table.peak >= lo) & (table.peak < hi)]
        if name == "train":
            slope, intercept = fit(part)
            summary["fit"] = {"goes_ratio = slope * solexs_ratio + intercept": [slope, intercept]}
        summary[name] = score(part, slope, intercept)
    out = config.path("reports") / "temperature"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)
    for ax, (name, part) in zip(axes, parts.items(), strict=True):
        ax.scatter(part.solexs_ratio, part.goes_ratio, s=4, alpha=0.3)
        x = np.linspace(part.solexs_ratio.min(), part.solexs_ratio.max(), 2)
        ax.plot(x, slope * x + intercept, color="C3", label="fit on train")
        ax.set(title=f"{name}: r = {summary[name]['pearson_r']:.2f}, rms = {summary[name]['rms_dex']:.2f} dex",
               xlabel="log10 SoLEXS hard/soft")
    axes[0].set_ylabel("log10 GOES short/long")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "figures/proxy_fit.png", dpi=110)
    plt.close(fig)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), len(events), "events in catalogue")


if __name__ == "__main__":
    main()
