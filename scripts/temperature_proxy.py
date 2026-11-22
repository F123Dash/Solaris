"""S6 cheaper alternative: calibrate the SoLEXS hard/soft band ratio against the GOES XRS ratio (a temperature proxy).

No isothermal fit is made (that needs the SoLEXS CALDB response and Sherpa, see plan S6/S8). Fits on train SXR events
only, at the SoLEXS peak minute, then reports the same fit on val. Writes reports/temperature_proxy/summary.json.
"""

import json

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
    table, summary = peak_table(events, joint), {}
    for name in ("train", "val"):
        lo, hi = (t.tz_localize(None) for t in config.split_window(name))
        part = table[(table.peak >= lo) & (table.peak < hi)]
        if name == "train":
            slope, intercept = fit(part)
            summary["fit"] = {"goes_ratio = slope * solexs_ratio + intercept": [slope, intercept]}
        summary[name] = score(part, slope, intercept)
    out = config.ROOT / "reports/temperature_proxy"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), len(events), "events in catalogue")


if __name__ == "__main__":
    main()
