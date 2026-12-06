import sys

import numpy as np
import pandas as pd

import config
from data_io.goes import class_to_flux
from evaluate import reference
from viz.qc_plots import day_plot

FIXTURE_DAYS = ["2024-02-12", "2024-07-17", "2024-09-14", "2024-10-03", "2025-07-29", "2025-11-11"]


def main(days: list[str]) -> None:
    processed, interim, ref = config.path("processed"), config.path("interim"), config.path("reference")
    joint = pd.read_parquet(processed / "joint_1min.parquet")
    hel1os_10s = pd.read_parquet(processed / "hel1os_10s.parquet")
    times = ["czt_start", "czt_end", "cdte_start", "cdte_end", "goes_start", "goes_peak", "goes_end"]
    hxr = pd.read_csv(ref / "hel1os_hxr_flares.csv", parse_dates=times)
    sep_catalogue = pd.read_csv(ref / "hel1os_sep_intervals.csv", parse_dates=["start", "end"])

    fluence = reference.hel1os_fluence_ratios(hel1os_10s, hxr, config.load("bands")["hel1os"]["area_cm2"])
    for band in ("czt", "cdte"):
        ratio = fluence[f"{band}_ratio"]
        print(f"{band} fluence ratio median {ratio.median():.3f}, within 10%: {((ratio - 1).abs() <= 0.1).mean():.1%}")

    sep = reference.sep_recovery(pd.read_parquet(interim / "sep_detected.parquet"), sep_catalogue)
    print(
        f"SEP recovered {sep.found.sum()}/{len(sep)}, extra {sep.extra_detections.iloc[0]}, "
        f"start offset median {sep.start_offset_h.median():+.1f} h, "
        f"end offset median {sep.end_offset_h.median():+.1f} h"
    )

    peaks = reference.solexs_peaks(joint, hxr)
    log_rate, log_flux = np.log10(peaks.solexs_peak), np.log10(class_to_flux(peaks.goes_class))
    below = peaks.solexs_peak < config.load("bands")["solexs"]["compressed_from_cps"]
    slope, intercept = np.polyfit(log_rate[below], log_flux[below], 1)
    scatter = (log_flux[below] - (intercept + slope * log_rate[below])).std()
    print(
        f"SoLEXS 1-min peak vs GOES ({below.sum()} flares): "
        f"logF = {intercept:.3f} + {slope:.3f} logR, scatter {scatter:.3f} dex"
    )

    figures = config.path("reports") / "data/figures/qc"
    figures.mkdir(parents=True, exist_ok=True)
    for day in days:
        day_plot(joint, day, figures / f"{day}.png")
    print(f"QC plots: {', '.join(days)}")


if __name__ == "__main__":
    main(sys.argv[1:] or FIXTURE_DAYS)
