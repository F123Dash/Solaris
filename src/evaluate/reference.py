import numpy as np
import pandas as pd

BIN_HALF = pd.Timedelta("5s")


def hel1os_fluence_ratios(hel1os_10s: pd.DataFrame, catalogue: pd.DataFrame, area_cm2: dict) -> pd.DataFrame:
    rows = []
    for flare in catalogue.itertuples():
        czt = hel1os_10s.loc[flare.czt_start - BIN_HALF : flare.czt_end + BIN_HALF - pd.Timedelta("1s"), ["H", "P"]]
        before = hel1os_10s.loc[
            flare.czt_start - pd.Timedelta("15min") : flare.czt_start - pd.Timedelta("5min"), ["H", "P"]
        ]
        czt_net = czt.sum(axis=1).sum() - before.sum(axis=1).median() * len(czt)
        cdte = hel1os_10s.loc[flare.cdte_start - BIN_HALF : flare.cdte_end + BIN_HALF - pd.Timedelta("1s"), "L"].sum()
        rows.append(
            {
                "no": flare.no,
                "czt_ratio": czt_net / (2 * area_cm2["czt"]) / flare.czt_fluence_cts_cm2,
                "cdte_ratio": cdte / (2 * area_cm2["cdte"]) / flare.cdte_fluence_cts_cm2,
            }
        )
    return pd.DataFrame(rows)


def sep_recovery(detected: pd.DataFrame, catalogue: pd.DataFrame) -> pd.DataFrame:
    period = detected[(detected.end >= catalogue.start.min()) & (detected.start <= catalogue.end.max())]
    rows = []
    for event in catalogue.itertuples():
        overlap = period[(period.start <= event.end) & (period.end >= event.start)]
        found = not overlap.empty
        rows.append(
            {
                "event": event.event,
                "found": found,
                "start_offset_h": (overlap.start.min() - event.start) / pd.Timedelta("1h") if found else np.nan,
                "end_offset_h": (overlap.end.max() - event.end) / pd.Timedelta("1h") if found else np.nan,
            }
        )
    extra = sum(not ((catalogue.start <= d.end) & (catalogue.end >= d.start)).any() for d in period.itertuples())
    return pd.DataFrame(rows).assign(extra_detections=extra)


def solexs_peaks(joint: pd.DataFrame, catalogue: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for flare in catalogue.itertuples():
        window = joint.loc[flare.goes_start - pd.Timedelta("10min") : flare.goes_end, "solexs_counts"]
        if window.count() >= 5:
            rows.append({"no": flare.no, "goes_class": flare.goes_class, "solexs_peak": window.max()})
    return pd.DataFrame(rows)
