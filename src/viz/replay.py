import json
from dataclasses import asdict, fields

import pandas as pd

import config
from alerts import banner, hysteresis
from detect import Event
from detect.sxr import SxrDetector

WARMUP = pd.Timedelta("1D")  # the detector's 2 h background needs history before the first replayed minute
FORECAST_KEY = "M+_30min"
HXR_TO_SXR_PEAK = pd.to_timedelta([1.2, 4.1, 12.3], "min")  # plan §2c: GOES peak - HEL1OS start, 10/50/90 %


def replay(
    joint: pd.DataFrame, predictions: pd.DataFrame, params: dict, start, end
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream [start, end) one minute at a time into the causal SXR detector and the forecast alert.

    Returns (states, events). states has one row per minute: level (green/amber/red), text, sep (SEP interval),
    gap (no SoLEXS data), alert (forecast alert on).
    events are the detector's flares with the time they were first nowcast.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    frame = joint.loc[start - WARMUP : end - pd.Timedelta("1min")]
    prob = predictions["p_M"].reindex(frame.index)
    alert = hysteresis(prob.to_numpy(), **params[FORECAST_KEY])
    detector, events, rows = SxrDetector(), [], []
    for i, (t, row) in enumerate(zip(frame.index, frame.to_dict("records"), strict=True)):
        events += detector.update(t, row)
        if t >= start:
            level, text = banner(detector.active, alert[i], prob.iloc[i])
            rows.append(
                {
                    "time": t,
                    "level": level,
                    "text": text,
                    "sep": bool(row["sep_catalogue"] or row["sep_detected"]),
                    "gap": row["solexs_valid_s"] < 30,
                    "alert": bool(alert[i]),
                }
            )
    events += detector.flush()
    out = pd.DataFrame(
        [asdict(e) | {"flags": ";".join(sorted(e.flags))} for e in events], columns=[f.name for f in fields(Event)]
    )
    events = out[(out.end >= start) & (out.start < end)].reset_index(drop=True)
    return pd.DataFrame(rows).set_index("time"), events


def latency(events: pd.DataFrame, goes: pd.DataFrame) -> pd.DataFrame:
    """Nowcast trigger against the GOES start, minutes (positive = nowcast later). One GOES flare per event."""
    rows = []
    for e in events.itertuples():
        near = goes[(goes.start <= e.trigger_time) & (goes.end >= e.start - pd.Timedelta("10min"))]
        if len(near):
            g = near.loc[(near.peak - e.peak).abs().idxmin()]
            rows.append(
                {
                    "goes_class": g.goes_class,
                    "goes_start": g.start,
                    "trigger_time": e.trigger_time,
                    "lag_min": (e.trigger_time - g.start).total_seconds() / 60,
                }
            )
    return pd.DataFrame(rows, columns=["goes_class", "goes_start", "trigger_time", "lag_min"])


def hxr_countdown(hxr: pd.DataFrame, upto) -> tuple[pd.Timestamp, pd.DatetimeIndex] | None:
    """Latest HXR trigger seen by `upto` and its expected SXR-peak window (10/50/90 %), while that window is open."""
    seen = hxr[hxr.trigger_time <= upto]
    if seen.empty:
        return None
    last = seen.loc[seen.trigger_time.idxmax()]
    window = last.start + HXR_TO_SXR_PEAK
    return (last.trigger_time, window) if upto <= window[-1] else None


def load_inputs():
    """joint grid, forecast probabilities (30 min), alert parameters, GOES flares."""
    joint = pd.read_parquet(config.path("processed") / "joint_1min.parquet")
    predictions = pd.read_parquet(config.path("processed") / "predictions_30min.parquet")
    params = json.loads((config.ROOT / "reports/forecast/hysteresis.json").read_text())
    goes = pd.read_parquet(config.path("interim") / "goes_flares.parquet")
    return joint, predictions, params, goes


HORIZONS = (10, 30, 60)


def load_forecasts() -> pd.DataFrame:
    """p_C_10, p_M_10, ... for every horizon on one minute index, plus the split of each minute."""
    frames = [pd.read_parquet(config.path("processed") / f"predictions_{h}min.parquet") for h in HORIZONS]
    out = pd.concat([f[["p_C", "p_M"]].add_suffix(f"_{h}") for f, h in zip(frames, HORIZONS, strict=True)], axis=1)
    return out.assign(split=frames[1].split.reindex(out.index))


def load_hxr() -> pd.DataFrame:
    """HEL1OS events with naive-UTC times, like the joint grid."""
    hxr = pd.read_parquet(config.path("catalogue") / "hxr_events.parquet")
    return hxr.assign(**{c: hxr[c].dt.tz_convert(None) for c in ("start", "peak", "trigger_time")})


def load_master() -> pd.DataFrame | None:
    """Newest master catalogue: a run_* copy if one exists, else the promoted one."""
    for path in sorted(config.path("catalogue").glob("run_*/catalogue/master_catalogue.parquet"))[::-1] + [
        config.path("catalogue") / "master_catalogue.parquet"
    ]:
        if path.exists():
            return pd.read_parquet(path)
    return None


def fine_data(a: pd.Timestamp, b: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """SoLEXS 1 s and HEL1OS 10 s in [a, b), read straight from the processed stores."""
    window = [("time", ">=", a), ("time", "<", b)]
    paths = [config.path("processed") / "solexs_1s" / f"{m}.parquet" for m in pd.period_range(a, b, freq="M")]
    parts = [pd.read_parquet(p, filters=window) for p in paths if p.exists()]
    solexs = pd.concat(parts) if parts else pd.DataFrame(columns=["counts", "soft", "hard"])
    hel1os = pd.read_parquet(config.path("processed") / "hel1os_10s.parquet", filters=window)
    return solexs, hel1os
