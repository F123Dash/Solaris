import numpy as np
import pandas as pd

from config import load
from detect.classify import estimate_class


def hysteresis(prob, on: float, off: float, k: int = 1) -> np.ndarray:
    """Alert state: switch on after k consecutive prob >= on, switch off when prob < off. NaN holds the state."""
    if off > on or k < 1:
        raise ValueError("need off <= on and k >= 1")
    state, run, out = False, 0, np.zeros(len(prob), dtype=bool)
    for i, p in enumerate(np.asarray(prob, dtype=float)):
        if state:
            state = not p < off
        else:
            run = run + 1 if p >= on else 0
            state = run >= k
            run = 0 if state else run
        out[i] = state
    return out


def banner(active, forecast_on: bool, prob: float, label: str = "M+ in 30 min") -> tuple[str, str]:
    """(level, text): red while a flare is open, amber while the forecast alert is on, otherwise green.

    `active` is the detector's open Event or None. Rates at or above the compression limit are read with the
    compressed class map and flagged, as in the catalogue.
    """
    if active is not None:
        compressed = active.peak_rate >= load("bands")["solexs"]["compressed_from_cps"] or "compressed" in active.flags
        cls, dex = estimate_class(active.peak_rate, compressed)
        return (
            "red",
            f"Flare in progress: {cls} ({'compressed, ' if compressed else ''}±{round((10**dex - 1) * 100)} %)",
        )
    if forecast_on:
        return "amber", f"Forecast alert: P({label}) = {prob:.2f}"
    return "green", "Quiet"


def alert_flares(alert: pd.Series, flares: pd.DataFrame, triggers: pd.Series, horizon: int) -> pd.DataFrame:
    """Per flare: caught, lead time to peak, and gain over the nowcast trigger (minutes)."""
    on = alert[alert]
    rows = []
    for f in flares.itertuples():
        window = on[f.start - pd.Timedelta(minutes=horizon) : f.peak]
        first = window.index[0] if len(window) else pd.NaT
        trigger = triggers.get(f.Index, pd.NaT)
        rows.append(
            {
                "goes_class": f.goes_class,
                "caught": len(window) > 0,
                "alert_before_start": len(window) > 0 and first < f.start,
                "lead_min": (f.peak - first) / pd.Timedelta("1min") if len(window) else np.nan,
                "gain_over_nowcast_min": (trigger - first) / pd.Timedelta("1min") if len(window) else np.nan,
            }
        )
    columns = ["goes_class", "caught", "alert_before_start", "lead_min", "gain_over_nowcast_min"]
    return pd.DataFrame(rows, index=flares.index, columns=columns)  # columns kept when no flare
