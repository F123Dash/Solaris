import numpy as np
import pandas as pd

from data_io.goes import CLASS_SCALE


def make_labels(times: pd.DatetimeIndex, flares: pd.DataFrame, horizon_min: int, min_class: str):
    """Return (y, usable, persistence) for each time.

    y: a flare of min_class or above starts in (t, t + horizon]. usable: no such flare is in progress at t, found with
    a running maximum of the end times, so a long flare still masks times after a short one that started later (C11).
    persistence: such a flare started in (t - horizon, t].
    """
    f = flares[flares.peak_flux >= CLASS_SCALE[min_class]].sort_values("start")
    starts, ends = f.start.to_numpy("datetime64[ns]"), np.maximum.accumulate(f.end.to_numpy("datetime64[ns]"))
    t, h = times.to_numpy("datetime64[ns]"), np.timedelta64(horizon_min, "m")
    began = np.searchsorted(starts, t, "right")
    y = np.searchsorted(starts, t + h, "right") > began
    persistence = began > np.searchsorted(starts, t - h, "right")
    in_progress = (began > 0) & (ends[np.maximum(began - 1, 0)] > t)
    return y, ~in_progress, persistence
