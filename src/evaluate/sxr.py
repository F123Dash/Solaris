import numpy as np
import pandas as pd


def covered(flares: pd.DataFrame, valid: pd.Series, min_fraction: float = 0.9) -> pd.DataFrame:
    keep = [valid[f.start - pd.Timedelta("15min") : f.end].mean() >= min_fraction for f in flares.itertuples()]
    return flares[keep]


def match_goes(events: pd.DataFrame, flares: pd.DataFrame) -> np.ndarray:
    """Index into events of the brightest event starting in [GOES start - 10 min, GOES peak], or -1."""
    start, end, peak_rate = events.start.to_numpy(), events.end.to_numpy(), events.peak_rate.to_numpy()
    matches = []
    for f in flares.itertuples():
        candidates = np.flatnonzero(
            (start >= np.datetime64(f.start - pd.Timedelta("10min")))
            & (start <= np.datetime64(f.peak))
            & (end >= np.datetime64(f.start))
        )
        matches.append(candidates[np.argmax(peak_rate[candidates])] if len(candidates) else -1)
    return np.array(matches, dtype=int)
