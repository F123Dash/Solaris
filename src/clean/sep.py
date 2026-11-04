import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from clean.intervals import merge_close, runs


def mask_flares(rate: pd.Series, flares: pd.DataFrame, min_flux: float = 1.1e-6) -> pd.Series:
    rate = rate.copy()
    for flare in flares[flares.peak_flux > min_flux].itertuples():
        rate[flare.start - pd.Timedelta("1min") : flare.end] = np.nan
    return rate


def quiet_background(
    smooth: pd.Series, measured: pd.Series, exclusion: str = "150min", n_sigma: float = 3.0
) -> tuple[float, float]:
    window = int(pd.Timedelta(exclusion) / pd.Timedelta("1min")) | 1
    quiet = measured.copy()
    for _ in range(50):
        mean, std = smooth[quiet].mean(), smooth[quiet].std()
        triggered = (smooth > mean + n_sigma * std).astype(int).rolling(window, center=True, min_periods=1).max() > 0
        if (quiet == measured & ~triggered).all():
            break
        quiet = measured & ~triggered
    return mean, std


def detect(
    rate_1min: pd.Series,
    flares: pd.DataFrame,
    window: int = 421,
    n_sigma: float = 3.0,
    min_duration: str = "5h",
    merge_gap: str = "4h",
    max_no_data: float = 1 / 3,
) -> pd.DataFrame:
    rate_1min = rate_1min.loc[rate_1min.first_valid_index() : rate_1min.last_valid_index()]
    no_data = rate_1min.isna()
    rate = mask_flares(rate_1min, flares)
    smooth = pd.Series(savgol_filter(rate.interpolate(limit_direction="both"), window, 3), index=rate.index)
    mean, std = quiet_background(smooth, rate.notna(), n_sigma=n_sigma)
    found = merge_close(runs(smooth > mean + n_sigma * std), pd.Timedelta(merge_gap))
    found = found[found.end - found.start >= pd.Timedelta(min_duration)]
    found["no_data_frac"] = [no_data[s:e].mean() for s, e in zip(found.start, found.end, strict=True)]
    return found[found.no_data_frac <= max_no_data].reset_index(drop=True)
