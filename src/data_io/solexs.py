import numpy as np
import pandas as pd

from data_io.zipfits import open_member

N_CHANNELS = 340
FINE_CHANNELS = 168
FINE_KEV, COARSE_KEV = 0.0476, 0.0952


def channel_energy_keV() -> np.ndarray:
    ch = np.arange(N_CHANNELS)
    return np.where(ch < FINE_CHANNELS, FINE_KEV * ch, FINE_KEV * FINE_CHANNELS + COARSE_KEV * (ch - FINE_CHANNELS))


def remove_glitches(counts: np.ndarray, max_cps: float) -> np.ndarray:
    counts = pd.Series(np.where(counts > max_cps, np.nan, counts))
    neighbours = counts.rolling(11, center=True, min_periods=3).median()
    spike = counts > 3 * neighbours + 10 * np.sqrt(neighbours + 1)
    isolated = counts.notna().astype(int).rolling(61, center=True, min_periods=1).sum() < 5
    return counts.mask(spike | isolated).to_numpy()


def read_day(zip_path: str, lc_member: str, pi_member: str, bands_keV: dict, max_cps: float) -> pd.DataFrame:
    with open_member(zip_path, lc_member) as h:
        time, counts = h[1].data["TIME"], h[1].data["COUNTS"].astype("float64")
    with open_member(zip_path, pi_member) as h:
        spectra = h[1].data["COUNTS"]
    energy = channel_energy_keV()
    day = pd.DataFrame({"counts": remove_glitches(counts, max_cps)}, index=pd.to_datetime(time, unit="s"))
    valid_spectrum = np.isfinite(spectra).all(axis=1)
    for name, (lo, hi) in bands_keV.items():
        band = spectra[:, (energy >= lo) & (energy < hi)].sum(axis=1)
        day[name] = np.where(valid_spectrum, band, np.nan)
    day.index.name = "time"
    return day.astype("float32")
