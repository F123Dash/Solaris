"""The HXR EDA must recover known noise and lag from synthetic data."""

import numpy as np
import pandas as pd

from config import script

eda = script("eda_hxr.py")


def test_poisson_counts_give_dispersion_near_one():
    rng = np.random.default_rng(1)
    index = pd.date_range("2024-08-01", periods=6000, freq="10s")
    hel = pd.DataFrame({b: rng.poisson(400, len(index)).astype(float) for b in eda.BANDS}, index=index)
    hel["live_s"] = 10.0
    noise = eda.noise_by_epoch(hel, np.ones(len(index), bool), pd.Timestamp("2025-09-17"))
    assert (noise.dispersion.between(0.8, 1.2)).all()


def test_neupert_lag_is_recovered(monkeypatch):
    index = pd.date_range("2024-08-01 00:00", periods=360, freq="10s")
    burst = np.exp(-0.5 * ((np.arange(360) - 150) / 6) ** 2)
    hel = pd.DataFrame({"M": 100 + 500 * burst, "live_s": 10.0}, index=index)
    # SXR derivative that follows the HXR burst by 30 s (3 bins)
    deriv = pd.Series(np.roll(burst, 3), index=index)
    monkeypatch.setattr(eda, "solexs_derivative", lambda a, b: deriv)
    flares = pd.DataFrame(
        {
            "no": [1],
            "goes_class": ["M1.0"],
            "czt_start": [index[145]],
            "goes_peak": [index[170]],
        }
    )
    assert eda.neupert(hel, flares).best_lag_s.tolist() == [30]
