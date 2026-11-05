import numpy as np
import pandas as pd

from clean import sep
from clean.intervals import merge_close, runs, to_mask
from data_io.hel1os import band_of
from data_io.solexs import channel_energy_keV, remove_glitches

BANDS = {"L": [["cdte", 5, 20]], "H": [["czt", 40, 60], ["czt", 60, 80]]}


def test_channel_energy_matches_manual_fit_range():
    energy = channel_energy_keV()
    assert abs(energy[58] - 2.8) < 0.05 and abs(energy[209] - 12.0) < 0.1


def test_remove_glitches_keeps_flares_drops_spikes_and_islands():
    counts = np.full(600, 100.0)
    counts[200:260] = np.linspace(100, 5000, 60)
    counts[400] = 1e6
    counts[550] = 3000
    counts[430:470], counts[471:510] = np.nan, np.nan
    clean = remove_glitches(counts, max_cps=60000)
    assert np.isfinite(clean[200:260]).all()
    assert np.isnan(clean[[400, 470, 550]]).all()


def test_band_of_maps_extension_names():
    assert band_of("CDTE2_LC_BAND_5.00KEV_TO_20.00KEV", BANDS) == "L"
    assert band_of("CZT1_LC_BAND_60.00KEV_TO_80.00KEV", BANDS) == "H"
    assert band_of("CZT1_LC_BAND_18.00KEV_TO_160.00KEV", BANDS) is None


def test_runs_merge_and_mask_roundtrip():
    index = pd.date_range("2025-01-01", periods=10, freq="1h")
    mask = pd.Series([0, 1, 1, 0, 1, 0, 0, 0, 1, 1], index=index, dtype=bool)
    merged = merge_close(runs(mask), pd.Timedelta("2h"))
    assert len(merged) == 2
    assert to_mask(merged, index).tolist() == [False, True, True, True, True, False, False, False, True, True]


def test_sep_detect_finds_slow_particle_rise_not_flare():
    index = pd.date_range("2025-01-01", periods=60 * 1440, freq="1min")
    rng = np.random.default_rng(0)
    rate = pd.Series(10 + rng.normal(0, 0.5, len(index)), index=index)
    rate.iloc[5 * 1440 : 8 * 1440] += 15
    rate.iloc[40 * 1440 : 40 * 1440 + 20] += 500
    flare = pd.DataFrame({"start": [index[40 * 1440]], "end": [index[40 * 1440 + 20]], "peak_flux": [1e-4]})
    found = sep.detect(rate, flare)
    assert len(found) == 1
    assert abs(found.start[0] - index[5 * 1440]) < pd.Timedelta("6h")
