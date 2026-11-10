import numpy as np
import pandas as pd
import pytest

from clean.background import RunningBackground
from detect.classify import estimate_class
from detect.sxr import detect
from evaluate.sxr import match_goes


def flare(minutes: np.ndarray, start: int, peak: int, amplitude: float) -> np.ndarray:
    rise = amplitude * (minutes - start) / (peak - start)
    decay = amplitude * np.exp(-(minutes - peak) / 8)
    return np.where(minutes < start, 0, np.where(minutes <= peak, rise, decay))


def frame(rate: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {"solexs_counts": rate, "solexs_valid_s": np.where(np.isnan(rate), 0, 60), "solexs_compressed": False},
        index=pd.date_range("2025-01-01", periods=len(rate), freq="1min"),
    )


def test_single_flare_found_at_peak():
    m = np.arange(240)
    events = detect(frame(20 + flare(m, 60, 70, 500)))
    assert len(events) == 1
    e = events.iloc[0]
    assert abs((e.start - pd.Timestamp("2025-01-01 01:00")).total_seconds()) <= 120
    assert e.peak == pd.Timestamp("2025-01-01 01:10")
    assert e.trigger_time <= pd.Timestamp("2025-01-01 01:05")


def test_flare_on_decay_is_split():
    m = np.arange(300)
    events = detect(frame(20 + flare(m, 60, 70, 500) + flare(m, 74, 84, 1500)))
    assert len(events) == 2
    assert events.iloc[0].peak < events.iloc[0].end <= events.iloc[1].start < events.iloc[1].peak
    assert "overlap" in events.iloc[1]["flags"]


def test_event_still_open_at_end_of_data_is_closed_and_flagged():
    m = np.arange(73)
    events = detect(frame(20 + flare(m, 60, 70, 500)))
    assert len(events) == 1
    assert "truncated" in events.iloc[0]["flags"]
    assert events.iloc[0].end == pd.Timestamp("2025-01-01 01:12")


def test_decay_cut_by_long_gap_ends_at_last_valid_minute():
    m = np.arange(300)
    rate = 20 + flare(m, 60, 70, 500)
    rate[75:] = np.nan
    events = detect(frame(rate))
    assert len(events) == 1
    assert events.iloc[0].end == pd.Timestamp("2025-01-01 01:14")
    assert events.iloc[0]["flags"] == "gap;timeout"


def test_flags_are_semicolon_joined_so_the_catalogue_can_read_each_one():
    from detect.merge import assemble_catalogue

    m = np.arange(300)
    data = frame(20 + flare(m, 60, 70, 500) + flare(m, 74, 84, 1500))
    data["solexs_compressed"] = data.solexs_counts > 1000
    events = detect(data)
    second = events.iloc[1]["flags"]
    assert ";" in second and "," not in second
    sxr = events.assign(goes_class_est="M1.0", class_uncertainty_dex=0.04)
    for column in ("start", "peak", "end", "trigger_time"):
        sxr[column] = sxr[column].dt.tz_localize("UTC")
    hxr = pd.DataFrame(
        dict(
            event_id=["h"],
            start=[sxr.start[1]],
            peak=[sxr.peak[1]],
            end=[sxr.end[1]],
            peak_rate=[1.0],
            peak_sig=[8.0],
            flags=[""],
        )
    )
    master = assemble_catalogue(sxr, hxr, pre_start="5min").master
    assert master.loc[master.sxr_event_id == events.event_id[1], "compressed"].iloc[0]


def test_gap_alone_creates_nothing():
    rate = np.full(200, 20.0)
    rate[50:80] = np.nan
    assert detect(frame(rate)).empty


def test_causal():
    m = np.arange(400)
    data = frame(20 + flare(m, 60, 70, 500) + flare(m, 74, 84, 1500) + flare(m, 250, 262, 3000))
    full = detect(data)
    assert len(full) == 3
    for cut in range(1, len(data) + 1):
        partial = detect(data.iloc[:cut])
        partial = partial[~partial["flags"].str.contains("truncated")].reset_index(
            drop=True
        )  # flush only at end of data
        pd.testing.assert_frame_equal(partial, full.iloc[: len(partial)])


def test_match_goes_picks_brightest_event_in_window():
    t = pd.Timestamp("2025-01-01")
    events = pd.DataFrame(
        {
            "start": [t + pd.Timedelta(m, "min") for m in (-30, -5, 2, 100)],
            "end": [t + pd.Timedelta(m, "min") for m in (-20, 20, 30, 120)],
            "peak_rate": [900.0, 50.0, 400.0, 10.0],
        }
    )
    flares = pd.DataFrame(
        {"start": [t, t + pd.Timedelta("200min")], "peak": [t + pd.Timedelta("10min"), t + pd.Timedelta("210min")]}
    )
    assert match_goes(events, flares).tolist() == [2, -1]


def test_class_reference_points():
    assert estimate_class(600, False)[0].startswith("M1")
    assert estimate_class(14000, False)[0] == "X1.9"
    assert estimate_class(8000, False)[0][0] == "X"
    assert estimate_class(22000, True) == ("X6.0", 0.068)


def test_background_ignores_flare_and_low_counts():
    m = np.arange(400)
    rate = 3 + flare(m, 200, 210, 300)
    rate[100:130] = np.nan
    events = detect(frame(rate))
    assert len(events) == 1
    assert events.iloc[0].background == pytest.approx(3, abs=0.5)


def test_running_background_window():
    background = RunningBackground(window_min=10, quantile=0.5)
    times = pd.date_range("2025-01-01", periods=30, freq="1min")
    for t, r in zip(times, [100.0] * 15 + [5.0] * 15, strict=True):
        background.update(t, r)
    assert background.value() == 5.0
