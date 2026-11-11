"""HXR noise model, causal detector, recovery after gaps and pair policy."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from detect.hxr import HxrDetector, HxrSettings
from detect.merge import match_events


def settings(**overrides):
    return replace(
        HxrSettings(window="5min", min_samples=20, trigger_sigma=6, end_sigma=2, persistence_bins=3, merge_gap="60s"),
        **overrides,
    )


def quiet(n=400):
    base = 100.0 + np.resize([-10, 0, 10], n)
    return pd.DataFrame(
        {"L": base, "M": base, "H": base, "live_s": 10, "cdte_epoch": "before"},
        index=pd.date_range("2024-07-17T00:00:10Z", periods=n, freq="10s"),
    )


def burst(frame, start=200, stop=208, pair=("L", "M")):
    frame = frame.copy()
    frame.loc[frame.index[start:stop], list(pair)] += 5000
    return frame


def test_coincidence_trigger_extent_and_rate_units():
    frame = burst(quiet())
    original = frame.copy(deep=True)
    detector = HxrDetector(settings())
    events = detector.detect(frame)
    assert len(events) == 1
    event = events.iloc[0]
    assert event.start == frame.index[200]
    assert event.end == frame.index[207]
    assert event.trigger_time == frame.index[202]
    expected_peak = frame.M.iloc[200:208].idxmax()
    assert event.peak == expected_peak
    assert event.peak_rate == frame.loc[expected_peak, "M"] / 10
    assert 9 <= event.background <= 11
    assert event.peak_sig > 6
    assert "pair_LM" in event["flags"]
    assert_frame_equal(frame, original)


def test_negative_binomial_background_burst_is_detected_at_expected_trigger():
    frame = quiet(700)
    rng = np.random.default_rng(42)
    for column in ("L", "M", "H"):
        frame[column] = rng.negative_binomial(5, 0.05, len(frame)).astype(float)
    frame = burst(frame, start=400, stop=410)
    events = HxrDetector(settings()).detect(frame)
    selected = events.loc[events.trigger_time.eq(frame.index[402])]
    assert len(selected) == 1
    assert selected.peak_rate.iloc[0] > 500


@pytest.mark.parametrize("band", ["L", "M", "H"])
def test_single_band_spikes_do_not_trigger(band):
    frame = quiet()
    frame.loc[frame.index[200:208], band] += 5000
    assert HxrDetector(settings()).detect(frame).empty


def test_hard_pair_triggers_even_when_l_has_zero_empirical_scale():
    frame = quiet()
    frame["L"] = 100.0
    events = HxrDetector(settings()).detect(burst(frame, pair=("M", "H")))
    assert len(events) == 1
    assert "pair_MH" in events["flags"].iloc[0]


def test_alternating_pairs_do_not_fake_consecutive_coincidence():
    frame = quiet()
    for index in range(200, 208):
        pair = ["L", "M"] if index % 2 else ["M", "H"]
        frame.loc[frame.index[index], pair] += 5000
    assert HxrDetector(settings()).detect(frame).empty


@pytest.mark.parametrize("length,expected", [(2, 0), (3, 1)])
def test_persistence_requires_the_configured_number_of_bins(length, expected):
    frame = burst(quiet(), start=200, stop=200 + length)
    assert len(HxrDetector(settings()).detect(frame)) == expected


def test_measured_zero_counts_remain_valid_background_samples():
    frame = quiet()
    frame[["L", "M", "H"]] -= 90
    result = HxrDetector(settings()).detect(burst(frame))
    assert len(result) == 1
    assert "data_gap" not in result["flags"].iloc[0]


def test_detector_output_is_compatible_with_merge_matching():
    frame = burst(quiet())
    hxr = HxrDetector(settings()).detect(frame)
    sxr = pd.DataFrame(
        {
            "event_id": ["SYNTHETIC_SXR"],
            "start": [frame.index[195]],
            "peak": [frame.index[220]],
            "end": [frame.index[250]],
        }
    )
    association = match_events(sxr, hxr, pre_start="5min")
    assert association.detected_by.tolist() == ["both"]
    assert association.hxr_event_id.iloc[0] == hxr.event_id.iloc[0]


def test_freeze_keeps_long_burst_out_of_background():
    frame = burst(quiet(500), start=200, stop=400)
    detector = HxrDetector(settings())
    for time, row in frame.iloc[:350].iterrows():
        detector.update(time, row)
    assert detector.state == "active"
    assert detector.active_event.trigger_time == frame.index[202]
    assert detector.last_scores["M"]["background"] < 120
    assert detector.last_scores["M"]["z"] > 100
    closed = detector.detect(frame.iloc[350:])
    assert len(closed) == 1
    assert closed.end.iloc[0] == frame.index[399]


@pytest.mark.parametrize("gap_s,expected", [(50, 1), (60, 2)])
def test_merge_gap_is_strictly_less_than_setting(gap_s, expected):
    frame = burst(quiet(), start=200, stop=205)
    second = 204 + gap_s // 10
    frame = burst(frame, start=second, stop=second + 5)
    events = HxrDetector(settings()).detect(frame)
    assert len(events) == expected
    if expected == 1:
        assert "rejoined" in events["flags"].iloc[0]


def test_small_merge_gap_does_not_split_continuous_burst():
    events = HxrDetector(settings(merge_gap="10s")).detect(burst(quiet(), stop=220))
    assert len(events) == 1
    assert events.end.iloc[0] == quiet().index[219]


@pytest.mark.parametrize("gap_kind", ["missing_bin", "zero_live", "partial_live", "nan_counts"])
def test_data_gaps_truncate_event_and_force_fresh_warmup(gap_kind):
    frame = burst(quiet(), start=200, stop=250)
    if gap_kind == "missing_bin":
        frame = frame.drop(frame.index[210])
    elif gap_kind == "nan_counts":
        frame.loc[frame.index[210], "M"] = np.nan
    else:
        frame.loc[frame.index[210], "live_s"] = 0 if gap_kind == "zero_live" else 5
    detector = HxrDetector(settings())
    received = []
    for time, row in frame.iloc[:225].iterrows():
        received.extend(detector.update(time, row))
    assert len(received) == 1
    assert {"data_gap", "truncated"} <= set(received[0].flags)
    assert detector.active_event is None
    assert detector.state == "warming_up"


def test_epoch_change_closes_old_event_and_clears_all_background_history():
    frame = burst(quiet(), start=200, stop=250)
    frame.loc[frame.index[210] :, "cdte_epoch"] = "after"
    detector = HxrDetector(settings())
    events = detector.detect(frame.iloc[:225])
    assert len(events) == 1
    assert "epoch_change" in events["flags"].iloc[0]
    assert "truncated" in events["flags"].iloc[0]
    assert detector.active_event is None
    assert detector.state == "warming_up"


def test_sep_retains_event_and_sets_flag():
    frame = burst(quiet())
    frame["sep_detected"] = True
    events = HxrDetector(settings()).detect(frame)
    assert len(events) == 1
    assert "sep" in events["flags"].iloc[0]


def test_batch_stream_and_chunked_results_are_identical():
    frame = burst(quiet())
    whole = HxrDetector(settings()).detect(frame)
    chunked = HxrDetector(settings())
    part1 = chunked.detect(frame.iloc[:205])
    assert part1.empty
    assert chunked.active_event is not None
    part2 = chunked.detect(frame.iloc[205:])
    assert_frame_equal(whole, part2)
    stream = HxrDetector(settings())
    received = []
    for time, row in frame.iterrows():
        received.extend(stream.update(time, row))
    assert len(received) == 1
    assert received[0].trigger_time == whole.trigger_time.iloc[0]
    with pytest.raises(FrozenInstanceError):
        received[0].peak_rate = 0


def test_future_changes_preserve_completed_prefix_events_and_active_snapshot():
    frame = burst(quiet())
    changed = frame.copy()
    changed.loc[changed.index[300] :, ["L", "M", "H"]] += 1_000_000
    first, second = HxrDetector(settings()), HxrDetector(settings())
    prefix_events, full_events = [], []
    snapshot = None
    for index, (time, row) in enumerate(frame.iterrows()):
        if index < 300:
            prefix_events.extend(first.update(time, row))
            if index == 204:
                snapshot = first.active_event
        arrivals = second.update(time, changed.loc[time])
        if index < 300:
            full_events.extend(arrivals)
    assert prefix_events == full_events
    assert len(prefix_events) == 1
    assert snapshot.end == frame.index[204]


def test_flat_empirical_scale_never_becomes_infinite_significance():
    frame = quiet()
    frame[["L", "M", "H"]] = 100.0
    detector = HxrDetector(settings())
    assert detector.detect(burst(frame)).empty
    assert np.isnan(detector.last_scores["M"]["z"])


def test_timestamp_errors_are_rejected_without_consuming_bin():
    frame = quiet()
    detector = HxrDetector(settings())
    detector.update(frame.index[0], frame.iloc[0])
    for time in (
        frame.index[0],
        frame.index[0] - pd.Timedelta("10s"),
        frame.index[1] + pd.Timedelta("1s"),
        frame.index[1].tz_localize(None),
    ):
        with pytest.raises(ValueError):
            detector.update(time, frame.iloc[1])
    detector.update(frame.index[1], frame.iloc[1])


@pytest.mark.parametrize(
    "field,value", [("M", -1), ("L", np.inf), ("live_s", 11), ("cdte_epoch", None), ("sep_flag", np.nan)]
)
def test_invalid_values_do_not_consume_or_mutate_detector_state(field, value):
    frame = quiet()
    detector = HxrDetector(settings())
    bad = frame.iloc[0].to_dict()
    bad[field] = value
    with pytest.raises(ValueError):
        detector.update(frame.index[0], bad)
    detector.update(frame.index[0], frame.iloc[0])


@pytest.mark.parametrize(
    "changes",
    [
        {"window": "0s"},
        {"window": "15s"},
        {"min_samples": 2},
        {"min_samples": 40},
        {"persistence_bins": True},
        {"trigger_sigma": np.nan},
        {"end_sigma": 6},
        {"merge_gap": "0s"},
    ],
)
def test_invalid_settings_are_rejected(changes):
    with pytest.raises(ValueError):
        settings(**changes)


def sample():
    counts = 100.0 + np.resize([-10, 0, 10], 650)
    frame = pd.DataFrame(
        {"L": counts, "M": counts, "H": counts, "live_s": 10, "cdte_epoch": "before"},
        index=pd.date_range("2024-07-17T00:00:10Z", periods=650, freq="10s"),
    )
    frame.loc[frame.index[200:400], ["L", "M"]] += 5000
    return frame


def engine(min_samples=20):
    return HxrDetector(HxrSettings("5min", min_samples, 6, 2, 3, "60s"))


def test_second_burst_after_long_flare_uses_flagged_recovery_background():
    frame = sample()
    frame.loc[frame.index[412:420], ["L", "M"]] += 5000
    events = engine().detect(frame)
    assert len(events) == 2
    assert events.start.iloc[1] == frame.index[412]
    assert events.trigger_time.iloc[1] == frame.index[414]
    assert "background_recovery" in events["flags"].iloc[1]
    assert events.background.iloc[1] < 12


def test_quiet_data_replace_recovery_with_fresh_background():
    detector = engine()
    frame = sample()
    detector.detect(frame.iloc[:430])
    assert detector.state == "quiet"
    assert detector._recovery is None
    assert 9 <= detector.last_scores["M"]["background"] / 10 <= 11


def test_recovery_expires_and_a_following_burst_cannot_extend_its_deadline():
    detector = engine(min_samples=30)
    frame = sample()
    frame.loc[frame.index[412:420], ["L", "M"]] += 5000
    detector.detect(frame.iloc[:407])
    deadline = detector._recovery[2]
    detector.detect(frame.iloc[407:427])
    assert detector._recovery[2] == deadline
    detector.detect(frame.loc[(frame.index > frame.index[426]) & (frame.index <= deadline)])
    assert detector.state == "warming_up"
    assert detector.last_scores is None
    assert detector._recovery is None


@pytest.mark.parametrize("break_kind", ["missing", "partial", "epoch"])
def test_gap_and_epoch_changes_discard_recovery_instead_of_bridging_it(break_kind):
    detector = engine()
    frame = sample()
    detector.detect(frame.iloc[:407])
    assert detector._recovery is not None
    time = frame.index[407]
    row = frame.iloc[407].to_dict()
    if break_kind == "missing":
        time = frame.index[408]
    elif break_kind == "partial":
        row["live_s"] = 5
    else:
        row["cdte_epoch"] = "after"
    assert detector.update(time, row) == []
    assert detector._recovery is None
    assert detector.state == "warming_up"


def test_recovery_events_remain_causal_and_chunk_independent():
    frame = sample()
    frame.loc[frame.index[412:420], ["L", "M"]] += 5000
    original = frame.copy(deep=True)
    whole = engine().detect(frame)
    detector = engine()
    first = detector.detect(frame.iloc[:415])
    second = detector.detect(frame.iloc[415:])
    assert_frame_equal(whole, pd.concat([first, second], ignore_index=True))
    changed = frame.copy()
    changed.loc[changed.index[500:], ["L", "M", "H"]] += 10000
    left, right = engine(), engine()
    a, b = [], []
    for n in range(500):
        a.extend(left.update(frame.index[n], frame.iloc[n]))
        b.extend(right.update(changed.index[n], changed.iloc[n]))
    assert a == b
    assert_frame_equal(frame, original)


@pytest.mark.parametrize("break_kind", ["missing", "partial", "nan_counts"])
def test_short_gap_truncates_event_without_discarding_recent_quiet_data(break_kind):
    frame = sample()
    # Thirty-minute history has enough genuinely earlier quiet observations
    # across this short gap; no sample is invented for the gap itself.
    detector = HxrDetector(HxrSettings("30min", 120, 6, 2, 3, "60s"))
    frame.loc[frame.index[205], "live_s"] = 5
    if break_kind == "missing":
        frame = frame.drop(frame.index[205])
    elif break_kind == "nan_counts":
        frame.loc[frame.index[205], "M"] = np.nan
    rows = []
    for time, row in frame.iloc[:215].iterrows():
        rows.extend(detector.update(time, row))
    assert len(rows) == 1
    assert {"data_gap", "truncated"} <= set(rows[0].flags)
    assert detector.active_event is not None
    assert detector.active_event.start > rows[0].end
    assert detector.active_event.trigger_time >= detector.active_event.start + pd.Timedelta("20s")
    assert "background_after_gap" in detector.active_event.flags
    assert detector.active_event.background < 12


def test_long_gap_ages_out_retained_history_and_epoch_changes_always_clear_it():
    frame = sample()
    detector = HxrDetector(HxrSettings("30min", 120, 6, 2, 3, "60s"))
    detector.detect(frame.iloc[:190])
    time = frame.index[190] + pd.Timedelta("1h")
    assert detector.update(time, frame.iloc[190]) == []
    assert detector.state == "warming_up"
    assert len(detector._history) == 1
    detector = HxrDetector(HxrSettings("30min", 120, 6, 2, 3, "60s"))
    detector.detect(frame.iloc[:190])
    row = frame.iloc[190].to_dict()
    row["cdte_epoch"] = "after"
    detector.update(frame.index[190], row)
    assert detector.state == "warming_up"
    assert len(detector._history) == 1


def pair_frame():
    values = 100.0 + np.resize([-10, 0, 10], 650)
    result = pd.DataFrame(
        {"L": values, "M": values, "H": values, "live_s": 10, "cdte_epoch": "before"},
        index=pd.date_range("2024-07-17T00:00:10Z", periods=650, freq="10s"),
    )
    result.loc[result.index[200:400], ["L", "M"]] += 5000
    for start in (220, 300):
        result.loc[result.index[start : start + 8], "H"] += 5000
        result.loc[result.index[start : start + 8], "M"] += 100000
    return result


def pair_settings():
    return HxrSettings("5min", 20, 6, 2, 3, "60s")
