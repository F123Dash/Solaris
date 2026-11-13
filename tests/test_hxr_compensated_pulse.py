"""Synthetic mechanism/causality tests; no real reference rows are imported."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from detect.hxr import HxrSettings
from detect.hxr_compensated_pulse import (
    HxrCompensatedPulseDetector,
    compensated_contrast,
    robust_location_scale,
)
from detect.hxr_confirmation_background import HxrConfirmationBackgroundDetector

SETTINGS = HxrSettings(
    window="30min", min_samples=120, trigger_sigma=6, end_sigma=2, persistence_bins=3, merge_gap="60s"
)


def frame(pulse=None, *, noise=None):
    rng = np.random.default_rng(20261020)
    data = rng.normal(100, 3, size=(250, 3))
    data[180:184] = 100
    if noise is not None:
        data[:180] = noise
    if pulse is not None:
        data[180:184] = pulse
    result = pd.DataFrame(
        data, columns=["L", "M", "H"], index=pd.date_range("2020-01-01", periods=len(data), freq="10s", tz="UTC")
    )
    result["live_s"], result["cdte_epoch"], result["sep_flag"] = 10, "synthetic_epoch", False
    return result


def consume(model, data):
    events, deliveries = [], []
    for stamp, row in data.iterrows():
        emitted = model.update(stamp, row.to_dict())
        events.extend(emitted)
        deliveries.extend([stamp] * len(emitted))
    return events, deliveries


def pulse(pair="LM"):
    p = np.full((4, 3), 100.0)
    indices = ["LMH".index(band) for band in pair]
    p[1, indices] += 200
    p[2, indices] += 300
    return p


def short(events):
    return [event for event in events if "experimental_compensated_pulse" in event.flags]


def test_kernel_cancels_constant_and_linear_background():
    np.testing.assert_array_equal(compensated_contrast(np.full((4, 3), 200)), 0)
    np.testing.assert_array_equal(compensated_contrast(np.arange(4)[:, None] * np.array([2, 7, -3]) + 200), 0)


def test_kernel_amplitude_for_two_bin_pulse():
    p = np.array([[100] * 3, [300] * 3, [300] * 3, [100] * 3])
    np.testing.assert_array_equal(compensated_contrast(p), 200)


@pytest.mark.parametrize("pair", ["LM", "MH", "LMH"])
def test_short_paired_pulse_confirms_after_last_outside_bin(pair):
    data = frame(pulse(pair))
    baseline, _ = consume(HxrConfirmationBackgroundDetector(SETTINGS), data)
    events, deliveries = consume(HxrCompensatedPulseDetector(SETTINGS), data)
    assert not baseline
    assert len(short(events)) == 1
    event = short(events)[0]
    assert event.start == data.index[181] and event.end == data.index[182]
    assert event.trigger_time == data.index[183]
    assert deliveries[0] >= event.end + pd.Timedelta("60s")
    assert event.start < event.end < event.trigger_time <= deliveries[0]


def test_no_confirmation_before_the_fall_arrives():
    data = frame(pulse("LMH"))
    model = HxrCompensatedPulseDetector(SETTINGS)
    events, _ = consume(model, data.iloc[:183])
    assert not events and model.active_event is None
    model.update(data.index[183], data.iloc[183].to_dict())
    assert "experimental_compensated_pulse" in model.active_event.flags


@pytest.mark.parametrize("band", ["L", "M", "H"])
def test_single_band_is_not_coincidence(band):
    events, _ = consume(HxrCompensatedPulseDetector(SETTINGS), frame(pulse(band)))
    assert not events


def test_isolated_one_bin_spike_is_rejected():
    p = pulse("LMH")
    p[2] = 100
    events, _ = consume(HxrCompensatedPulseDetector(SETTINGS), frame(p))
    assert not events


def test_alternating_pairs_do_not_fake_two_bin_same_pair():
    p = np.full((4, 3), 100.0)
    p[1, [0, 1]] = 400
    p[2, [1, 2]] = 400
    events, _ = consume(HxrCompensatedPulseDetector(SETTINGS), frame(p))
    assert not events


def test_weak_fluctuation_is_not_promoted():
    p = np.full((4, 3), 100.0)
    p[1:3] = 105
    events, _ = consume(HxrCompensatedPulseDetector(SETTINGS), frame(p))
    assert not events


def test_zero_raw_noise_is_unknown_not_poisson_fallback():
    events, _ = consume(HxrCompensatedPulseDetector(SETTINGS), frame(pulse("LMH"), noise=np.full((180, 3), 100)))
    assert not events


def test_zero_contrast_noise_is_unknown_despite_nonzero_raw_noise():
    p = np.array([[280] * 3, [3000] * 3, [4000] * 3, [283] * 3])
    background = np.repeat((100 + np.arange(180))[:, None], 3, axis=1)
    events, _ = consume(HxrCompensatedPulseDetector(SETTINGS), frame(p, noise=background))
    assert not events


def test_normal_long_confirmation_is_unchanged():
    data = frame()
    data.loc[data.index[181:190], ["L", "M", "H"]] = 400
    original, old_times = consume(HxrConfirmationBackgroundDetector(SETTINGS), data)
    actual, times = consume(HxrCompensatedPulseDetector(SETTINGS), data)
    assert actual == original and times == old_times
    assert len(actual) == 1 and not short(actual)


def test_linear_ramp_does_not_create_short_pulse_flag():
    data = frame()
    data.loc[data.index[180:200], ["L", "M", "H"]] = np.repeat((np.arange(20) * 30 + 100)[:, None], 3, axis=1)
    events, _ = consume(HxrCompensatedPulseDetector(SETTINGS), data)
    assert not short(events)


@pytest.mark.parametrize("failure", ["partial", "missing", "epoch", "jump"])
def test_pattern_cannot_cross_bad_exposure_epoch_or_time_gap(failure):
    data = frame(pulse("LMH"))
    if failure == "partial":
        data.loc[data.index[182], "live_s"] = 5
    elif failure == "missing":
        data.loc[data.index[182], "M"] = np.nan
    elif failure == "epoch":
        data.loc[data.index[182] :, "cdte_epoch"] = "new_synthetic_epoch"
    else:
        data = data.drop(data.index[182])
    events, _ = consume(HxrCompensatedPulseDetector(SETTINGS), data)
    assert not short(events)


def test_sep_is_preserved_as_flag_not_veto():
    data = frame(pulse("LMH"))
    data.loc[data.index[183], "sep_flag"] = True
    events, _ = consume(HxrCompensatedPulseDetector(SETTINGS), data)
    assert len(short(events)) == 1 and "sep" in events[0].flags


def test_chunking_and_future_changes_preserve_prefix():
    data = frame(pulse("LMH"))
    actual, times = consume(HxrCompensatedPulseDetector(SETTINGS), data)
    model = HxrCompensatedPulseDetector(SETTINGS)
    a, at = consume(model, data.iloc[:183])
    snap = deepcopy(model._record)
    assert not a and snap["trigger_time"] is None
    b, bt = consume(model, data.iloc[183:])
    assert a + b == actual and at + bt == times
    future = data.copy()
    future.iloc[183:, :3] *= 10
    prefix_model = HxrCompensatedPulseDetector(SETTINGS)
    consume(prefix_model, future.iloc[:183])
    assert prefix_model._record == snap


def test_duplicate_time_does_not_change_auxiliary_state():
    data = frame(pulse("LMH"))
    model = HxrCompensatedPulseDetector(SETTINGS)
    consume(model, data.iloc[:182])
    before = (len(model._pulse_raw_history), len(model._pulse_contrast_history), model._pulse_previous_time)
    with pytest.raises(ValueError, match="increase"):
        model.update(data.index[181], data.iloc[181].to_dict())
    assert before == (len(model._pulse_raw_history), len(model._pulse_contrast_history), model._pulse_previous_time)


@pytest.mark.parametrize("gap_bins,expected", [(5, 1), (6, 2)])
def test_original_strict_merge_gap_policy_is_preserved(gap_bins, expected):
    data = frame(pulse("LMH"))
    b = 182 + gap_bins
    data.loc[data.index[b : b + 2], ["L", "M", "H"]] = [300, 300, 300]
    data.loc[data.index[b + 2], ["L", "M", "H"]] = 100
    events, _ = consume(HxrCompensatedPulseDetector(SETTINGS), data)
    assert len(events) == expected


def test_input_frame_is_not_modified():
    data = frame(pulse("LMH"))
    before = data.copy(deep=True)
    consume(HxrCompensatedPulseDetector(SETTINGS), data)
    pd.testing.assert_frame_equal(data, before)


def test_entire_tested_waveform_is_excluded_from_its_null_estimates():
    data = frame(pulse("LMH"))
    model = HxrCompensatedPulseDetector(SETTINGS)
    consume(model, data.iloc[:184])
    diagnostic = model.last_pulse_diagnostic
    assert diagnostic["raw_null_n"] == 180
    assert diagnostic["contrast_null_n"] == 177
    past = data.iloc[:180, :3].to_numpy()
    location, scale = robust_location_scale(past)
    np.testing.assert_allclose(diagnostic["raw_z"], (data.iloc[181:183, :3].to_numpy() - location) / scale)
    prior_contrasts = [compensated_contrast(past[i : i + 4]) for i in range(177)]
    center, sigma = robust_location_scale(prior_contrasts)
    expected = (compensated_contrast(data.iloc[180:184, :3].to_numpy()) - center) / sigma
    np.testing.assert_allclose(diagnostic["contrast_z"], expected)
