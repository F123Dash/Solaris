"""General mechanism and causal-contract checks; no real flare references."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from detect.hxr import HxrDetector, HxrSettings
from detect.hxr_confirmation_background import (
    HxrConfirmationBackgroundDetector,
)


def engine(**changes):
    values = dict(
        window="5min",
        min_samples=20,
        trigger_sigma=6,
        end_sigma=2,
        persistence_bins=3,
        merge_gap="60s",
    )
    values.update(changes)
    return HxrConfirmationBackgroundDetector(HxrSettings(**values))


def quiet(n=400):
    counts = 100.0 + np.resize([-10, 0, 10], n)
    return pd.DataFrame(
        {"L": counts, "M": counts, "H": counts, "live_s": 10, "cdte_epoch": "before"},
        index=pd.date_range("2024-07-01T00:00:10Z", periods=n, freq="10s"),
    )


def burst(frame, start, stop, pair=("L", "M")):
    frame = frame.copy(deep=True)
    frame.loc[frame.index[start:stop], list(pair)] += 5000
    return frame


def test_unconfirmed_step_adapts_without_faking_a_trigger_or_stale_onset():
    frame = quiet()
    frame.loc[frame.index[60:260], ["L", "M", "H"]] += 40
    old, candidate = HxrDetector(engine().settings), engine()
    assert old.detect(frame.iloc[:180]).empty
    assert candidate.detect(frame.iloc[:180]).empty
    assert old.state == "rising"
    assert old.last_scores["M"]["background"] == 100
    assert candidate.state == "quiet"
    assert candidate.last_scores["M"]["background"] == 140
    frame = burst(frame, 180, 190)
    baseline_events = old.detect(frame.iloc[180:])
    proposed_events = candidate.detect(frame.iloc[180:])
    assert baseline_events.start.iloc[0] == frame.index[60]
    assert proposed_events.start.iloc[0] == frame.index[180]
    assert proposed_events.trigger_time.iloc[0] == frame.index[182]
    assert "pair_LM" in proposed_events["flags"].iloc[0]
    assert "pair_MH" not in proposed_events["flags"].iloc[0]


def test_current_sample_is_excluded_and_unconfirmed_history_is_not_duplicated():
    frame = quiet()
    model = engine()
    model.detect(frame.iloc[:60])
    row = frame.iloc[60].copy()
    row[["L", "M"]] += 40
    model.update(frame.index[60], row)
    assert model.state == "rising"
    assert model.last_scores["M"]["background"] == 100
    assert sum(time == frame.index[60] for time, _ in model._history) == 1
    row = frame.iloc[61].copy()
    row[["L", "M"]] += 40
    prior = np.array([counts for _, counts in model._history])
    model.update(frame.index[61], row)
    assert model.last_scores["M"]["background"] == np.median(prior[:, 1])
    assert sum(time == frame.index[61] for time, _ in model._history) == 1


def test_confirmed_long_event_still_freezes_background_and_excludes_active_counts():
    frame = burst(quiet(650), 60, 400)
    model = engine()
    model.detect(frame.iloc[:63])
    assert model.active_event is not None
    frozen = model._frozen[0].copy()
    last_history = model._history[-1][0]
    model.detect(frame.iloc[63:350])
    np.testing.assert_array_equal(model._frozen[0], frozen)
    assert model._history == type(model._history)()
    assert last_history == frame.index[61]
    assert model.last_scores["M"]["background"] < 120
    events = model.detect(frame.iloc[350:])
    assert len(events) == 1 and events.end.iloc[0] == frame.index[399]


@pytest.mark.parametrize("pair", [("L", "M"), ("M", "H")])
def test_both_assigned_pairs_and_three_bin_persistence_are_preserved(pair):
    frame = burst(quiet(), 200, 208, pair)
    events = engine().detect(frame)
    assert len(events) == 1
    assert events.trigger_time.iloc[0] == frame.index[202]
    assert "experimental_confirmation_background" in events["flags"].iloc[0]
    assert engine().detect(burst(quiet(), 200, 202, pair)).empty


def test_alternating_pairs_cannot_fake_persistence():
    frame = quiet()
    for n in range(200, 210):
        frame.loc[frame.index[n], ["L", "M"] if n % 2 else ["M", "H"]] += 5000
    assert engine().detect(frame).empty


@pytest.mark.parametrize("gap_s,expected", [(50, 1), (60, 2)])
def test_strict_merge_contract_is_preserved(gap_s, expected):
    frame = burst(quiet(), 200, 205)
    start = 204 + gap_s // 10
    events = engine().detect(burst(frame, start, start + 5))
    assert len(events) == expected


@pytest.mark.parametrize("kind", ["partial", "nan", "missing", "epoch"])
def test_gaps_and_epochs_truncate_without_inventing_history(kind):
    frame = burst(quiet(), 200, 250)
    model = engine()
    model.detect(frame.iloc[:210])
    time, row = frame.index[210], frame.iloc[210].copy()
    if kind == "partial":
        row["live_s"] = 5
    elif kind == "nan":
        row["M"] = np.nan
    elif kind == "missing":
        time = frame.index[211]
    else:
        row["cdte_epoch"] = "after"
    emitted = model.update(time, row)
    assert len(emitted) == 1
    assert "truncated" in emitted[0].flags
    assert ("epoch_change" if kind == "epoch" else "data_gap") in emitted[0].flags
    assert model.active_event is None
    if kind in {"partial", "nan"}:
        assert all(t != time for t, _ in model._history)
    if kind == "epoch":
        assert len(model._history) == 1


def test_batch_chunks_future_prefix_and_input_immutability():
    frame = burst(quiet(), 200, 220)
    original = frame.copy(deep=True)
    whole = engine().detect(frame)
    model = engine()
    a, b = model.detect(frame.iloc[:202]), model.detect(frame.iloc[202:])
    assert_frame_equal(whole, pd.concat([a, b], ignore_index=True))
    changed = frame.copy(deep=True)
    changed.loc[changed.index[300] :, ["L", "M", "H"]] += 1_000_000
    left, right = engine(), engine()
    for n in range(300):
        assert left.update(frame.index[n], frame.iloc[n]) == right.update(changed.index[n], changed.iloc[n])
        assert left.active_event == right.active_event
        assert left.last_scores == right.last_scores
    assert_frame_equal(frame, original)


def test_bad_input_is_rejected_before_history_or_time_mutates():
    frame = quiet()
    model = engine()
    model.detect(frame.iloc[:60])
    prior = model._last_time
    length = len(model._history)
    bad = frame.iloc[60].copy()
    bad["M"] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        model.update(frame.index[60], bad)
    assert model._last_time == prior and len(model._history) == length
    model.update(frame.index[60], frame.iloc[60])


def test_second_burst_preserves_recovery_flag_and_cannot_renew_deadline():
    frame = burst(quiet(650), 200, 400)
    frame = burst(frame, 412, 420)
    model = engine(min_samples=30)
    first = model.detect(frame.iloc[:407])
    deadline = model._recovery[2]
    second = model.detect(frame.iloc[407:427])
    assert len(first) == len(second) == 1
    assert "background_recovery" in second["flags"].iloc[0]
    assert model._recovery[2] == deadline
    model.detect(frame.loc[(frame.index > frame.index[426]) & (frame.index <= deadline)])
    assert model._recovery is None


def test_flat_scale_is_undefined_rather_than_replaced_with_poisson_noise():
    frame = quiet()
    frame[["L", "M", "H"]] = 100.0
    assert engine().detect(burst(frame, 200, 220)).empty
