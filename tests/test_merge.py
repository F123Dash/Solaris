"""HXR event matching: boundaries, ambiguity and preservation of events."""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from detect.merge import match_events


def events(rows=()):
    frame = pd.DataFrame(rows, columns=["event_id", "start", "peak", "end"])
    for name in ("start", "peak", "end"):
        frame[name] = pd.to_datetime("2024-07-17 " + frame[name], utc=True)
    return frame


def soft_event():
    return events([("s1", "12:00:00", "12:10:00", "12:20:00")])


def test_paired_soft_only_and_hard_only_cases_preserve_inputs():
    sxr = events([("s1", "12:00:00", "12:10:00", "12:20:00"), ("s2", "13:00:00", "13:10:00", "13:20:00")])
    hxr = events([("h1", "12:02:00", "12:05:00", "12:06:00"), ("h2", "14:00:00", "14:01:00", "14:02:00")])
    sxr["flags"], hxr["flags"] = "compressed", "sep"
    before_sxr, before_hxr = sxr.copy(deep=True), hxr.copy(deep=True)
    result = match_events(sxr, hxr, pre_start="5min")
    assert result.detected_by.tolist() == ["both", "sxr", "hxr"]
    assert result.loc[0, "sxr_event_id"] == "s1"
    assert result.loc[0, "hxr_event_id"] == "h1"
    assert result.loc[0, "peak_gap_s"] == 300
    assert result.loc[1, "hxr_event_id"] is pd.NA
    assert result.loc[2, "sxr_event_id"] is pd.NA
    assert_frame_equal(sxr, before_sxr)
    assert_frame_equal(hxr, before_hxr)


@pytest.mark.parametrize(
    "peak,matched", [("11:54:59", False), ("11:55:00", True), ("12:10:00", True), ("12:10:01", False)]
)
def test_matching_window_has_inclusive_boundaries(peak, matched):
    hxr = events([("h1", peak, peak, peak)])
    result = match_events(soft_event(), hxr, pre_start="5min")
    assert result.detected_by.eq("both").any() == matched
    assert result.hxr_event_id.dropna().tolist() == ["h1"]


def test_many_bursts_for_one_sxr_event_are_all_retained():
    hxr = events([("h1", "12:01:00", "12:02:00", "12:03:00"), ("h2", "12:05:00", "12:06:00", "12:07:00")])
    result = match_events(soft_event(), hxr, pre_start="5min")
    assert result.detected_by.eq("both").all()
    assert result.sxr_event_id.tolist() == ["s1", "s1"]
    assert result.hxr_event_id.tolist() == ["h1", "h2"]


def test_overlapping_sxr_windows_mark_ambiguity_and_choose_nearest_following_peak():
    sxr = events([("late", "12:00:00", "12:10:00", "12:20:00"), ("early", "12:01:00", "12:08:00", "12:15:00")])
    hxr = events([("h1", "12:02:00", "12:05:00", "12:06:00")])
    result = match_events(sxr, hxr, pre_start="5min")
    matched = result.loc[result.detected_by.eq("both")].iloc[0]
    assert matched.sxr_event_id == "early"
    assert matched.candidate_sxr_count == 2
    assert matched.ambiguous
    assert result.loc[result.detected_by.eq("sxr"), "sxr_event_id"].tolist() == ["late"]


def test_equal_peak_ties_and_input_reordering_are_deterministic():
    sxr = events([("b", "12:00:00", "12:10:00", "12:20:00"), ("a", "12:00:00", "12:10:00", "12:20:00")])
    hxr = events([("h2", "12:05:00", "12:06:00", "12:07:00"), ("h1", "12:02:00", "12:03:00", "12:04:00")])
    result = match_events(sxr, hxr, pre_start="5min")
    reordered = match_events(sxr.iloc[::-1], hxr.iloc[::-1], pre_start="5min")
    assert_frame_equal(result, reordered)
    assert result.loc[result.detected_by.eq("both"), "sxr_event_id"].eq("a").all()


def test_timezones_are_compared_in_utc():
    sxr = soft_event()
    hxr = events([("h1", "12:02:00", "12:05:00", "12:06:00")])
    utc_result = match_events(sxr, hxr, pre_start="5min")
    for column in ("start", "peak", "end"):
        hxr[column] = hxr[column].dt.tz_convert("Asia/Kolkata")
    assert_frame_equal(utc_result, match_events(sxr, hxr, pre_start="5min"))


@pytest.mark.parametrize("soft,hard", [(False, False), (True, False), (False, True)])
def test_empty_inputs_preserve_schema_and_unmatched_events(soft, hard):
    sxr = soft_event() if soft else events()
    hxr = events([("h1", "12:02:00", "12:05:00", "12:06:00")]) if hard else events()
    result = match_events(sxr, hxr, pre_start="5min")
    assert list(result.columns) == [
        "sxr_event_id",
        "hxr_event_id",
        "detected_by",
        "candidate_sxr_count",
        "peak_gap_s",
        "ambiguous",
    ]
    assert str(result.detected_by.dtype) == "string"
    if result.empty:
        assert str(result.peak_gap_s.dtype) == "float64"
    else:
        assert result.detected_by.tolist() == ["sxr" if soft else "hxr"]


@pytest.mark.parametrize("duration", ["-1s", pd.NaT, True])
def test_reject_invalid_matching_duration(duration):
    with pytest.raises(ValueError, match="duration"):
        match_events(soft_event(), events(), pre_start=duration)


def test_zero_lookback_is_allowed_and_interval_overlap_alone_is_not_a_match():
    hxr = events([("h1", "11:59:00", "11:59:59", "12:05:00")])
    result = match_events(soft_event(), hxr, pre_start="0s")
    assert set(result.detected_by) == {"sxr", "hxr"}


@pytest.mark.parametrize("invalid", ["duplicate_id", "empty_id", "missing_id", "naive", "nat", "bad_order"])
def test_reject_malformed_events(invalid):
    sxr = soft_event()
    if invalid == "duplicate_id":
        sxr = pd.concat([sxr, sxr])
    elif invalid == "empty_id":
        sxr.loc[0, "event_id"] = "  "
    elif invalid == "missing_id":
        sxr.loc[0, "event_id"] = None
    elif invalid == "naive":
        sxr["peak"] = sxr.peak.dt.tz_localize(None)
    elif invalid == "nat":
        sxr.loc[0, "peak"] = pd.NaT
    else:
        sxr.loc[0, "peak"] = sxr.loc[0, "end"] + pd.Timedelta("1min")
    with pytest.raises(ValueError):
        match_events(sxr, events(), pre_start="5min")


def test_reject_missing_contract_columns():
    with pytest.raises(ValueError, match="missing event columns"):
        match_events(soft_event().drop(columns="peak"), events(), pre_start="5min")
