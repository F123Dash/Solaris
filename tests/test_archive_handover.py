"""Reject lost sources or altered upstream classes in the archive handover."""

import pandas as pd
import pytest

from config import script
from detect.merge import assemble_catalogue


def module():
    return script("archive_catalogue.py")


@pytest.fixture
def sources():
    time = pd.Timestamp("2024-07-01T00:00Z")
    sxr = pd.DataFrame(
        dict(
            event_id=["s1"],
            start=[time],
            peak=[time + pd.Timedelta("3min")],
            end=[time + pd.Timedelta("10min")],
            goes_class_est=["M1.0"],
            class_uncertainty_dex=[0.04],
            flags=[""],
        )
    )
    hxr = pd.DataFrame(
        dict(
            event_id=["h1"],
            start=[time + pd.Timedelta("15min")],
            peak=[time + pd.Timedelta("16min")],
            end=[time + pd.Timedelta("17min")],
            peak_rate=[20.0],
            peak_sig=[8.0],
            flags=[""],
        )
    )
    result = assemble_catalogue(sxr, hxr, pre_start="5min")
    result.master["confidence"] = "low"
    return sxr, hxr, result.master, result.links


def test_utc_localization_retains_wall_clock_and_input():
    raw = pd.DataFrame({"start": pd.to_datetime(["2024-07-01 10:00:00"]), "goes_class_est": ["M1.0"]})
    expected = raw.copy(deep=True)
    actual = module().utc_copy(raw)
    pd.testing.assert_frame_equal(raw, expected)
    assert actual.start.iloc[0] == pd.Timestamp("2024-07-01T10:00Z")
    assert actual.goes_class_est.equals(raw.goes_class_est)


def test_all_sources_and_classes_are_preserved(sources):
    assert module().check_sources(*sources)["sxr_class_changes"] == 0


@pytest.mark.parametrize("damage", ["class", "soft_time", "hard_link", "confidence"])
def test_damaged_handover_refused(sources, damage):
    sxr, hxr, master, links = sources
    if damage == "class":
        master.loc[master.sxr_event_id.notna(), "goes_class_est"] = "X1.0"
    elif damage == "soft_time":
        master.loc[master.sxr_event_id.notna(), "sxr_start"] += pd.Timedelta("10s")
    elif damage == "hard_link":
        links = links.iloc[0:0]
    else:
        master.loc[master.detected_by.eq("hxr"), "confidence"] = "high"
    with pytest.raises(AssertionError):
        module().check_sources(sxr, hxr, master, links)
