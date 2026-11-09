"""S9 fixtures: the SXR detector on four well-known flare days, from the real processed data (skipped without it)."""

import pandas as pd
import pytest

import config
from detect.classify import estimate_class
from detect.sxr import detect

JOINT = config.path("processed") / "joint_1min.parquet"
# day, GOES peak, GOES class letter, must be flagged compressed
CASES = [
    ("2024-02-12", "03:48", "M", False),
    ("2024-07-17", "06:39", "M", False),
    ("2024-09-14", "15:29", "X", True),
    ("2024-10-03", "12:18", "X", True),
]


@pytest.mark.skipif(not JOINT.exists(), reason="processed data not built")
@pytest.mark.parametrize(("day", "peak", "letter", "compressed"), CASES)
def test_big_flare_found_with_right_class(day, peak, letter, compressed):
    day = pd.Timestamp(day)
    frame = pd.read_parquet(JOINT, columns=["solexs_counts", "solexs_valid_s", "solexs_compressed"])
    events = detect(frame[day - pd.Timedelta("1D") : day + pd.Timedelta("1D")])
    goes_peak = pd.Timestamp(f"{day:%Y-%m-%d} {peak}")
    near = events[(events.peak - goes_peak).abs() <= pd.Timedelta("3min")]
    assert len(near) == 1
    event = near.iloc[0]
    assert ("compressed" in event["flags"].split(";")) == compressed
    assert estimate_class(event.peak_rate, compressed)[0][0] == letter
