"""Archive chunk boundaries must not alter the per-bin detector."""

import numpy as np
import pandas as pd
import pytest

from config import script
from detect.hxr import HxrSettings


@pytest.fixture
def observations():
    rng = np.random.default_rng(20261023)
    values = rng.poisson([100, 120, 90], size=(1400, 3)).astype(float)
    values[310:330] += 300
    values[610:612] += 300
    values[1200:] += 300  # open terminal event must stay provisional
    frame = pd.DataFrame(
        values, columns=["L", "M", "H"], index=pd.date_range("2020-01-01", periods=len(values), freq="10s", tz="UTC")
    )
    frame["live_s"], frame["cdte_epoch"] = 10.0, "before"
    frame["sep_known"], frame["sep_flag"] = True, False
    frame.loc[frame.index[700], "live_s"] = 0.0
    frame.loc[frame.index[900] :, "cdte_epoch"] = "after"
    return frame


@pytest.mark.parametrize("chunk_size", [1, 311, 611, 701, 1400, 5000])
def test_chunks_exact_all_fields(observations, chunk_size):
    expected = script("detect_hxr.py").detect_bins(
        observations,
        HxrSettings(window="30min", min_samples=120, trigger_sigma=6, end_sigma=2, persistence_bins=3, merge_gap="60s"),
    )
    actual = script("archive_hxr.py").stream_archive(
        observations,
        HxrSettings(window="30min", min_samples=120, trigger_sigma=6, end_sigma=2, persistence_bins=3, merge_gap="60s"),
        chunk_size=chunk_size,
    )
    for key in ("events", "provisional", "usable_intervals", "ready_intervals"):
        pd.testing.assert_frame_equal(actual[key], expected[key])
    assert actual["counts"] == expected["counts"]
    assert actual["terminal_state"] == expected["terminal_state"]
    assert len(actual["events"]) >= 2
    assert len(actual["provisional"]) == 1
    assert actual["monthly"].input_bins.sum() == len(observations)


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_chunk_size(observations, size):
    with pytest.raises(ValueError, match="positive integer"):
        script("archive_hxr.py").stream_archive(
            observations,
            HxrSettings(
                window="30min", min_samples=120, trigger_sigma=6, end_sigma=2, persistence_bins=3, merge_gap="60s"
            ),
            chunk_size=size,
        )
