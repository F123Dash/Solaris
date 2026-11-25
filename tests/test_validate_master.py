"""Source timing and measured coverage used by the actual-master GOES report."""

import pandas as pd
import pytest

from config import script

module = script("validate_master.py")


def test_master_envelope_and_peak_source_do_not_relabel_hxr_alert_as_sxr_alert():
    base = pd.Timestamp("2024-07-17", tz="UTC")

    def t(seconds):
        return base + pd.Timedelta(seconds=seconds)

    master = pd.DataFrame(
        dict(
            flare_id=["both", "hard", "soft"],
            detected_by=["both", "hxr", "sxr"],
            sxr_start=[t(100), pd.NaT, t(300)],
            sxr_peak=[t(200), pd.NaT, t(400)],
            sxr_end=[t(250), pd.NaT, t(500)],
            hxr_start=[t(90), t(600), pd.NaT],
            hxr_peak=[t(110), t(610), pd.NaT],
            hxr_end=[t(130), t(630), pd.NaT],
            trigger_time=[t(110), t(620), t(330)],
            goes_class_est=["M1", pd.NA, "C2"],
        )
    )
    original = master.copy(deep=True)
    result = module.master_events(master).set_index("event_id")
    assert result.loc["both", "start"] == t(80)
    assert result.loc["both", "peak"] == t(200)
    assert result.loc["both", "end"] == t(250)
    assert result.loc["both", "trigger_time"] == t(110)
    assert result.loc["hard", "start"] == t(590)
    assert result.loc["hard", "peak"] == t(610)
    assert pd.isna(result.loc["hard", "goes_class_est"])
    assert result.loc["soft", "start"] == t(300)
    pd.testing.assert_frame_equal(master, original)


def test_coverage_intervals_keep_gaps_and_end_of_last_bin():
    grid = pd.date_range("2024-07-17", periods=5, freq="10s", tz="UTC")
    result = module.intervals(grid, [True, True, False, False, True])
    assert result.start.tolist() == [grid[0], grid[4]]
    assert result.end.tolist() == [grid[2], grid[4] + pd.Timedelta("10s")]
    assert module.intervals(grid, [False] * 5).empty


def test_coverage_rejects_missing_timestamps_instead_of_bridging():
    grid = pd.to_datetime(["2024-07-17T00:00Z", "2024-07-17T00:01Z"])
    with pytest.raises(ValueError, match="contiguous"):
        module.intervals(grid, [True, True])


def test_soft_coverage_needs_finite_samples_but_preserves_real_zeros():
    import numpy as np

    grid = pd.date_range("2024-07-17", periods=40, freq="s", tz="UTC")
    counts = pd.Series(0.0, index=grid)
    counts.iloc[15] = np.inf
    counts.iloc[25] = np.nan
    result = module.complete_soft_bins(counts)
    assert result.tolist() == [True, False, False, True]
