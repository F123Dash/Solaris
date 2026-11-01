import numpy as np
import pandas as pd

from data_io.coverage import covered_per_bin, merge
from data_io.manifest import classify_hel1os_member, select_hel1os


def test_merge_overlapping_and_touching():
    s, e = merge(np.array([5.0, 0.0, 10.0, 3.0]), np.array([8.0, 4.0, 12.0, 5.0]))
    assert s.tolist() == [0.0, 10.0] and e.tolist() == [8.0, 12.0]


def test_covered_per_bin_partial_minutes():
    covered = covered_per_bin(np.array([30.0, 150.0]), np.array([90.0, 160.0]), np.array([0, 60, 120, 180.0]))
    assert covered.tolist() == [30.0, 30.0, 10.0]


def test_classify_hel1os_member():
    assert classify_hel1os_member("x/czt/lightcurve_czt2.fits") == ("lc", "czt2")
    assert classify_hel1os_member("x/cdte/hel1os_cdte_spectra_cdte1.fits") == ("spec", "cdte1")
    assert classify_hel1os_member("x/aux/gticdte2.fits") == ("gti", "cdte2")
    assert classify_hel1os_member("x/events/evt.fits") == ("evt", None)
    assert classify_hel1os_member("x/aux/cztdis/czt1dispix.txt") is None


def dump(zip_path, start, seconds, version="V111"):
    t = pd.Timestamp(start)
    stop = t + pd.Timedelta(seconds=seconds)
    return dict(zip_path=zip_path, dump_start=t, dump_stop=stop, dump_s=seconds, version=version, pass_id="N00_0000")


def test_select_hel1os_on_2024_06_10_layout():
    man = pd.DataFrame(
        [
            dump("short_a", "2024-06-10 00:00:08", 5127),
            dump("long", "2024-06-10 00:04:09", 42937, version="V211"),
            dump("short_b", "2024-06-10 01:25:47", 38039),
        ]
    )
    segments = select_hel1os(man).set_index("zip_path")
    assert set(segments.index) == {"long", "short_a"}
    assert segments.loc["short_a", "seg_stop"] == pd.Timestamp("2024-06-10 00:04:09")
