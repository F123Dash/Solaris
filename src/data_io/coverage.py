from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from data_io.zipfits import open_member

UNIX_EPOCH_MJD = 40587.0


def mjd_to_unix(mjd) -> np.ndarray:
    return (np.asarray(mjd, float) - UNIX_EPOCH_MJD) * 86400


def merge(starts: np.ndarray, stops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(starts) == 0:
        return starts, stops
    order = np.argsort(starts)
    merged = [[starts[order[0]], stops[order[0]]]]
    for a, b in zip(starts[order[1:]], stops[order[1:]], strict=True):
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    s, e = np.array(merged).T
    return s, e


def covered_per_bin(starts: np.ndarray, stops: np.ndarray, edges: np.ndarray) -> np.ndarray:
    if len(starts) == 0:
        return np.zeros(len(edges) - 1)
    cumulative = np.concatenate(([0.0], np.cumsum(stops - starts)))
    i = np.searchsorted(starts, edges, side="right") - 1
    j = np.clip(i, 0, None)
    covered_until = cumulative[j] + np.clip(edges - starts[j], 0, stops[j] - starts[j])
    return np.diff(np.where(i >= 0, covered_until, 0.0))


def solexs_seconds_per_minute(selected: pd.DataFrame, man: pd.DataFrame, edges: np.ndarray) -> np.ndarray:
    lc_member = man[(man["product"] == "lc") & (man.detector == "SDD2")].set_index("zip_path").member
    n_bins = len(edges) - 1

    def minute_index(zip_path: str) -> np.ndarray:
        with open_member(zip_path, lc_member[zip_path]) as h:
            t, counts = h[1].data["TIME"], h[1].data["COUNTS"]
        k = ((t[np.isfinite(counts)] - edges[0]) // 60).astype(np.int64)
        return k[(k >= 0) & (k < n_bins)]

    seconds = np.zeros(n_bins)
    with ThreadPoolExecutor(8) as ex:
        for k in ex.map(minute_index, selected.zip_path):
            np.add.at(seconds, k, 1)
    return seconds


def hel1os_gti(segments: pd.DataFrame, man: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    czt1_gti = man[(man["product"] == "gti") & (man.detector == "czt1")].set_index("zip_path").member

    def clipped(seg) -> tuple[np.ndarray, np.ndarray]:
        with open_member(seg.zip_path, czt1_gti[seg.zip_path]) as h:
            gti = h[1].data
        lo, hi = seg.seg_start.timestamp(), seg.seg_stop.timestamp()
        s = np.clip(mjd_to_unix(gti.field(0)), lo, hi)
        e = np.clip(mjd_to_unix(gti.field(1)), lo, hi)
        return s[e > s], e[e > s]

    with ThreadPoolExecutor(8) as ex:
        parts = list(ex.map(clipped, segments.itertuples()))
    return merge(np.concatenate([s for s, _ in parts]), np.concatenate([e for _, e in parts]))


def build(solexs_sel, solexs_man, hel1os_segments, hel1os_man, start, stop) -> pd.DataFrame:
    minutes = pd.date_range(start.floor("D"), stop.ceil("D"), freq="1min", inclusive="left", name="time")
    edges = np.append(minutes.asi8, minutes.asi8[-1] + 60 * 10**9) / 1e9
    cov = pd.DataFrame(index=minutes)
    cov["solexs"] = solexs_seconds_per_minute(solexs_sel, solexs_man, edges) / 60
    cov["hel1os"] = covered_per_bin(*hel1os_gti(hel1os_segments, hel1os_man), edges) / 60
    return cov.clip(upper=1.0).astype("float32")
