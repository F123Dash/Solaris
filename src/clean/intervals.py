import numpy as np
import pandas as pd


def runs(mask: pd.Series) -> pd.DataFrame:
    edges = np.diff(np.concatenate(([0], mask.to_numpy().astype(int), [0])))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return pd.DataFrame({"start": mask.index[starts], "end": mask.index[stops - 1]})


def merge_close(intervals: pd.DataFrame, gap: pd.Timedelta) -> pd.DataFrame:
    if intervals.empty:
        return intervals
    merged = [intervals.iloc[0].to_dict()]
    for row in intervals.iloc[1:].itertuples():
        if row.start - merged[-1]["end"] <= gap:
            merged[-1]["end"] = max(merged[-1]["end"], row.end)
        else:
            merged.append({"start": row.start, "end": row.end})
    return pd.DataFrame(merged)


def to_mask(intervals: pd.DataFrame, index: pd.DatetimeIndex) -> np.ndarray:
    mask = np.zeros(len(index), dtype=bool)
    for start, end in zip(intervals.start, intervals.end, strict=True):
        mask[index.slice_indexer(start, end)] = True
    return mask
