import re

import numpy as np
import pandas as pd

from data_io.coverage import mjd_to_unix
from data_io.zipfits import open_member

BAND_EXTENSION = re.compile(r"(CDTE|CZT)([12])_LC_BAND_([\d.]+)KEV_TO_([\d.]+)KEV")


def band_of(extname: str, bands: dict) -> str | None:
    kind, _, lo, hi = BAND_EXTENSION.fullmatch(extname).groups()
    edges = [kind.lower(), float(lo), float(hi)]
    return next((name for name, parts in bands.items() if edges in parts), None)


def read_segment(
    zip_path: str, lc_members: list[str], start: pd.Timestamp, stop: pd.Timestamp, bands: dict, bin_s: int
):
    lo, hi = start.timestamp(), stop.timestamp()
    sums: dict[str, pd.Series] = {}
    live = []
    for member in lc_members:
        with open_member(zip_path, member) as h:
            for ext in h[1:]:
                t = mjd_to_unix(ext.data["MJD"])
                inside = (t >= lo) & (t < hi)
                bins = (t[inside] // bin_s * bin_s).astype(np.int64)
                if ext.name.startswith("CZT") and not live:
                    live.append(pd.Series(1.0, index=bins).groupby(level=0).sum())
                if name := band_of(ext.name, bands):
                    counts = pd.Series(ext.data["CTR"][inside].astype(float), index=bins).groupby(level=0).sum()
                    sums[name] = sums[name].add(counts, fill_value=0) if name in sums else counts
    frame = pd.DataFrame(sums).reindex(columns=list(bands)).fillna(0.0)
    frame["live_s"] = live[0] if live else 0.0
    return frame
