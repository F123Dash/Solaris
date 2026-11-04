from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import config
from data_io import hel1os, solexs

BANDS = config.load("bands")


def solexs_day(zip_path: str) -> pd.DataFrame:
    members = MAN[(MAN.zip_path == zip_path) & (MAN.detector == "SDD2")].set_index("product").member
    cfg = BANDS["solexs"]
    return solexs.read_day(zip_path, members["lc"], members["pi"], cfg["pi_bands_keV"], cfg["glitch_max_cps"])


def solexs_month(month_and_zips: tuple[str, list[str]]) -> float:
    month, zip_paths = month_and_zips
    path = config.path("processed") / "solexs_1s" / f"{month}.parquet"
    key = {"zip_paths": zip_paths, "solexs": BANDS["solexs"]}  # a config change must reprocess too
    if path.exists():
        done = pd.read_parquet(path, columns=["counts"])
        if done.attrs.get("key") == key:
            return done.counts.notna().mean()
    frame = pd.concat(solexs_day(z) for z in zip_paths)
    frame.attrs["key"] = key
    frame.to_parquet(path)
    return frame.counts.notna().mean()


def hel1os_segment(segment: tuple[str, pd.Timestamp, pd.Timestamp]) -> pd.DataFrame:
    zip_path, start, stop = segment
    members = MAN[(MAN.zip_path == zip_path) & (MAN["product"] == "lc")].member.tolist()
    cfg = BANDS["hel1os"]
    return hel1os.read_segment(zip_path, members, start, stop, cfg["bands"], cfg["bin_s"])


MAN = pd.read_parquet(config.path("manifest") / "manifest.parquet")


def main() -> None:
    out = config.path("processed")
    (out / "solexs_1s").mkdir(parents=True, exist_ok=True)
    selected = pd.read_parquet(config.path("manifest") / "solexs_selected.parquet")
    segments = pd.read_parquet(config.path("manifest") / "hel1os_segments.parquet")

    months = selected.groupby(selected.date.dt.strftime("%Y-%m")).zip_path.apply(list)
    with ProcessPoolExecutor(4) as ex:
        valid = list(ex.map(solexs_month, months.items()))
        print(f"SoLEXS {len(months)} months, mean valid fraction {sum(valid) / len(valid):.1%}")
        bins = pd.concat(
            ex.map(
                hel1os_segment,
                segments[["zip_path", "seg_start", "seg_stop"]].itertuples(index=False, name=None),
                chunksize=8,
            )
        )
    bins = bins.groupby(level=0).sum()
    bins.index = pd.to_datetime(bins.index, unit="s").rename("time")
    bins.astype("float32").to_parquet(out / "hel1os_10s.parquet")
    print(f"HEL1OS {len(bins)} bins, live {bins.live_s.sum() / 86400:.0f} days")


if __name__ == "__main__":
    main()
