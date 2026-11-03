import pandas as pd

import config
from clean import sep
from clean.intervals import to_mask

BANDS = config.load("bands")
HEL1OS_BANDS = list(BANDS["hel1os"]["bands"])


def solexs_1min() -> pd.DataFrame:
    months = sorted((config.path("processed") / "solexs_1s").glob("*.parquet"))
    per_month = []
    for path in months:
        seconds = pd.read_parquet(path)
        minute = seconds.resample("1min")
        frame = minute.mean().add_prefix("solexs_")
        frame["solexs_valid_s"] = minute.counts.count()
        per_month.append(frame)
    return pd.concat(per_month)


def hel1os_1min() -> pd.DataFrame:
    sums = pd.read_parquet(config.path("processed") / "hel1os_10s.parquet").resample("1min").sum()
    live = sums.live_s.where(sums.live_s > 0)
    rates = sums[HEL1OS_BANDS].div(live, axis=0).add_prefix("hel1os_")
    rates["hel1os_live_s"] = sums.live_s
    return rates


def main() -> None:
    interim, reference = config.path("interim"), config.path("reference")
    goes = pd.read_parquet(interim / "goes_xrs_1min.parquet")[["xrsa", "xrsb"]].add_prefix("goes_")
    flares = pd.read_parquet(interim / "goes_flares.parquet")
    joint = pd.concat([solexs_1min(), hel1os_1min(), goes], axis=1).sort_index()
    joint = joint.loc[: joint.index[joint.hel1os_live_s.notna() | joint.solexs_valid_s.notna()].max()]

    detected = sep.detect(joint.hel1os_P, flares)
    detected.to_parquet(interim / "sep_detected.parquet", index=False)
    catalogue = pd.read_csv(reference / "hel1os_sep_intervals.csv", parse_dates=["start", "end"])
    joint["sep_catalogue"] = to_mask(catalogue, joint.index)
    joint["sep_detected"] = to_mask(detected, joint.index)
    joint["solexs_compressed"] = joint.solexs_counts >= BANDS["solexs"]["compressed_from_cps"]
    joint["cdte_epoch"] = (joint.index >= BANDS["hel1os"]["cdte_threshold_lowered"]).astype("int8")

    joint.astype({c: "float32" for c in joint.columns if joint[c].dtype == "float64"}).to_parquet(
        config.path("processed") / "joint_1min.parquet"
    )
    print(f"{len(joint)} minutes, {len(detected)} SEP intervals detected")
    print(joint.notna().mean().round(3).to_string())


if __name__ == "__main__":
    main()
