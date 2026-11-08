import pandas as pd

from config import load, path
from detect.classify import estimate_class
from detect.sxr import detect

if __name__ == "__main__":
    joint = pd.read_parquet(
        path("processed") / "joint_1min.parquet", columns=["solexs_counts", "solexs_valid_s", "solexs_compressed"]
    )
    events = detect(joint)
    compressed_from = load("bands")["solexs"]["compressed_from_cps"]
    events["goes_class_est"], events["class_uncertainty_dex"] = zip(
        *(estimate_class(rate, rate >= compressed_from) for rate in events.peak_rate), strict=True
    )
    for column in ("start", "peak", "end", "trigger_time"):
        events[column] = events[column].dt.tz_localize("UTC")
    out = path("catalogue")
    out.mkdir(parents=True, exist_ok=True)
    events.to_parquet(out / "sxr_events.parquet", index=False)
    print(f"{len(events)} SXR events -> {out / 'sxr_events.parquet'}")
    print(events.goes_class_est.str[0].value_counts().to_dict())
