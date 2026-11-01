import numpy as np
import pandas as pd

import config
from data_io import goes

START = pd.Timestamp("2023-11-01")


def main() -> None:
    raw, out = config.path("raw_goes"), config.path("interim")
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    nc = {(sat, p): goes.download(goes.ncei_path(sat, p), raw) for sat in ("g18", "g19") for p in ("avg1m", "flsum")}

    xrs = goes.xrs_1min(nc["g18", "avg1m"])[START:]
    g19 = goes.xrs_1min(nc["g19", "avg1m"]).reindex(xrs.index)
    use_g19 = xrs.xrsb.isna() & g19.xrsb.notna()
    xrs[use_g19] = g19[use_g19]
    xrs["source"] = np.select([use_g19, xrs.xrsb.notna()], ["g19", "g18"], "")
    xrs.to_parquet(out / "goes_xrs_1min.parquet")
    print(xrs.source.value_counts(normalize=True).round(4).to_dict())

    for sat, name in (("g18", "goes_flares"), ("g19", "goes19_flares")):
        flares = goes.flare_list(nc[sat, "flsum"], sat)
        flares = flares[flares.start >= START].reset_index(drop=True)
        flares.to_parquet(out / f"{name}.parquet", index=False)
        print(sat, len(flares), flares.goes_class.str[0].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
