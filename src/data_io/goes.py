from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr
from tqdm import tqdm

NCEI = "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes"
MISSION_START = {"g18": "20220617", "g19": "20240920"}
LAST_DAY = "20261011"
CLASS_SCALE = {"A": 1e-8, "B": 1e-7, "C": 1e-6, "M": 1e-5, "X": 1e-4}


def ncei_path(sat: str, product: str) -> str:
    name = f"sci_xrsf-l2-{product}_{sat}_s{MISSION_START[sat]}_e{LAST_DAY}_v2-2-1.nc"
    return f"goes{sat[1:]}/l2/data/xrsf-l2-{product}_science/{name}"


def download(rel: str, dest_dir: Path, retries: int = 8) -> Path:
    url, dest = f"{NCEI}/{rel}", dest_dir / Path(rel).name
    size = int(requests.head(url, timeout=60).headers["Content-Length"])
    if dest.exists() and dest.stat().st_size == size:
        return dest
    partial = dest.with_suffix(".part")
    for _ in range(retries):
        have = partial.stat().st_size if partial.exists() else 0
        if have == size:
            break
        try:
            with requests.get(url, headers={"Range": f"bytes={have}-"}, stream=True, timeout=60) as r:
                r.raise_for_status()
                with (
                    open(partial, "ab" if r.status_code == 206 else "wb") as f,
                    tqdm(total=size, initial=have if r.status_code == 206 else 0, unit="B", unit_scale=True) as bar,
                ):
                    for chunk in r.iter_content(1 << 20):
                        bar.update(f.write(chunk))
        except requests.RequestException as e:
            print(f"retrying {dest.name}: {e.__class__.__name__}")
    if partial.stat().st_size != size:
        raise RuntimeError(f"incomplete download: {dest.name}")
    return partial.rename(dest)


def xrs_1min(path: Path) -> pd.DataFrame:
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        good_a, good_b = ds.xrsa_flag.values == 0, ds.xrsb_flag.values == 0
        return pd.DataFrame(
            {
                "xrsa": np.where(good_a, ds.xrsa_flux.values, np.nan),
                "xrsb": np.where(good_b, ds.xrsb_flux.values, np.nan),
            },
            index=pd.DatetimeIndex(ds.time.values, name="time"),
        ).astype("float32")


def flare_list(path: Path, sat: str) -> pd.DataFrame:
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        phases = pd.DataFrame(
            {
                "flare_id": ds.flare_id.values.astype("int64"),
                "status": ds.status.values.astype(str),
                "time": ds.time.values,
                "flux": ds.xrsb_flux.values,
                "background": ds.background_flux.values,
                "goes_class": ds.flare_class.values.astype(str),
            }
        )
    times = phases.pivot_table(index="flare_id", columns="status", values="time", aggfunc="first")
    peaks = phases[phases.status == "EVENT_PEAK"].drop_duplicates("flare_id").set_index("flare_id")
    flares = pd.DataFrame(
        {
            "start": times["EVENT_START"],
            "peak": times["EVENT_PEAK"],
            "end": times["EVENT_END"],
            "goes_class": peaks.goes_class,
            "peak_flux": peaks.flux,
            "background_flux": peaks.background,
        }
    )
    flares = flares.dropna(subset=["start", "peak"]).sort_values("start").reset_index()
    latest_end = flares.peak + pd.Timedelta("60min")
    next_start = flares.start.shift(-1).fillna(latest_end)
    flares["end_imputed"] = flares.end.isna()
    flares["end"] = flares.end.fillna(np.minimum(next_start, latest_end))
    flares["satellite"] = sat
    return flares


def class_to_flux(goes_class: pd.Series) -> pd.Series:
    return goes_class.str[0].map(CLASS_SCALE) * goes_class.str[1:].astype(float)


def flux_to_class(flux: float) -> str:
    """GOES class of a 0.1-0.8 nm flux (W/m²), e.g. 3.2e-6 -> 'C3.2'. Below A1.0 reads as A0.x."""
    letter = next((k for k in "XMCB" if flux >= CLASS_SCALE[k]), "A")
    return f"{letter}{flux / CLASS_SCALE[letter]:.1f}"


SWPC_XRAYS = "https://services.swpc.noaa.gov/json/goes/primary/xrays-1-day.json"


def swpc_long(records: list[dict]) -> pd.Series:
    """Long-channel (0.1-0.8 nm) flux from a SWPC real-time JSON list, indexed by naive UTC minute."""
    frame = pd.DataFrame([r for r in records if isinstance(r, dict) and r.get("energy") == "0.1-0.8nm"])
    if frame.empty:
        return pd.Series(dtype=float, name="flux")
    flux = pd.to_numeric(frame["flux"], errors="coerce")
    index = pd.to_datetime(frame["time_tag"], utc=True, errors="coerce").dt.tz_convert(None)
    out = pd.Series(flux.to_numpy(), index=index, name="flux")
    return out[out.index.notna() & (out > 0)].sort_index()
