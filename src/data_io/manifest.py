import re
import zipfile
from pathlib import Path

import pandas as pd

SOLEXS_ZIP = re.compile(r"AL1_SLX_L1_(\d{8})_(v\d+\.\d+)\.zip$")
SOLEXS_MEMBER = re.compile(r"(SDD[12])/AL1_SOLEXS_\d{8}_SDD[12]_L1\.(lc|pi|gti)\.gz$")
HEL1OS_ZIP = re.compile(r"HLS_(\d{8}_\d{6})_(\d+)sec_lev1_(V\d+)\.zip$")
HEL1OS_DETECTORS = ("cdte1", "cdte2", "czt1", "czt2")


def classify_hel1os_member(filename: str) -> tuple[str, str | None] | None:
    name = Path(filename).stem
    detector = next((d for d in HEL1OS_DETECTORS if name.endswith(d)), None)
    if name.startswith("lightcurve_"):
        return "lc", detector
    if "_spectra_" in name:
        return "spec", detector
    if name.startswith("gti"):
        return "gti", detector
    if name in ("hk", "evt"):
        return name, None
    return None


def _files(zip_path: Path) -> list[zipfile.ZipInfo]:
    with zipfile.ZipFile(zip_path) as zf:
        return [i for i in zf.infolist() if not i.is_dir()]


def index_solexs(root: Path, base: Path) -> pd.DataFrame:
    rows = []
    for z in sorted(root.rglob("AL1_SLX_L1_*.zip")):
        date, version = SOLEXS_ZIP.search(z.name).groups()
        for info in _files(z):
            if m := SOLEXS_MEMBER.search(info.filename):
                rows.append(
                    {
                        "instrument": "solexs",
                        "zip_path": str(z.relative_to(base)),
                        "zip_size": z.stat().st_size,
                        "member": info.filename,
                        "detector": m[1],
                        "product": m[2],
                        "date": pd.Timestamp(date),
                        "version": version,
                    }
                )
    return pd.DataFrame(rows)


def index_hel1os(root: Path, base: Path) -> pd.DataFrame:
    rows = []
    for z in sorted(root.rglob("HLS_*.zip")):
        start, seconds, version = HEL1OS_ZIP.search(z.name).groups()
        start = pd.to_datetime(start, format="%Y%m%d_%H%M%S")
        for info in _files(z):
            if f"/{z.stem}/" not in info.filename:
                continue
            if kind := classify_hel1os_member(info.filename):
                product, detector = kind
                rows.append(
                    {
                        "instrument": "hel1os",
                        "zip_path": str(z.relative_to(base)),
                        "zip_size": z.stat().st_size,
                        "member": info.filename,
                        "detector": detector,
                        "product": product,
                        "dump_start": start,
                        "dump_stop": start + pd.Timedelta(seconds=int(seconds)),
                        "dump_s": int(seconds),
                        "version": version,
                        "pass_id": z.parent.name,
                    }
                )
    return pd.DataFrame(rows)


def select_solexs(man: pd.DataFrame) -> pd.DataFrame:
    days = man[["date", "zip_path", "version"]].drop_duplicates()
    return days.sort_values(["date", "version"]).groupby("date").tail(1).reset_index(drop=True)


def select_hel1os(man: pd.DataFrame) -> pd.DataFrame:
    dumps = man[["zip_path", "dump_start", "dump_stop", "dump_s", "version", "pass_id"]].drop_duplicates()
    dumps = dumps.assign(unprocessed=dumps.pass_id.str.startswith("UNP")).sort_values(
        ["dump_s", "unprocessed", "version"], ascending=[False, True, True]
    )
    owned: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    segments = []
    for d in dumps.itertuples():
        free, cursor = [], d.dump_start
        for a, b in owned:
            if b > cursor and a < d.dump_stop:
                if a > cursor:
                    free.append((cursor, a))
                cursor = max(cursor, b)
        if cursor < d.dump_stop:
            free.append((cursor, d.dump_stop))
        for a, b in free:
            if (b - a).total_seconds() >= 1:
                segments.append({"zip_path": d.zip_path, "seg_start": a, "seg_stop": b})
                owned.append((a, b))
        owned.sort()
    return pd.DataFrame(segments).sort_values("seg_start").reset_index(drop=True)
