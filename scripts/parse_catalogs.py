import re
import subprocess

import pandas as pd

from config import ROOT, path

HXR_PDF = ROOT / "Level2-Product_HEL1OS_HardXRay_40-150keV_FlareCatalog.pdf"

TIME = r"(\d{2}:\d{2}:\d{2})"
NUMBER = r"([\d.]+(?:×10[\d⁰¹²³⁴⁵⁶⁷⁸⁹]+)?)"
ROW = re.compile(
    r"^\s*(?:\d\s+)?(\d{1,3})\s+(\d{4}-\d{2}-\d{2})\s+(\d{5})\s+([ABCMX][\d.]+)\s+"
    + rf"{TIME}\s+{TIME}\s+(\d+)\s+([\d.]+)\s+{TIME}\s+{TIME}\s+{TIME}\s+{NUMBER}\s+{TIME}\s+{TIME}\s+{TIME}\s*$"
)
SUPERSCRIPT_DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")

SEP_ROWS = [
    (1, "2024-07-31 18:56", "2024-08-01 21:04", 1.09, "M6.0"),
    (2, "2024-09-01 18:36", "2024-09-05 12:57", 3.76, "M5.5"),
    (3, "2024-09-14 20:06", "2024-09-19 12:48", 4.70, "X4.5"),
    (4, "2024-10-09 03:21", "2024-10-12 17:09", 3.58, "X1.8"),
    (5, "2024-10-26 08:32", "2024-10-31 22:30", 5.58, "M9.5"),
    (6, "2024-11-21 18:32", "2024-11-22 19:52", 1.06, ""),
    (7, "2024-12-21 08:15", "2024-12-23 14:50", 2.27, ""),
    (8, "2025-01-04 21:29", "2025-01-05 09:58", 0.52, "C7.6"),
    (9, "2025-02-24 22:14", "2025-02-26 04:54", 1.28, "M3.9"),
    (10, "2025-03-30 12:29", "2025-04-03 20:13", 4.32, "X1.1"),
    (11, "2025-05-31 11:47", "2025-06-01 19:02", 1.30, "M8.2"),
    (12, "2025-08-22 17:43", "2025-08-30 11:45", 7.75, ""),
    (13, "2025-11-10 09:53", "2025-11-15 10:51", 5.04, "X1.2;X5.1;X4.0"),
]


def parse_number(s: str) -> float:
    if "×10" in s:
        m, e = s.split("×10")
        return round(float(m) * 10 ** int(e.translate(SUPERSCRIPT_DIGITS)), 3)
    return float(s)


def time_after(date: pd.Timestamp, hms: str, ref: pd.Timestamp | None = None) -> pd.Timestamp:
    t = date + pd.Timedelta(hms)
    if ref is not None and t < ref - pd.Timedelta(hours=12):
        t += pd.Timedelta(days=1)
    return t


def parse_hxr() -> pd.DataFrame:
    text = subprocess.run(
        ["pdftotext", "-layout", str(HXR_PDF), "-"], capture_output=True, text=True, check=True
    ).stdout
    rows = []
    for line in text.splitlines():
        m = ROW.match(line)
        if not m:
            continue
        g = m.groups()
        d = pd.Timestamp(g[1])
        goes_start = time_after(d, g[12])
        czt_start = time_after(d, g[4], goes_start)
        cdte_start = time_after(d, g[8], goes_start)
        rows.append(
            dict(
                no=int(g[0]),
                noaa_ar=int(g[2]),
                goes_class=g[3],
                czt_start=czt_start,
                czt_end=time_after(d, g[5], czt_start),
                czt_duration_s=int(g[6]),
                czt_fluence_cts_cm2=float(g[7]),
                cdte_start=cdte_start,
                cdte_peak=time_after(d, g[9], cdte_start),
                cdte_end=time_after(d, g[10], cdte_start),
                cdte_fluence_cts_cm2=parse_number(g[11]),
                goes_start=goes_start,
                goes_peak=time_after(d, g[13], goes_start),
                goes_end=time_after(d, g[14], goes_start),
            )
        )
    df = pd.DataFrame(rows)
    assert len(df) == 120 and (df.no == range(1, 121)).all(), "row parse mismatch"
    dur = (df.czt_end - df.czt_start).dt.total_seconds()
    assert (dur == df.czt_duration_s).all(), df[dur != df.czt_duration_s]
    return df


def parse_sep() -> pd.DataFrame:
    df = pd.DataFrame(SEP_ROWS, columns=["event", "start", "end", "duration_days", "assoc_flare_class"])
    df["start"], df["end"] = pd.to_datetime(df.start), pd.to_datetime(df.end)
    got = (df.end - df.start).dt.total_seconds() / 86400
    assert ((got - df.duration_days).abs() < 0.01).all(), df[(got - df.duration_days).abs() >= 0.01]
    return df


if __name__ == "__main__":
    out = path("reference")
    out.mkdir(parents=True, exist_ok=True)
    hxr, sep = parse_hxr(), parse_sep()
    hxr.to_csv(out / "hel1os_hxr_flares.csv", index=False)
    sep.to_csv(out / "hel1os_sep_intervals.csv", index=False)
    print(f"{len(hxr)} HXR flares, {len(sep)} SEP intervals -> {out}")
    print(hxr.goes_class.str[0].value_counts().to_dict())
