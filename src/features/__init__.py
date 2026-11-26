import numpy as np
import pandas as pd

from config import load


def build_features(joint: pd.DataFrame) -> pd.DataFrame:
    """Causal features on the 1-minute grid: every value at t uses rows <= t only (tests/test_forecast.py)."""
    if not (joint.index.diff()[1:] == pd.Timedelta("1min")).all():
        raise ValueError("joint frame must be a regular, increasing 1-minute grid")
    ok = joint.solexs_valid_s >= load("detector")["sxr"]["min_valid_s"]
    counts = joint.solexs_counts.where(ok)
    log = np.log10(counts.clip(lower=1))
    now = log.rolling(3, min_periods=2).mean()
    background = np.log10(counts.rolling(1440, min_periods=120).quantile(0.2).clip(lower=1))
    soft, hard = (joint[f"solexs_{b}"].where(ok).rolling(5, min_periods=3).sum() for b in ("soft", "hard"))
    hardness = np.log10((hard + 1) / (soft + 1))
    hel = {b: np.log10(1 + joint[f"hel1os_{b}"].rolling(5, min_periods=3).mean()) for b in "LMHP"}
    return pd.DataFrame(
        {
            "log_rate": now,
            "excess": now - background,
            "rise_5": now - now.shift(5),
            "rise_15": now - now.shift(15),
            "std_15": log.rolling(15, min_periods=8).std(),
            "max_60": log.rolling(60, min_periods=30).max(),
            "max_360": log.rolling(360, min_periods=120).max(),
            "max_1440": log.rolling(1440, min_periods=360).max(),
            "background": background,
            "hardness": hardness,
            "hardness_rise": hardness - hardness.shift(15),
            "hardness_max_60": hardness.rolling(60, min_periods=30).max(),
            "hel_L": hel["L"],
            "hel_M": hel["M"],
            "hel_H": hel["H"],
            "hel_P": hel["P"],
            "hel_M_max_60": hel["M"].rolling(60, min_periods=30).max(),
            "coverage_60": ok.astype(float).rolling(60, min_periods=1).mean(),
            "compressed_60": joint.solexs_compressed.astype(float).rolling(60, min_periods=1).max(),
            "sep_flag": joint.sep_detected.astype(float),
            "cdte_epoch": joint.cdte_epoch.astype(float),
        }
    )
