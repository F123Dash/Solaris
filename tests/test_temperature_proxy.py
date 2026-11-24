import numpy as np
import pandas as pd

import config

proxy = config.script("temperature_proxy.py")


def test_fit_recovers_line_and_peak_table_filters_weak_flares():
    index = pd.date_range("2025-01-01", periods=30, freq="1min")
    soft = pd.Series(100.0, index)
    hard = pd.Series(10 ** np.linspace(-1.5, -0.5, 30) * 100, index)
    goes = 10 ** (1.2 * np.log10(hard / soft) - 0.1)
    joint = pd.DataFrame(
        {"solexs_soft": soft, "solexs_hard": hard, "goes_xrsa": goes * 1e-5, "goes_xrsb": 1e-5}, index=index
    )
    events = pd.DataFrame({"peak": index[[5, 12, 20]].tz_localize("UTC")})
    table = proxy.peak_table(events, joint)
    slope, intercept = proxy.fit(table)
    assert abs(slope - 1.2) < 0.05
    assert proxy.score(table, slope, intercept)["pearson_r"] > 0.99
    assert proxy.peak_table(events, joint.assign(goes_xrsb=1e-8)).empty  # below C class
