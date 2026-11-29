import numpy as np
import pandas as pd
import pytest

from alerts import hysteresis
from features import build_features
from models.labels import make_labels
from models.metrics import best_threshold, skill


def test_hysteresis_needs_k_samples_and_holds_until_off():
    prob = [0.1, 0.6, 0.6, 0.4, 0.4, 0.1, 0.6, 0.1]
    assert hysteresis(prob, on=0.5, off=0.3, k=2).tolist() == [0, 0, 1, 1, 1, 0, 0, 0]
    assert hysteresis([0.6, np.nan, np.nan, 0.1], 0.5, 0.3).tolist() == [1, 1, 1, 0]  # NaN holds the state
    with pytest.raises(ValueError):
        hysteresis(prob, on=0.3, off=0.5)


def flares(rows):
    return pd.DataFrame(rows, columns=["start", "end", "peak_flux"]).astype(
        {"start": "datetime64[ns]", "end": "datetime64[ns]"}
    )


def test_labels_horizon_persistence_and_long_flare_mask():
    # A long M flare 02:00-06:00 contains a short M flare 03:00-03:10; a C flare is ignored for min_class M.
    f = flares(
        [
            ("2024-01-01 02:00", "2024-01-01 06:00", 2e-5),
            ("2024-01-01 03:00", "2024-01-01 03:10", 1.5e-5),
            ("2024-01-01 08:00", "2024-01-01 08:20", 2e-6),
        ]
    )
    t = pd.DatetimeIndex(["2024-01-01 01:40", "2024-01-01 04:00", "2024-01-01 06:20", "2024-01-01 07:50"])
    y, usable, persistence = make_labels(t, f, 30, "M")
    assert y.tolist() == [True, False, False, False]
    # 04:00 is after the short flare ended but inside the long one: the running maximum keeps it masked
    assert usable.tolist() == [True, False, True, True]
    assert persistence.tolist() == [False, False, False, False]
    assert make_labels(pd.DatetimeIndex(["2024-01-01 06:20"]), f, 30, "M")[2].tolist() == [False]
    assert make_labels(pd.DatetimeIndex(["2024-01-01 07:50"]), f, 30, "C")[0].tolist() == [True]
    assert make_labels(pd.DatetimeIndex(["2024-01-01 06:20"]), f, 30, "C")[2].tolist() == [False]
    assert make_labels(pd.DatetimeIndex(["2024-01-01 02:20"]), f, 30, "C")[2].tolist() == [True]


def test_skill_scores():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0], bool)
    pred = np.array([1, 0, 1, 0, 0, 0, 0, 0], bool)
    out = skill(y, pred, prob=np.where(pred, 0.9, 0.1), climatology=0.25)
    assert out["tss"] == pytest.approx(0.5 - 1 / 6)
    assert out["hss"] == pytest.approx(2 * (1 * 5 - 1 * 1) / ((2 * 6) + (2 * 6)))
    assert out["bss"] < 0.5 and out["brier"] == pytest.approx((2 * 0.01 + 0.81 + 0.81 + 0.01 * 4) / 8)
    assert best_threshold(y, np.array([0.9, 0.8, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1])) > 0.2


def joint_frame(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-03-01", periods=n, freq="1min")
    rate = 50 + 20 * rng.random(n) + 3000 * np.exp(-(((np.arange(n) - 2000) / 40) ** 2))
    frame = pd.DataFrame(index=index)
    frame["solexs_counts"] = rate * 60
    frame["solexs_soft"], frame["solexs_hard"] = rate * 40, rate * 6
    frame["solexs_valid_s"] = 60.0
    frame.loc[frame.index[500:520], ["solexs_valid_s", "solexs_counts"]] = [0.0, np.nan]
    for band in "LMHP":
        frame[f"hel1os_{band}"] = rng.poisson(20, n).astype(float)
    frame["solexs_compressed"] = False
    frame["sep_detected"] = False
    frame["cdte_epoch"] = 0
    return frame


def test_features_are_causal():
    """Features at t from a frame cut at t equal the features from the full frame: no look-ahead."""
    frame = joint_frame()
    full = build_features(frame)
    for cut in (700, 1600, 2050, 2900):
        part = build_features(frame.iloc[: cut + 1])
        pd.testing.assert_series_equal(part.iloc[-1], full.iloc[cut], check_names=False)


def test_features_reject_irregular_grid():
    frame = joint_frame(50)
    with pytest.raises(ValueError):
        build_features(frame.drop(frame.index[10]))


def test_tcn_sees_whole_window_and_nothing_later():
    torch = pytest.importorskip("torch")
    import config

    tcn = config.script("forecast_tcn.py")
    model = tcn.TCN(3).eval()
    table = torch.randn(200, 3)
    rows = np.array([100])
    base = model(tcn.windows(table, rows))
    later, first, before = table.clone(), table.clone(), table.clone()
    later[101:] += 5  # after t: no effect
    first[100 - tcn.WINDOW + 1] += 5  # oldest minute in the window: has an effect
    before[: 100 - tcn.WINDOW + 1] += 5  # older than the window: no effect
    with torch.no_grad():
        assert torch.equal(model(tcn.windows(later, rows)), base)
        assert not torch.equal(model(tcn.windows(first, rows)), base)
        assert torch.equal(model(tcn.windows(before, rows)), base)


def test_alert_flares_lead_and_empty():
    from alerts import alert_flares

    grid = pd.date_range("2024-10-03 12:00", periods=60, freq="1min")
    alert = pd.Series(grid >= grid[10], index=grid)
    flares = pd.DataFrame({"start": [grid[20]], "peak": [grid[30]], "goes_class": ["M1.0"]})
    out = alert_flares(alert, flares, pd.Series(dtype="datetime64[ns]"), 30)
    assert out.caught.iloc[0] and out.lead_min.iloc[0] == 20 and out.alert_before_start.iloc[0]
    assert list(alert_flares(alert, flares.iloc[:0], pd.Series(dtype=float), 30).columns)[3] == "lead_min"
