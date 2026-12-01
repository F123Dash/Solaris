import pandas as pd
import pytest

import config
from detect import Event
from viz.replay import hxr_countdown, latency, load_inputs, replay

T = pd.Timestamp("2024-10-03 12:10")
HAVE_DATA = (config.path("processed") / "predictions_30min.parquet").exists()


def test_banner_levels():
    from alerts import banner

    assert banner(None, False, 0.0) == ("green", "Quiet")
    assert banner(None, True, 0.62) == ("amber", "Forecast alert: P(M+ in 30 min) = 0.62")
    # an open flare wins over the forecast alert; 20 000 c/s is above the compression limit
    level, text = banner(Event(T, T, 20000.0, 50.0, T), True, 0.9)
    assert level == "red" and text.endswith("(compressed, ±17 %)") and text.split()[3][0] == "X"
    assert banner(Event(T, T, 200.0, 50.0, T), False, 0.0)[1].endswith("(±9 %)")


def test_latency_matches_nearest_goes_flare():
    events = pd.DataFrame(
        {"start": [T], "peak": [T + pd.Timedelta("8min")], "trigger_time": [T + pd.Timedelta("4min")]}
    )
    goes = pd.DataFrame(
        {
            "start": [T - pd.Timedelta("1h"), T],
            "peak": [T - pd.Timedelta("50min"), T + pd.Timedelta("9min")],
            "end": [T - pd.Timedelta("40min"), T + pd.Timedelta("20min")],
            "goes_class": ["C1.0", "X1.0"],
        }
    )
    out = latency(events, goes)
    assert out.goes_class.tolist() == ["X1.0"] and out.lag_min.tolist() == [4.0]


def test_hxr_countdown_window_and_causality():
    hxr = pd.DataFrame({"start": [T], "trigger_time": [T + pd.Timedelta("40s")]})
    assert hxr_countdown(hxr, T) is None  # not triggered yet
    trigger, window = hxr_countdown(hxr, T + pd.Timedelta("1min"))
    assert trigger == T + pd.Timedelta("40s") and window[1] == T + pd.Timedelta("4.1min")
    assert hxr_countdown(hxr, T + pd.Timedelta("13min")) is None  # past the 90 % bound


@pytest.mark.skipif(not HAVE_DATA, reason="forecast outputs not built")
def test_replay_acceptance_days_and_causality():
    joint, predictions, params, goes = load_inputs()
    day = pd.Timestamp("2024-10-03")
    states, events = replay(joint, predictions, params, day, day + pd.Timedelta("1D"))
    assert (states.loc["2024-10-03 12:13":"2024-10-03 12:18"].level == "red").all()  # red from the nowcast trigger on
    flare = states.loc["2024-10-03 12:16":"2024-10-03 12:18"]  # once the rate passes the compression limit
    assert flare.text.str.contains(r"X\d.* \(compressed, ±17 %\)").all()
    early, _ = replay(joint, predictions, params, day, pd.Timestamp("2024-10-03 12:30"))
    pd.testing.assert_frame_equal(early, states.loc[: early.index[-1]])  # nothing after t changes the state at t

    day = pd.Timestamp("2024-09-14")
    states, events = replay(joint, predictions, params, day, day + pd.Timedelta("1D"))
    assert states.sep.any()
    assert (events.peak - pd.Timestamp("2024-09-14 15:29")).abs().min() <= pd.Timedelta("3min")
    assert states.loc["2024-09-14 15:20":"2024-09-14 15:29"].text.str.contains("X").any()
