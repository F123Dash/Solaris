"""Solaris dashboard: `streamlit run src/viz/app.py`, from the repo root so `.streamlit/` applies.

Views: Replay and Archive of one day, Forecast, Live GOES and Terms. Figures and the day report live in
`figures.py`; data loading and the causal replay in `replay.py`. This file only lays out the page.
"""

import os
from datetime import time, timedelta
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

import config
from data_io.goes import SWPC_XRAYS, flux_to_class, swpc_long
from viz import figures as fg
from viz.replay import (
    HORIZONS,
    fine_data,
    hxr_countdown,
    load_forecasts,
    load_hxr,
    load_inputs,
    load_master,
    replay,
)

LAMP = {"green": ("#0b0805", "#d8c6a8"), "amber": ("#7a450c", "#fff4e2"), "red": ("#ffc76e", "#120b04")}
DETAIL_MAX = pd.Timedelta("6h")
PLOT_CONFIG = {"modeBarButtonsToRemove": ["toImage", "lasso2d"], "displaylogo": False}
SPEEDS = [1, 2, 5, 10, 30, 60, 120]  # minutes of data per second of playback
TICK = 0.25  # s between playback frames; each frame costs ~0.15 s to build
TERMS = Path(__file__).with_name("terms.md")
PANEL_NAMES = {
    "solexs": "SoLEXS rate", "hel1os": "HEL1OS counts", "hardness": "Hardness", "forecast_30min": "30 min forecast",
    "detail_solexs": "SoLEXS 1 s", "detail_hel1os": "HEL1OS 10 s", "forecast_C": "P(C+)", "forecast_M": "P(M+)",
    "goes_live": "GOES live",
}  # fmt: skip


def data_files() -> list[Path]:
    """What the replay, archive and forecast views read; the master catalogue is optional."""
    processed = ["joint_1min", *(f"predictions_{h}min" for h in HORIZONS)]
    return [
        *(config.path("processed") / f"{name}.parquet" for name in processed),
        config.path("interim") / "goes_flares.parquet",
        config.path("catalogue") / "hxr_events.parquet",
    ]


@st.cache_data(show_spinner="Loading data")
def inputs():
    return load_inputs()


@st.cache_data(show_spinner="Replaying the day through the detector")
def run(day: str):
    joint, predictions, params, goes = inputs()
    start = pd.Timestamp(day)
    return replay(joint, predictions, params, start, start + pd.Timedelta("1D"))


@st.cache_data
def forecasts() -> pd.DataFrame:
    return load_forecasts()


@st.cache_data
def hxr_events() -> pd.DataFrame:
    return load_hxr()


@st.cache_data
def master_table() -> pd.DataFrame | None:
    return load_master()


@st.cache_data(ttl=60, show_spinner=False)
def goes_live() -> pd.Series:
    response = requests.get(SWPC_XRAYS, timeout=10)
    response.raise_for_status()
    return swpc_long(response.json())


def chart(fig, name: str, keys, panels, **kwargs):
    """Show the dark screen figure; a popover offers one white research PNG per graph, rendered only on click."""
    event = st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG, **kwargs)
    with st.popover("Download PNGs"):
        st.caption("White, research-style figures, one per graph, about 3000 px wide.")
        for key in keys:
            st.download_button(
                PANEL_NAMES[key],
                data=lambda key=key: fg.png(panels()[key]),
                file_name=f"{name}_{key}.png",
                mime="image/png",
                on_click="ignore",
                key=f"png-{name}-{key}",
            )
    return event


def lamp(upto, level, text, hxr):
    bg, fg_ = LAMP[level]
    count = hxr_countdown(hxr, upto)
    if count is not None:
        trigger, window = count
        due = (window[1] - upto) / pd.Timedelta("1min")
        text += (f" · HXR trigger {trigger:%H:%M:%S}: SXR peak {'in about ' + f'{due:.0f} min' if due > 0 else 'due'}"
                 f" ({window[0]:%H:%M}-{window[2]:%H:%M}, 10-90 %)")  # fmt: skip
    p = forecasts().reindex([upto]).iloc[0]
    odds = " · ".join(f"{h} min C+ {p[f'p_C_{h}']:.2f} M+ {p[f'p_M_{h}']:.2f}" for h in HORIZONS)
    st.markdown(
        f"<div style='background:{bg};color:{fg_};padding:10px 14px;border:1px solid #c7771a;font-size:15px;"
        f"font-weight:700'>{upto:%Y-%m-%d %H:%M} UTC · {text}<div style='font-weight:400;font-size:12px;"
        f"margin-top:4px'>Chance of a flare starting within {odds}</div></div>",
        unsafe_allow_html=True,
    )


def advance(speed: int) -> None:
    """Move the replay clock by speed × TICK minutes, carrying the fraction so slow speeds keep their pace."""
    st.session_state.carry = st.session_state.get("carry", 0.0) + speed * TICK
    step, st.session_state.carry = divmod(st.session_state.carry, 1)
    minute = st.session_state.pos.hour * 60 + st.session_state.pos.minute + int(step)
    st.session_state.pos = time(*divmod(min(minute, 1439), 60))


def day_page(day, mode, speed, states, events):
    data, hxr = inputs(), hxr_events()
    if mode == "Replay":
        if st.session_state.playing:
            advance(speed)
        pos = st.slider("Time (UTC)", time(0, 0), time(23, 59), step=timedelta(minutes=1), key="pos")
        upto = day + pd.Timedelta(hours=pos.hour, minutes=pos.minute)
        if st.session_state.playing and pos == time(23, 59):
            st.session_state.playing = False
            st.rerun()
    else:
        upto = day + pd.Timedelta("23h59min")
    level, text = states.loc[:upto].iloc[-1][["level", "text"]]
    lamp(upto, level, text, hxr)
    st.caption("Drag across the plot to open that stretch at full resolution below (1 s SoLEXS, 10 s HEL1OS).")
    event = chart(
        fg.day_figure(data, day, upto, events, states, hxr),
        f"solaris_{upto:%Y%m%d_%H%M}",
        ("solexs", "hel1os", "hardness", "forecast_30min"),
        lambda: fg.day_panels(data, day, upto, events, states, hxr),
        on_select="rerun",
        selection_mode="box",
        key=f"day-{day:%Y%m%d}",
    )
    boxes = event.selection.get("box", []) if event else []
    if boxes:
        a, b = sorted(pd.Timestamp(x) for x in boxes[0]["x"])
        a, b = max(a, day), min(b, upto + pd.Timedelta("1min"), a + DETAIL_MAX)  # never past the replay clock
        solexs, hel1os = fine_data(a, b)
        st.caption(f"{a:%H:%M:%S}-{b:%H:%M:%S} UTC at full resolution. The pale line is every 1 s reading; "
                   "the bold line is its 10 s mean. Nothing here is interpolated.")  # fmt: skip
        if len(solexs):
            chart(fg.detail_figure(solexs, hel1os), f"solaris_detail_{a:%Y%m%d_%H%M%S}",
                  ("detail_solexs", "detail_hel1os"), lambda: fg.detail_panels(solexs, hel1os))  # fmt: skip
        else:
            st.info("No 1 s SoLEXS data stored for this stretch.")

    gday, leads = fg.goes_leads(day, upto, events, states, data[3])
    left, right = st.columns(2)
    left.caption("GOES flares that have ended: when we flagged them, and how early the forecast alert came on")
    left.dataframe(leads[["goes_class", "goes_start", "nowcast_trigger", "nowcast_lag_min", "lead_min"]],
                   hide_index=True)  # fmt: skip
    master = master_table()
    if master is not None:
        right.caption("Master catalogue rows triggered so far; hxr_lead_min = SXR peak − HXR start")
        rows = master[
            (master.trigger_time >= day.tz_localize("UTC")) & (master.trigger_time <= upto.tz_localize("UTC"))
        ]
        rows = rows.assign(hxr_lead_min=(rows.sxr_peak - rows.hxr_start).dt.total_seconds() / 60)
        cols = ["trigger_time", "detected_by", "goes_class_est", "class_uncertainty_dex", "compressed", "sep_flag"]
        right.dataframe(rows.sort_values("trigger_time", ascending=False)[cols + ["hxr_lead_min"]], hide_index=True)


SPLIT_NOTE = {
    "train": "This day is in the training period (Jul 2024 - Aug 2025). The curves are out-of-fold: each block of "
    "days was predicted by a model trained without it, but its calibration still saw these days.",
    "val": "This day is in the validation period (Sep 2025 - Feb 2026), which picked the model and the alert "
    "thresholds. The model never trained on it.",
    "test": "This day is in the test period (Mar - Oct 2026). Nothing was tuned on it; the scores below come from "
    "this period.",
}


def forecast_page(day):
    probs, goes = forecasts(), inputs()[3]
    split = probs.loc[day : day + pd.Timedelta("1D"), "split"].dropna()
    if split.empty:
        st.info("No forecast for this day: forecasts run from 1 Jul 2024 to 10 Oct 2026, with 48 h gaps "
                "between the training, validation and test periods.")  # fmt: skip
        return
    st.caption(SPLIT_NOTE[split.iloc[0]] + " Triangles mark GOES flare starts.")
    chart(
        fg.forecast_figure(probs, goes, day, day + pd.Timedelta("23h59min")),
        f"solaris_forecast_{day:%Y%m%d}",
        ("forecast_C", "forecast_M"),
        lambda: fg.forecast_panels(probs, goes, day),
    )

    metrics = pd.read_csv(config.ROOT / "reports/forecast/test_metrics.csv")
    keep = metrics[metrics.model.isin(["climatology", "persistence", "lightgbm"])]
    table = keep.pivot_table(index=["class", "horizon_min"], columns="model", values=["tss", "bss"])
    table.columns = [f"{m} {s.upper()}" for s, m in table.columns]
    base = keep.groupby(["class", "horizon_min"]).base_rate.first().rename("base rate")
    st.caption("Test period scores (scored once). TSS: 0 = no skill, 1 = perfect. BSS: improvement in Brier score "
               "over always forecasting the base rate.")  # fmt: skip
    st.dataframe(pd.concat([base, table], axis=1).round(3), width="stretch")
    alerts = config.ROOT / "reports/final/alerts_test.csv"
    if alerts.exists():
        cols = {"class": "class", "horizon_min": "horizon min", "on": "alert on at", "tpr": "flares caught",
                "lead_median_min": "median lead min", "false_alarms_per_day": "false alarms per day",
                "alert_time_fraction": "share of time alert is on"}  # fmt: skip
        st.caption("The alerts on the test period: an alert switches on at the threshold and holds until the "
                   "probability drops below a lower one.")  # fmt: skip
        st.dataframe(pd.read_csv(alerts)[list(cols)].rename(columns=cols).round(3), hide_index=True, width="stretch")


def live_page():
    st.caption("NOAA SWPC real-time GOES X-ray flux, last 24 h, refreshed every minute. Aditya-L1 data is not "
               "live: SoLEXS and HEL1OS files reach PRADAN about a day after downlink, so the nowcast detector and "
               "the forecast model, which both read SoLEXS and HEL1OS, cannot run on this feed.")  # fmt: skip

    @st.fragment(run_every=60)
    def body():
        try:
            flux = goes_live()
        except (requests.RequestException, ValueError) as err:
            st.warning(f"Could not reach NOAA SWPC ({type(err).__name__}). The rest of the app works offline.")
            return
        if flux.empty:
            st.warning("NOAA SWPC answered, but with no 0.1-0.8 nm readings.")
            return
        now, cls = flux.index[-1], flux_to_class(flux.iloc[-1])
        bg, ink = fg.RUNGS[cls[0]], "#120b04" if cls[0] in "MX" else fg.INK
        age = (pd.Timestamp.now(tz="UTC").tz_convert(None) - now) / pd.Timedelta("1min")
        st.markdown(
            f"<div style='background:{bg};color:{ink};padding:10px 14px;border:1px solid #c7771a;font-size:15px;"
            f"font-weight:700'>GOES now: {cls} at {now:%Y-%m-%d %H:%M} UTC ({age:.0f} min ago) · 24 h peak "
            f"{flux_to_class(flux.max())} at {flux.idxmax():%H:%M}</div>",
            unsafe_allow_html=True,
        )
        chart(fg.live_figure(flux), f"solaris_goes_{now:%Y%m%d_%H%M}", ("goes_live",), lambda: fg.live_panels(flux))

    body()


def report_button(slot, day):
    states, events = run(f"{day:%Y-%m-%d}")
    slot.download_button(
        "Day report",
        data=lambda: fg.day_report(inputs(), forecasts(), day, events, states, hxr_events(), master_table()),
        file_name=f"solaris_report_{day:%Y%m%d}.pdf",
        mime="application/pdf",
        on_click="ignore",
        width="stretch",
        help="The whole day as a PDF: every value with its meaning, white figures, event tables and terms.",
    )


def main():
    st.set_page_config(
        page_title="Solaris",
        page_icon=str(config.ROOT / "assets/logo.png"),
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.caption("SOLARIS · Aditya-L1 SoLEXS + HEL1OS · flare nowcast and forecast, replayed from archived Level-1 "
               "data. New here? Open Terms.")  # fmt: skip
    st.session_state.setdefault("playing", False)
    st.session_state.setdefault("pos", time(12, 0))
    c = st.columns([2, 4, 3, 1, 1.2], vertical_alignment="bottom")
    mode = c[1].segmented_control("View", ["Replay", "Archive", "Forecast", "Live GOES", "Terms"], default="Replay")
    mode = mode or "Replay"
    if mode == "Terms":
        st.markdown(TERMS.read_text())
        return
    if mode == "Live GOES":
        live_page()
        return
    missing = [p for p in data_files() if not p.exists()]
    if missing:
        st.info(
            "Build the data first: this view reads files the pipeline has not written yet. Follow Get the data and "
            "Run the pipeline in README.md, including its HXR step. The Terms and Live GOES views still work.\n\n"
            + "\n".join(f"- `{os.path.relpath(p, config.ROOT)}`" for p in missing)
        )
        return
    days = inputs()[0].index.normalize().unique()
    day = pd.Timestamp(c[0].date_input("Day", value=pd.Timestamp("2024-10-03"), min_value=days.min(),
                                       max_value=days.max()))  # fmt: skip
    report_button(c[4], day)
    if mode == "Forecast":
        forecast_page(day)
        return
    speed = c[2].select_slider("Minutes of data per second", SPEEDS, 30, disabled=mode == "Archive")
    if mode == "Replay" and c[3].button("Pause" if st.session_state.playing else "Play", width="stretch"):
        st.session_state.playing = not st.session_state.playing
        st.rerun()
    states, events = run(f"{day:%Y-%m-%d}")
    playing = mode == "Replay" and st.session_state.playing
    st.fragment(day_page, run_every=TICK if playing else None)(day, mode, speed, states, events)


main()
