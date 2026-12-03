"""Dashboard figures (plotly, dark) and paper panels plus the PDF day report (matplotlib + fpdf2, no browser)."""

from io import BytesIO
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from fpdf import FPDF
from matplotlib.axes import Axes
from matplotlib.dates import DateFormatter
from matplotlib.figure import Figure
from plotly.subplots import make_subplots

import config
from alerts import alert_flares
from data_io.goes import CLASS_SCALE, class_to_flux
from detect.classify import estimate_class
from viz.replay import FORECAST_KEY, HORIZONS, latency

GROUND, INK, GRID = "#0b0805", "#f4e9d8", "#33271a"
RUNGS = {"A": "#24170a", "B": "#3f280d", "C": "#7a4a12", "M": "#c7771a", "X": "#ffc76e"}
GOLD, EMBER, SKY = "#ffc76e", "#ff7b47", "#8fc8ea"
FONT = "DejaVu Sans Condensed, Roboto Condensed, Arial Narrow, sans-serif"
LOW = 1.0  # log10 c/s at the foot of the SoLEXS screen
# research palette (Okabe-Ito: readable in print and for colour-blind readers)
BLUE, ORANGE, GREEN, RED = "#0072B2", "#E69F00", "#009E73", "#D55E00"
PURPLE, LIGHT, BLACK = "#CC79A7", "#56B4E9", "#000000"


def runs(mask: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(start, end) of each run of True in a 1-min boolean series; end is exclusive."""
    if mask.empty:
        return []
    edges = np.diff(np.r_[False, mask.to_numpy(), False].astype(int))
    index = mask.index.append(mask.index[-1:] + pd.Timedelta("1min"))
    return list(zip(index[edges == 1], index[edges == -1], strict=True))


def class_lines() -> dict[str, float]:
    """SoLEXS rate (c/s) at which the fitted map gives each GOES class boundary; NaN where the map has no root."""
    fit = config.load("detector")["sxr"]["class_map"]["normal"]["coefficients"]
    rates = {}
    for letter in "ABCMX":
        roots = np.roots(np.array(fit) - np.array([0, 0, np.log10(CLASS_SCALE[letter])]))
        real = roots[np.isreal(roots)].real
        rates[letter] = 10 ** real[real > 0][0] if (real > 0).any() else np.nan
    return rates


def goes_leads(day, upto, events, states, goes):
    """GOES flares of the day that have ended by `upto`, with the nowcast trigger, its lag and the alert's lead."""
    gday = goes[(goes.start >= day) & (goes.start < day + pd.Timedelta("1D")) & (goes.end <= upto)]
    lat = latency(events[events.trigger_time <= upto], goes)
    triggers = gday.start.map(dict(zip(lat.goes_start, lat.trigger_time, strict=True))).dropna()
    leads = alert_flares(states.alert.loc[:upto], gday, triggers, 30)
    leads = leads.assign(goes_start=gday.start, nowcast_trigger=pd.to_datetime(triggers.reindex(gday.index)))
    return gday, leads.assign(nowcast_lag_min=(leads.nowcast_trigger - leads.goes_start) / pd.Timedelta("1min"))


def _ax(row: int) -> str:
    return "" if row == 1 else str(row)


def vspan(a, b, color, opacity, row=1, layer="above") -> dict:
    return dict(type="rect", xref=f"x{_ax(row)}", yref=f"y{_ax(row)} domain", x0=a, x1=b, y0=0, y1=1,
                fillcolor=color, opacity=opacity, line_width=0, layer=layer)  # fmt: skip


def vline(x, row=1, **line) -> dict:
    return dict(type="line", xref=f"x{_ax(row)}", yref=f"y{_ax(row)} domain", x0=x, x1=x, y0=0, y1=1, line=line)


def hline(y, row=1, **line) -> dict:
    return dict(type="line", xref=f"x{_ax(row)} domain", yref=f"y{_ax(row)}", x0=0, x1=1, y0=y, y1=y, line=line)


# ---------------------------------------------------------------- screen (dark, in-app)


def _screen_style(fig, height):
    fig.update_xaxes(gridcolor=GRID, tickformat="%H:%M", linecolor=INK)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=INK)
    fig.update_layout(height=height, margin=dict(l=70, r=36, t=10, b=40), paper_bgcolor=GROUND, plot_bgcolor=GROUND,
                      font=dict(family=FONT, size=12, color=INK), hovermode="x unified",
                      legend=dict(orientation="h", y=-0.05, font=dict(size=11)))  # fmt: skip
    return fig


def _bands(fig, shapes, notes, values, starts, low, top, hover, ticks):
    """Class bands lit from below and `values` (log10) as the shadow against them, in row 1."""
    floor = np.full(len(values), low - 1.0)  # fill to this, not to y=0: log GOES flux is negative
    fig.add_trace(go.Scatter(x=values.index, y=floor, mode="lines", line_width=0, hoverinfo="skip", showlegend=False),
                  row=1, col=1)  # fmt: skip
    fig.add_trace(go.Scatter(x=values.index, y=values.fillna(low - 1), fill="tonexty", mode="lines", fillcolor=GROUND,
                             line=dict(color=GROUND, width=0.5), name="rate (shadow)", customdata=10**values,
                             hovertemplate=hover), row=1, col=1)  # fmt: skip
    order = list("ABCMX")
    for i, letter in enumerate(order):
        y0 = max(starts[letter] if np.isfinite(starts[letter]) else low, low)
        y1 = min(starts[order[i + 1]] if i < 4 else top, top)
        if y1 > y0:
            shapes.append(dict(type="rect", xref="x domain", yref="y", x0=0, x1=1, y0=y0, y1=y1, layer="below",
                               fillcolor=RUNGS[letter], line_width=0))  # fmt: skip
            notes.append(dict(x=1.006, xref="x domain", y=(y0 + y1) / 2, yref="y", text=letter, showarrow=False,
                              xanchor="left", font=dict(size=14, color=INK)))  # fmt: skip
    fig.update_yaxes(range=[low, top], tickvals=ticks[0], ticktext=ticks[1], showgrid=False, row=1, col=1)


def day_figure(data, day, upto, events, states, hxr):
    joint, predictions, params, goes = data
    end = day + pd.Timedelta("1D")
    frame = joint.loc[day : end - pd.Timedelta("1min")].loc[:upto]
    rate = frame.solexs_counts.where(frame.solexs_valid_s >= 30)
    lines = class_lines()
    top = max(np.log10(lines["X"]) + 0.6, np.log10(max(rate.max(), 10)) + 0.3)
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.025, row_heights=[0.5, 0.18, 0.12, 0.2])
    shapes, notes = [], []
    ticks = np.arange(1, int(top) + 1)
    _bands(fig, shapes, notes, np.log10(rate.clip(lower=1)), {k: np.log10(v) for k, v in lines.items()}, LOW, top,
           "%{x|%H:%M} · %{customdata:.0f} c/s<extra></extra>", (ticks, [f"{10**k:,.0f}" for k in ticks]))  # fmt: skip

    for e in events[events.trigger_time <= upto].itertuples():
        shapes.append(vline(e.trigger_time, color=INK, width=1) | {"opacity": 0.6})
        if e.end <= upto:  # the class is known only once the flare is over
            notes.append(dict(x=e.peak, y=np.log10(e.peak_rate) + 0.12, xref="x", yref="y", showarrow=False,
                              text=estimate_class(e.peak_rate, "compressed" in e.flags)[0], yanchor="bottom",
                              font=dict(size=11, color=INK), bgcolor=GROUND))  # fmt: skip

    gday, leads = goes_leads(day, upto, events, states, goes)
    base = LOW + 0.12
    fig.add_trace(
        go.Scatter(x=gday.start, y=[base] * len(gday), mode="markers+text", marker=dict(symbol="line-ns-open", size=9,
                   color=INK), text=[c if c[0] in "CMX" else "" for c in gday.goes_class],
                   textposition="top center", textfont=dict(size=10, color=INK), name="GOES flare start",
                   hovertemplate="GOES %{text} start %{x|%H:%M}<extra></extra>"),
        row=1, col=1,
    )  # fmt: skip
    for f, lead in zip(gday.itertuples(), leads.lead_min, strict=True):
        if np.isfinite(lead):
            shapes.append(dict(type="line", xref="x", yref="y", x0=f.peak - pd.Timedelta(minutes=lead), x1=f.peak,
                               y0=base - 0.07, y1=base - 0.07, line=dict(color=GOLD, width=3)))  # fmt: skip

    for band, color in zip("LMH", (GOLD, EMBER, SKY), strict=True):
        fig.add_trace(go.Scatter(x=frame.index, y=frame[f"hel1os_{band}"], name=f"HEL1OS {band}",
                                 line=dict(color=color, width=1.2)), row=2, col=1)  # fmt: skip
    for when in hxr.trigger_time[(hxr.trigger_time >= day) & (hxr.trigger_time <= upto)]:
        shapes.append(vline(when, row=2, color=INK, width=1, dash="dot"))
        notes.append(dict(x=when, y=1, xref="x2", yref="y2 domain", text="HXR", showarrow=False, yanchor="bottom",
                          font=dict(size=10, color=INK)))  # fmt: skip

    fig.add_trace(go.Scatter(x=frame.index, y=np.log10((frame.solexs_hard + 1) / (frame.solexs_soft + 1)),
                             name="hardness SoLEXS", line=dict(color=GOLD, width=1.2)), row=3, col=1)  # fmt: skip
    fig.add_trace(go.Scatter(x=frame.index, y=np.log10((frame.hel1os_L + 1) / (frame.hel1os_M + 1)),
                             name="L/M HEL1OS", line=dict(color=SKY, width=1.2)), row=3, col=1)  # fmt: skip

    probs = predictions.loc[day:upto]
    shapes += [vspan(a, b, RUNGS["M"], 0.3, row=4) for a, b in runs(states.alert.loc[:upto])]
    fig.add_trace(go.Scatter(x=probs.index, y=probs.p_M, name="P(M+ in 30 min)", line=dict(color=GOLD, width=2)),
                  row=4, col=1)  # fmt: skip
    fig.add_trace(go.Scatter(x=probs.index, y=probs.p_C, name="P(C+ in 30 min)", line=dict(color=SKY, width=1.2)),
                  row=4, col=1)  # fmt: skip
    shapes.append(hline(params[FORECAST_KEY]["on"], row=4, color=INK, width=1, dash="dash"))

    for row in (1, 2, 3, 4):
        shapes += [vspan(a, b, SKY, 0.22, row) for a, b in runs(states.sep.loc[:upto])]
        shapes += [vspan(a, b, GROUND, 0.9, row) for a, b in runs(states.gap.loc[:upto])]
        if upto < end - pd.Timedelta("1min"):
            shapes.append(vspan(upto + pd.Timedelta("1min"), end, GROUND, 0.9, row))
    for row, label in enumerate(["SoLEXS c/s", "HEL1OS /min", "hardness", "P(flare)"], 1):
        fig.update_yaxes(title_text=label, title_font=dict(size=11), row=row, col=1)
    fig.update_yaxes(type="log", row=2, col=1)  # an X flare is ~1000x the quiet count
    fig.update_xaxes(range=[day, end])
    fig.update_layout(shapes=shapes, annotations=notes, dragmode="select", selectdirection="h", uirevision=str(day))
    return _screen_style(fig, 840)


def detail_figure(solexs, hel1os):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.65, 0.35])
    fig.add_trace(go.Scatter(x=solexs.index, y=solexs.counts, name="SoLEXS 1 s", line=dict(color=INK, width=0.7),
                             opacity=0.6), row=1, col=1)  # fmt: skip
    mean = solexs.counts.resample("10s").mean()
    fig.add_trace(go.Scatter(x=mean.index, y=mean, name="SoLEXS 10 s mean", line=dict(color=GOLD, width=2)),
                  row=1, col=1)  # fmt: skip
    for band, color in zip("LMH", (GOLD, EMBER, SKY), strict=True):
        fig.add_trace(go.Scatter(x=hel1os.index, y=hel1os[band], name=f"HEL1OS {band} /10 s",
                                 line=dict(color=color, width=1.2)), row=2, col=1)  # fmt: skip
    fig.update_yaxes(type="log", title_text="SoLEXS c/s", row=1, col=1)
    fig.update_yaxes(type="log", title_text="HEL1OS /10 s", row=2, col=1)
    return _screen_style(fig, 520).update_xaxes(tickformat="%H:%M:%S")


def forecast_figure(probs, goes, day, upto):
    probs = probs.loc[day:upto]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06)
    gday = goes[(goes.start >= day) & (goes.start < day + pd.Timedelta("1D")) & (goes.start <= upto)]
    for row, letter in enumerate("CM", 1):
        for h, color, dash in zip(HORIZONS, (SKY, GOLD, EMBER), ("dot", "solid", "dash"), strict=True):
            fig.add_trace(go.Scatter(x=probs.index, y=probs[f"p_{letter}_{h}"], name=f"P({letter}+ in {h} min)",
                                     line=dict(color=color, width=1.6, dash=dash)), row=row, col=1)  # fmt: skip
        hits = gday[gday.goes_class.str[0].isin(list("CMX" if letter == "C" else "MX"))]
        fig.add_trace(go.Scatter(x=hits.start, y=[0] * len(hits), mode="markers", name=f"GOES {letter}+ start",
                                 marker=dict(symbol="triangle-up", size=10, color=INK), text=hits.goes_class,
                                 hovertemplate="GOES %{text} start %{x|%H:%M}<extra></extra>"),
                      row=row, col=1)  # fmt: skip
        fig.update_yaxes(title_text=f"P({letter}+)", rangemode="tozero", row=row, col=1)
    fig.update_xaxes(range=[day, day + pd.Timedelta("1D")])
    return _screen_style(fig, 520)


def live_figure(flux: pd.Series):
    values = np.log10(flux)
    top = max(-3.4, values.max() + 0.3)
    fig, shapes, notes = make_subplots(rows=1, cols=1), [], []
    ticks = np.arange(-8, int(np.floor(top)) + 1)
    _bands(fig, shapes, notes, values, {k: np.log10(v) for k, v in CLASS_SCALE.items()}, -8.6, top,
           "%{x|%H:%M} · %{customdata:.2e} W/m²<extra></extra>", (ticks, [f"1e{k}" for k in ticks]))  # fmt: skip
    fig.update_layout(shapes=shapes, annotations=notes)
    fig.update_yaxes(title_text="GOES 0.1–0.8 nm, W/m²")
    return _screen_style(fig, 460).update_xaxes(tickformat="%d %b %H:%M")


# ---------------------------------------------------------------- paper (white, one figure per graph)
# matplotlib, not plotly: plotly needs a Chrome to write an image, matplotlib runs anywhere Python does.


def _paper(title, ytitle, log=False, xfmt="%H:%M", xrange=None) -> tuple[Figure, Axes]:
    fig = Figure(figsize=(10, 4.8), facecolor="white", layout="constrained")
    ax = fig.add_subplot()
    ax.set_title(title, loc="left", fontsize=13, pad=24)  # the legend sits in the gap above the axes
    ax.set(xlabel="Time (UTC)", ylabel=ytitle, yscale="log" if log else "linear")
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(direction="out", top=True, right=True)
    ax.xaxis.set_major_formatter(DateFormatter(xfmt))
    if xrange is not None:
        ax.set_xlim(*xrange)
    return fig, ax


def _legend(fig: Figure, ax: Axes) -> Figure:
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(0, 1), ncols=len(labels), frameon=False,
              fontsize=9, borderaxespad=0.2, handlelength=2.4)  # fmt: skip
    return fig


def _vlines(ax, times, label, **style):
    if len(times):
        ax.vlines(times, 0, 1, transform=ax.get_xaxis_transform(), label=label, linewidth=0.9, **style)


def _spans(ax, spans, label, color, alpha):
    for i, (a, b) in enumerate(spans):
        ax.axvspan(a, b, color=color, alpha=alpha, linewidth=0, label=label if i == 0 else None, zorder=0)


def _levels(ax, levels: dict, label: str):
    """Dotted class boundaries, lettered at the right edge."""
    for i, (letter, level) in enumerate(levels.items()):
        ax.axhline(level, color="#777", linewidth=0.9, linestyle=":", label=label if i == 0 else None)
        ax.text(1.008, level, letter, transform=ax.get_yaxis_transform(), va="center", fontsize=11)


def day_panels(data, day, upto, events, states, hxr) -> dict[str, Figure]:
    """One research-style figure per dashboard graph, cut at `upto` like the screen view."""
    joint, predictions, params, goes = data
    end = day + pd.Timedelta("1D")
    frame = joint.loc[day : end - pd.Timedelta("1min")].loc[:upto]
    rate = frame.solexs_counts.where(frame.solexs_valid_s >= 30)
    until = "" if upto >= end - pd.Timedelta("1min") else f", replayed to {upto:%H:%M} UTC"
    xr, panels, sep = (day, end), {}, runs(states.sep.loc[:upto])

    fig, ax = _paper(f"SoLEXS soft X-ray rate, {day:%Y-%m-%d}{until}", "Counts s⁻¹", log=True, xrange=xr)
    ax.plot(rate.index, rate, color=BLUE, linewidth=1.2, label="SoLEXS")
    _levels(ax, {k: v for k, v in class_lines().items() if np.isfinite(v) and k in "CMX"},
            "GOES class boundary (fitted)")  # fmt: skip
    seen = events.trigger_time[events.trigger_time <= upto]
    _vlines(ax, seen, "nowcast trigger", color=RED, linestyle="--", alpha=0.45)
    gday = goes[(goes.start >= day) & (goes.start < end) & (goes.end <= upto)]
    at = rate.reindex(gday.start, method="nearest", tolerance=pd.Timedelta("3min"))
    ax.plot(gday.start, at, "^", color=BLACK, markersize=7, label="GOES flare start")
    for t, v, c in zip(gday.start, at, gday.goes_class, strict=True):
        if c[0] in "CMX" and v > 0:
            ax.annotate(c, (t, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.4))  # fmt: skip
    _spans(ax, sep, "SEP interval", PURPLE, 0.15)
    panels["solexs"] = _legend(fig, ax)

    fig, ax = _paper(f"HEL1OS hard X-ray counts, {day:%Y-%m-%d}{until}", "Counts min⁻¹", log=True, xrange=xr)
    for b, c in zip("LMH", (GREEN, ORANGE, RED), strict=True):
        ax.plot(frame.index, frame[f"hel1os_{b}"], color=c, linewidth=1, label=f"HEL1OS {b}")
    trig = hxr.trigger_time[(hxr.trigger_time >= day) & (hxr.trigger_time <= upto)]
    _vlines(ax, trig, "HXR trigger", color=BLACK, linestyle=":")
    _spans(ax, sep, "SEP interval", PURPLE, 0.15)
    panels["hel1os"] = _legend(fig, ax)

    fig, ax = _paper(f"Spectral hardness, {day:%Y-%m-%d}{until}", "log₁₀ ratio", xrange=xr)
    ax.plot(frame.index, np.log10((frame.solexs_hard + 1) / (frame.solexs_soft + 1)), color=PURPLE, linewidth=1,
            label="SoLEXS hard/soft")  # fmt: skip
    ax.plot(frame.index, np.log10((frame.hel1os_L + 1) / (frame.hel1os_M + 1)), color=GREEN, linewidth=1,
            label="HEL1OS L/M")  # fmt: skip
    panels["hardness"] = _legend(fig, ax)

    probs = predictions.loc[day:upto]
    fig, ax = _paper(f"Flare forecast, 30 min horizon, {day:%Y-%m-%d}{until}", "Probability", xrange=xr)
    ax.plot(probs.index, probs.p_M, color=RED, linewidth=1.4, label="P(M+ in 30 min)")
    ax.plot(probs.index, probs.p_C, color=BLUE, linewidth=1, label="P(C+ in 30 min)")
    ax.axhline(params[FORECAST_KEY]["on"], color=RED, linewidth=0.9, linestyle="--", label="M+ alert threshold")
    _spans(ax, runs(states.alert.loc[:upto]), "M+ alert on", ORANGE, 0.18)
    panels["forecast_30min"] = _legend(fig, ax)
    return panels


def forecast_panels(probs, goes, day) -> dict[str, Figure]:
    probs = probs.loc[day : day + pd.Timedelta("23h59min")]
    gday = goes[(goes.start >= day) & (goes.start < day + pd.Timedelta("1D"))]
    panels = {}
    for letter, color in zip("CM", (BLUE, RED), strict=True):
        fig, ax = _paper(f"P({letter}+ flare starts), {day:%Y-%m-%d}", "Probability",
                         xrange=(day, day + pd.Timedelta("1D")))  # fmt: skip
        for h, c, style in zip(HORIZONS, (LIGHT, color, BLACK), (":", "-", "--"), strict=True):
            ax.plot(probs.index, probs[f"p_{letter}_{h}"], color=c, linestyle=style, linewidth=1.2,
                    label=f"{h} min ahead")  # fmt: skip
        hits = gday[gday.goes_class.str[0].isin(list("CMX" if letter == "C" else "MX"))]
        ax.plot(hits.start, [0] * len(hits), "^", color=BLACK, markersize=8, label=f"GOES {letter}+ flare start")
        panels[f"forecast_{letter}"] = _legend(fig, ax)
    return panels


def detail_panels(solexs, hel1os) -> dict[str, Figure]:
    a, b = solexs.index.min(), solexs.index.max()
    span = f"{a:%Y-%m-%d %H:%M:%S}–{b:%H:%M:%S} UTC"
    mean = solexs.counts.resample("10s").mean()
    fig, ax = _paper(f"SoLEXS at full resolution, {span}", "Counts s⁻¹", log=True, xfmt="%H:%M:%S")
    ax.plot(solexs.index, solexs.counts, color=LIGHT, linewidth=0.6, label="1 s")
    ax.plot(mean.index, mean, color=BLUE, linewidth=1.6, label="10 s mean")
    out = {"detail_solexs": _legend(fig, ax)}
    fig, ax = _paper(f"HEL1OS, 10 s bins, {span}", "Counts (10 s)⁻¹", log=True, xfmt="%H:%M:%S")
    for band, c in zip("LMH", (GREEN, ORANGE, RED), strict=True):
        ax.plot(hel1os.index, hel1os[band], color=c, linewidth=1, label=f"HEL1OS {band}")
    out["detail_hel1os"] = _legend(fig, ax)
    return out


def live_panels(flux: pd.Series) -> dict[str, Figure]:
    title = f"GOES X-ray flux (NOAA SWPC real time), to {flux.index[-1]:%Y-%m-%d %H:%M} UTC"
    fig, ax = _paper(title, "Flux (W m⁻²)", log=True, xfmt="%d %b %H:%M")
    ax.plot(flux.index, flux, color=BLUE, linewidth=1.2, label="GOES 0.1–0.8 nm")
    _levels(ax, CLASS_SCALE, "class boundary")
    return {"goes_live": _legend(fig, ax)}


def png(fig: Figure, dpi: int = 300) -> bytes:
    """PNG of a paper figure; 300 dpi makes it 3000 px wide."""
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, facecolor="white")
    return buffer.getvalue()


# ---------------------------------------------------------------- day report


CAPTIONS = {
    "solexs": "SoLEXS soft X-ray count rate (counts per second, 1 min means, log scale). Grey dotted lines are the "
    "fitted GOES class boundaries: the rate at which GOES would read C1.0, M1.0 and X1.0. Pale orange dashed lines "
    "mark nowcast triggers, the minutes the Solaris detector declared a flare. Black triangles mark GOES flare "
    "starts, labelled with the official GOES class (C, M and X only).",
    "hel1os": "HEL1OS hard X-ray counts per minute in its low (L), middle (M) and high (H) energy bands, log scale. "
    "The flat M and H lines are the instrument background; only strong flares rise above them. Black dotted lines "
    "mark HEL1OS triggers: hard X-ray bursts from electrons accelerated in the flare's impulsive phase.",
    "hardness": "Hardness ratios, log10 of hard over soft counts. SoLEXS hard/soft compares its upper and lower energy "
    "bands; HEL1OS L/M compares its low and middle bands. A rise means a larger share of high-energy photons: the "
    "plasma is heating, which usually happens before the soft X-ray peak. 0 means equal counts, -1 means ten times "
    "fewer hard counts.",
    "forecast_30min": "30 min forecast. The red line is the probability that a GOES M-class or larger flare starts "
    "within the next 30 minutes; the blue line the same for C-class or larger. The dashed line is the M+ alert's "
    "switch-on threshold, and the shaded spans are the minutes the alert was on.",
    "forecast_C": "Probability that a GOES C-class or larger flare starts within the next 10, 30 or 60 minutes, as "
    "issued each minute. Longer horizons give higher probabilities because the window is longer. Triangles mark GOES "
    "flare starts, so a good forecast rises before them.",
    "forecast_M": "Probability that a GOES M-class or larger flare starts within the next 10, 30 or 60 minutes. M+ "
    "flares are rare (about 1 % of 30 min windows), so values of a few per cent already mean raised risk.",
}
COLUMNS = {
    "goes_class": "Official GOES class of the flare (letter = decade of peak flux, number = multiplier).",
    "goes_start": "Flare start on the GOES-18 list (UTC).",
    "goes_peak": "Time of the GOES peak flux (UTC).",
    "nowcast_trigger": "The minute Solaris declared this flare from SoLEXS; – means no trigger matched it.",
    "nowcast_lag_min": "Nowcast trigger minus GOES start, minutes. Positive: Solaris flagged it after the GOES start.",
    "alert_lead_min": "GOES peak minus the first minute the M+ 30 min alert was on (looking from 30 min before the "
    "start), minutes. Larger is earlier warning; – means the alert was not on.",
    "trigger_time": "When the detector declared the event, using only data up to that moment (UTC).",
    "start": "Start of the rise, found looking back from the trigger (UTC).",
    "peak": "Time of the highest count rate in the event (UTC).",
    "end": "When the rate fell back near background and the event closed (UTC).",
    "class_est": "GOES class estimated from the SoLEXS peak rate through the fitted class map (±9 %, ±17 % above "
    "14,000 c/s).",
    "peak_sig": "Peak significance: how many robust standard deviations the peak count stood above the running "
    "background. Higher means a clearer burst.",
}
SPLIT_MEANING = {
    "train": "Training period (Jul 2024 – Aug 2025). The probabilities are out-of-fold: each block of days was "
    "predicted by a model trained without it.",
    "val": "Validation period (Sep 2025 – Feb 2026). It chose the model and the alert thresholds; the model never "
    "trained on it.",
    "test": "Test period (Mar – Oct 2026). Nothing was tuned on it; it was scored once.",
}


def _cells(frame: pd.DataFrame) -> list[list[str]]:
    """Table cells as text: times of day (the date is in the title), one decimal, – for missing."""
    times = frame.select_dtypes("datetime").columns
    frame = frame.assign(**{c: frame[c].dt.strftime("%H:%M:%S") for c in times})
    return [["–" if pd.isna(v) else f"{v:.1f}" if isinstance(v, float) else str(v) for v in row]
            for row in frame.itertuples(index=False)]  # fmt: skip


def _glossary() -> list[list[str]]:
    """The Terms table of the app (`terms.md`) as rows of term and meaning."""
    lines = (config.ROOT / "src/viz/terms.md").read_text().splitlines()
    return [[c.strip() for c in line.strip("|").split("|")] for line in lines if line.startswith("| ")][1:]


def report_content(data, probs, day, events, states, hxr, master) -> dict:
    """Everything the day report says: each value with its meaning, the figures and the event tables."""
    joint, predictions, params, goes = data
    end = day + pd.Timedelta("1D")
    last = end - pd.Timedelta("1min")
    frame = joint.loc[day:last]
    coverage = (frame.solexs_valid_s >= 30).mean() if len(frame) else 0.0
    gday, leads = goes_leads(day, last, events, states, goes)
    letters = gday.goes_class.str[0]
    big = letters.isin(["M", "X"])
    split = probs.loc[day:last, "split"].dropna()
    hx = hxr[(hxr.trigger_time >= day) & (hxr.trigger_time < end)]
    classes = [estimate_class(e.peak_rate, "compressed" in e.flags)[0] for e in events.itertuples()]
    on, off = params[FORECAST_KEY]["on"], params[FORECAST_KEY]["off"]
    utc = (day.tz_localize("UTC"), end.tz_localize("UTC"))
    rows = 0 if master is None else int(((master.trigger_time >= utc[0]) & (master.trigger_time < utc[1])).sum())

    largest = gday.goes_class.iloc[class_to_flux(gday.goes_class).argmax()] if len(gday) else "none"
    biggest = max(classes, key=lambda c: class_to_flux(pd.Series([c])).iloc[0]) if classes else "none"
    matched = leads.nowcast_trigger.notna()
    caught = leads.caught[big]
    alert_share = states.alert.mean()
    facts = [
        ("SoLEXS coverage", f"{coverage:.0%}", "Share of the day's minutes with at least 30 s of valid SoLEXS "
         "readings. Nothing can be detected in the rest (no data, or the instrument was off)."),
        ("GOES flares", f"{len(gday)} ({(letters == 'C').sum()} C, {(letters == 'M').sum()} M, "
         f"{(letters == 'X').sum()} X" + (f", {(~letters.isin(['C', 'M', 'X'])).sum()} A/B)" if
         (~letters.isin(["C", "M", "X"])).any() else ")"), "Flares on NOAA's GOES-18 list that started this day, "
         "the reference Solaris is scored against. The class letter is the decade of "
         "peak 0.1–0.8 nm X-ray flux at Earth: C from 10⁻⁶, M from 10⁻⁵, X from 10⁻⁴ W/m²."),
        ("Largest GOES flare", largest, "Its peak flux is the number times the letter's decade: X8.8 means "
         "8.8 × 10⁻⁴ W/m², 88 times an M1.0."),
        ("Nowcast triggers", f"{len(events)}", "Times the Solaris detector declared a flare from SoLEXS alone, "
         "minute by minute and without looking ahead. It also counts small events that GOES does not list."),
        ("Largest estimated class", biggest, "Class read from the SoLEXS peak count rate through the fitted "
         "rate-to-GOES map. Uncertain by ±9 %; above 14,000 c/s SoLEXS saturates, the error grows to ±17 % and the "
         "estimate reads low."),
        ("GOES flares matched", f"{matched.sum()} of {len(gday)}", "GOES flares that a nowcast event overlapped: "
         "the trigger came after the GOES start and the event began before the GOES end (+10 min)."),
        ("Median nowcast lag", f"{leads.nowcast_lag_min[matched].median():.0f} min" if matched.any() else "–",
         "Nowcast trigger minus GOES start, for matched flares. GOES sets its start after the fact, so a real-time "
         "detector is expected to trail it by a few minutes."),
        ("M- and X-class flares caught", f"{caught.sum()} of {big.sum()}", "Flares of class M or above for which "
         "the M+ 30 min forecast alert was on at some minute between 30 min before the GOES start and the peak."),
        ("Median alert lead", f"{leads.lead_min[big & leads.caught].median():.0f} min" if caught.any() else "–",
         "GOES peak minus the first alert-on minute, for the caught flares: how much warning the alert gave."),
        ("Alert on", f"{alert_share:.0%} of the day", f"The alert switches on when P(M+ in 30 min) reaches {on:g} "
         f"and off when it falls below {off:g}. "
         + ("On a day this active it stays on most of the time, so a catch here says less than on a quiet day."
            if alert_share > 0.5 else "The less of the day it is on, the more a catch means.")),
        ("HEL1OS triggers", f"{len(hx)}", "Hard X-ray bursts (about 10–150 keV) found in HEL1OS: counts above the "
         "running background by a set number of robust standard deviations in coincident energy bands. The soft "
         "X-ray peak follows a median 4.1 min later (1.2–12.3 min for 80 % of matched flares)."),
        ("SEP hours", f"{states.sep.sum() / 60:.1f} h", "Hours inside a solar energetic particle event. Protons "
         "hitting the detectors raise the background, so readings then deserve less trust."),
        ("Forecast period", split.iloc[0] if len(split) else "none", SPLIT_MEANING[split.iloc[0]] if len(split) else
         "No forecast exists for this day: forecasts run from 1 Jul 2024 to 10 Oct 2026, with 48 h gaps between "
         "the periods."),
        ("Master catalogue rows", f"{rows}", "Flares in the merged SoLEXS + HEL1OS catalogue that triggered this "
         "day. Its detected_by column says which instrument saw each one."),
    ]  # fmt: skip
    figures = day_panels(data, day, last, events, states, hxr)
    if len(split):
        figures.update(forecast_panels(probs, goes, day))
    goes_table = leads.assign(goes_peak=gday.peak)[
        ["goes_class", "goes_start", "goes_peak", "nowcast_trigger", "nowcast_lag_min", "lead_min"]
    ].rename(columns={"lead_min": "alert_lead_min"})
    tables = [
        ("GOES flares", "One row per GOES flare of the day.", goes_table),
        ("Nowcast triggers", "One row per flare the Solaris SoLEXS detector declared.",
         events.assign(class_est=classes)[["trigger_time", "start", "peak", "end", "class_est"]]),
        ("HEL1OS triggers", "One row per hard X-ray burst.", hx[["start", "trigger_time", "peak", "peak_sig"]]),
    ]  # fmt: skip
    return {"day": day, "facts": facts, "figures": figures, "tables": tables}


INTRO = ("Aditya-L1 SoLEXS (soft X-rays, about 2–22 keV) and HEL1OS (hard X-rays, about 10–150 keV), archived Level-1 "
         "data replayed minute by minute through the causal detector, so every value is what could have been known "
         "at the time. Reference: the GOES-18 flare list. All times UTC.")  # fmt: skip
FONTS = Path(matplotlib.get_data_path(), "fonts/ttf")  # DejaVu ships with matplotlib and covers ⁻⁴, ±, ×, ₁₀


def day_report(data, probs, day, events, states, hxr, master) -> bytes:
    """The day report as PDF bytes. Pure Python (fpdf2 + matplotlib): no browser, opens in any PDF reader."""
    content = report_content(data, probs, day, events, states, hxr, master)
    pdf = FPDF(format="A4")
    pdf.set_title(f"Solaris day report {day:%Y-%m-%d}")
    pdf.add_font("DejaVu", "", FONTS / "DejaVuSans.ttf")
    pdf.add_font("DejaVu", "B", FONTS / "DejaVuSans-Bold.ttf")
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()

    def heading(text, size=13):
        pdf.set_font("DejaVu", "B", size)
        pdf.multi_cell(0, size * 0.55, text, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

    def para(text, size=8.5, gap=3):
        pdf.set_font("DejaVu", "", size)
        pdf.multi_cell(0, size * 0.5, text, new_x="LMARGIN", new_y="NEXT", markdown=True)
        pdf.ln(gap)

    def grid(rows, widths, head=False, size=8):
        pdf.set_font("DejaVu", "", size)
        with pdf.table(rows, col_widths=widths, first_row_as_headings=head, text_align="LEFT", v_align="TOP",
                       borders_layout="HORIZONTAL_LINES", line_height=size * 0.5, padding=1) as _:  # fmt: skip
            pass
        pdf.ln(3)

    heading(f"Solaris day report: {day:%Y-%m-%d}", 18)
    para(INTRO, 9)
    heading("Summary: each value and what it means")
    grid([[k, str(v), m] for k, v, m in content["facts"]], (22, 16, 62))

    for i, (name, fig) in enumerate(content["figures"].items(), 1):
        if pdf.will_page_break(pdf.epw * 0.48 + 20 + 12 * (i == 1)):
            pdf.add_page()
        if i == 1:
            heading("Figures")
        pdf.image(BytesIO(png(fig, dpi=200)), w=pdf.epw)
        para(f"**Figure {i}.** {CAPTIONS[name]}", 8, 6)

    for title, intro, frame in content["tables"]:
        if pdf.will_page_break(40):
            pdf.add_page()
        heading(title)
        para(intro, 8.5, 1)
        if frame.empty:
            para("None.")
            continue
        grid([list(frame.columns)] + _cells(frame), None, head=True, size=7.5)
        grid([[c, COLUMNS[c]] for c in frame.columns], (24, 76), size=7.5)

    pdf.add_page()
    heading("Terms")
    grid(_glossary(), (22, 78))
    return bytes(pdf.output())
