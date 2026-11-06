import matplotlib.pyplot as plt
import pandas as pd

from clean.intervals import runs

GOES_LEVELS = {"A": 1e-8, "B": 1e-7, "C": 1e-6, "M": 1e-5, "X": 1e-4}


def shade(ax, mask: pd.Series, color: str, label: str) -> None:
    for i, span in enumerate(runs(mask).itertuples()):
        ax.axvspan(
            span.start, span.end + pd.Timedelta("1min"), color=color, alpha=0.15, label=label if i == 0 else None
        )


def day_plot(joint: pd.DataFrame, day: str, path) -> None:
    d = joint.loc[day]
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    axes[0].semilogy(d.index, d.goes_xrsb, color="k", lw=0.8, label="GOES 1-8 Å")
    for name, level in GOES_LEVELS.items():
        axes[0].axhline(level, color="grey", lw=0.4)
        axes[0].text(d.index[0], level, name, va="bottom", fontsize=8)
    axes[0].set_ylabel("W m$^{-2}$")
    for col in ("solexs_counts", "solexs_soft", "solexs_hard"):
        axes[1].semilogy(d.index, d[col], lw=0.8, label=col.removeprefix("solexs_"))
    axes[1].set_ylabel("SoLEXS c/s")
    for col in ("hel1os_L", "hel1os_M", "hel1os_H", "hel1os_P"):
        axes[2].semilogy(d.index, d[col], lw=0.8, label=col.removeprefix("hel1os_"))
    axes[2].set_ylabel("HEL1OS c/s")
    for ax in axes:
        shade(ax, d.solexs_valid_s.fillna(0) == 0, "red", "no SoLEXS")
        shade(ax, d.hel1os_live_s.fillna(0) == 0, "orange", "no HEL1OS")
        shade(ax, d.sep_catalogue | d.sep_detected, "purple", "SEP")
        shade(ax, d.solexs_compressed, "blue", "compressed")
        ax.legend(loc="upper right", fontsize=7, ncol=4)
    axes[0].set_title(day)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
