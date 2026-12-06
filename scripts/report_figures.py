"""Figures for the report folders that had tables but no plots, drawn only from the saved tables in reports/.

Reads, never re-scores: test rows come from the saved reports/forecast/test_metrics.csv.
Writes reports/{sxr,hxr,catalogue,forecast}/figures/*.png.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config

CLASSES = ["B", "C", "M", "X", "M+"]
SPLITS = ("train", "val")


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def recall_bars(ax, tables: dict[str, pd.DataFrame], title: str) -> None:
    """Grouped bars of recall per class, one bar per cohort; n eligible written on each bar."""
    width = 0.8 / len(tables)
    for i, (label, t) in enumerate(tables.items()):
        t = t.set_index("class_letter").reindex(CLASSES)
        x = [j + i * width for j in range(len(CLASSES))]
        bars = ax.bar(x, t.recall.fillna(0), width, label=label)
        for bar, n in zip(bars, t.eligible.fillna(0).astype(int), strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"n={n}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks([j + 0.4 - width / 2 for j in range(len(CLASSES))], CLASSES)
    ax.set(ylim=(0, 1.1), ylabel="recall", title=title)
    ax.legend(fontsize=8)


def sxr(root: Path) -> None:
    summary = pd.read_csv(root / "sxr/summary.csv").set_index("split")
    cols = {"B": "recall_B", "C": "recall_C", "M": "recall_M", "X": "recall_X", "M+": "recall_Mplus"}
    fig, ax = plt.subplots(figsize=(7, 4))
    summary[list(cols.values())].rename(columns={v: k for k, v in cols.items()}).T.plot.bar(ax=ax, rot=0)
    ax.set(ylim=(0, 1.05), ylabel="recall vs GOES", xlabel="GOES class", title="SXR detector recall")
    save(fig, root / "sxr/figures/recall_by_class.png")


def hxr(root: Path) -> None:
    eda, figs = root / "hxr/eda", root / "hxr/figures"
    noise = pd.read_csv(eda / "noise_by_epoch.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    noise.pivot(index="band", columns="cdte_epoch", values="dispersion").reindex(list("LMHP")).plot.bar(
        ax=ax, rot=0, legend=noise.cdte_epoch.nunique() > 1
    )
    ax.axhline(1, color="k", lw=0.8, ls=":")
    ax.set(
        ylabel="variance / Poisson variance",
        title="HEL1OS quiet-time dispersion per band (train, CdTe epoch: " + ", ".join(noise.cdte_epoch.unique()) + ")",
    )
    save(fig, figs / "noise_by_epoch.png")

    lags = pd.read_csv(eda / "neupert.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    a.hist(lags.best_lag_s, bins=range(int(lags.best_lag_s.min()) - 5, int(lags.best_lag_s.max()) + 15, 10))
    a.set(xlabel="best lag of HXR vs d(SXR)/dt (s)", ylabel="flares", title="Neupert lag (train)")
    b.hist(lags["corr"], bins=20)
    b.set(xlabel="correlation at best lag", title=f"median {lags['corr'].median():.2f}")
    save(fig, figs / "neupert.png")

    ratios = pd.read_csv(eda / "band_ratios.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name in zip(axes, ("L_over_M", "M_over_H"), strict=True):
        ax.hist(
            [ratios[f"log_{name}_before"].dropna(), ratios[f"log_{name}_during"].dropna()],
            bins=20,
            label=["before flare", "during flare"],
        )
        ax.set(xlabel=f"log10 {name.replace('_over_', '/')}", title=f"HEL1OS band ratio {name.replace('_over_', '/')}")
        ax.legend(fontsize=8)
    save(fig, figs / "band_ratios.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, cohort, title in zip(
        axes,
        ("hel1os_reference", "goes_peak_diagnostic"),
        ("vs HEL1OS L2 catalogue", "vs GOES flares (peak within 10 min)"),
        strict=True,
    ):
        tables = {s: pd.read_csv(root / f"hxr/validation/{s}/{cohort}/recall_per_class.csv") for s in SPLITS}
        recall_bars(ax, tables, f"HXR detector recall {title}")
    save(fig, figs / "validation_recall.png")


def catalogue(root: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, cohort, title in zip(
        axes, ("sxr_component", "all_master"), ("SXR component", "whole master catalogue"), strict=True
    ):
        tables = {s: pd.read_csv(root / f"catalogue/{s}/{cohort}/recall_per_class.csv") for s in SPLITS}
        recall_bars(ax, tables, f"{title} recall vs GOES")
    save(fig, root / "catalogue/figures/recall_per_class.png")


def forecast(root: Path) -> None:
    for split, path in (("val", "metrics.csv"), ("test", "test_metrics.csv")):
        m = pd.read_csv(root / "forecast" / path)
        m = m[m.split == split]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, cls in zip(axes, ("C+", "M+"), strict=True):
            m[m["class"] == cls].pivot(index="horizon_min", columns="model", values="tss").plot(ax=ax, marker="o")
            ax.set(xlabel="horizon (min)", ylabel="TSS", title=f"{cls} forecast skill, {split}")
            ax.legend(fontsize=7)
        save(fig, root / f"forecast/figures/{split}_tss_by_horizon.png")


def main(root: Path | None = None) -> None:
    root = root or config.path("reports")
    for step in (sxr, hxr, catalogue, forecast):
        step(root)
    print(json.dumps(sorted(str(p.relative_to(root)) for p in root.glob("*/figures/*.png")), indent=1))


if __name__ == "__main__":
    main()
