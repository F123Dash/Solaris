import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import load, path, split_window

CLASSES = "BCMX"
FIXTURES = ["2024-02-12", "2024-07-17", "2024-09-14", "2024-10-03"]
RULE_GRID = {"span": (1, 2, 3), "n_rise": (2, 3, 4), "ratio": (1.1, 1.2, 1.4)}


def split_rate(joint: pd.DataFrame, min_valid_s: int) -> pd.Series:
    return joint.solexs_counts.where(joint.solexs_valid_s >= min_valid_s)


def flare_shapes(rate: pd.Series, flares: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f in flares.itertuples():
        pre = rate[f.start - pd.Timedelta("15min") : f.start - pd.Timedelta("5min")]
        body = rate[f.start : f.end]
        if body.empty or body.notna().mean() < 0.9 or pre.notna().sum() < 5:
            continue
        background, peak_time, peak = pre.median(), body.idxmax(), body.max()
        after = rate[peak_time : f.end + pd.Timedelta("30min")]
        below_half = after[after <= background + 0.5 * (peak - background)]
        rows.append(
            {
                "start": f.start,
                "goes_class": f.goes_class,
                "letter": f.goes_class[0],
                "background": background,
                "peak": peak,
                "amplitude": peak / background,
                "rise_min": (peak_time - f.start) / pd.Timedelta("1min"),
                "decay_half_min": (below_half.index[0] - peak_time) / pd.Timedelta("1min")
                if len(below_half)
                else np.nan,
                "rate_at_start": rate.get(f.start, np.nan),
            }
        )
    shapes = pd.DataFrame(rows).sort_values("start").reset_index(drop=True)
    prev = shapes.shift(1)
    shapes["overlapping"] = (shapes.start - prev.start < pd.Timedelta("3h")) & (
        shapes.rate_at_start - prev.background > 0.2 * (prev.peak - prev.background)
    )
    return shapes


def rising_triggers(rate: pd.Series, span: int, n_rise: int, ratio: float) -> pd.DatetimeIndex:
    smooth = rate.ewm(span=span, ignore_na=True).mean().where(rate.notna())
    rising = (smooth.diff() > 0).astype(int)
    run = rising.groupby((rising == 0).cumsum()).cumsum()
    fired = (run >= n_rise) & (smooth / smooth.shift(n_rise) >= ratio)
    return rate.index[fired & ~fired.shift(1, fill_value=False)]


def score_rule(triggers: pd.DatetimeIndex, shapes: pd.DataFrame, flares: pd.DataFrame, days: float) -> dict:
    in_flare = np.zeros(len(triggers), bool)
    for f in flares.itertuples():
        in_flare |= (triggers >= f.start - pd.Timedelta("5min")) & (triggers <= f.end)
    hit = [
        ((triggers >= s.start - pd.Timedelta("3min")) & (triggers <= s.start + pd.Timedelta(minutes=s.rise_min))).any()
        for s in shapes.itertuples()
    ]
    shapes = shapes.assign(hit=hit)
    major = shapes[shapes.letter.isin(["M", "X"])]
    return {
        **{f"recall_{c}": shapes[shapes.letter == c].hit.mean() for c in CLASSES},
        "recall_Mplus_isolated": major[~major.overlapping].hit.mean(),
        "recall_Mplus_overlapping": major[major.overlapping].hit.mean(),
        "unmatched_per_day": (~in_flare).sum() / days,
    }


def hardness_epochs(joint: pd.DataFrame, times: pd.Series, min_valid_s: int, offsets: np.ndarray) -> np.ndarray:
    valid = joint.solexs_valid_s >= min_valid_s
    soft = joint.solexs_soft.where(valid).rolling(10, min_periods=8).sum()
    hard = joint.solexs_hard.where(valid).rolling(10, min_periods=8).sum()
    log_ratio = np.log10(hard / soft).to_numpy()
    rows = joint.index.get_indexer(times)
    rows = rows[(rows + offsets.min() >= 0) & (rows + offsets.max() < len(log_ratio))]
    return log_ratio[rows[:, None] + offsets]


def plot_reference_flares(rate: pd.Series, goes: pd.Series, picks: pd.DataFrame, out) -> None:
    fig, axes = plt.subplots(5, 4, figsize=(16, 16))
    for ax, f in zip(axes.flat, picks.itertuples(), strict=False):
        window = slice(f.start - pd.Timedelta("30min"), f.end + pd.Timedelta("60min"))
        ax.semilogy(rate[window], color="C0", lw=0.8)
        twin = ax.twinx()
        twin.semilogy(goes[window], color="C3", lw=0.8)
        ax.axvline(f.start, color="k", ls=":", lw=0.6)
        ax.set_title(f"{f.start:%Y-%m-%d %H:%M} {f.goes_class}", fontsize=9)
        ax.tick_params(labelsize=7, labelrotation=30)
        twin.tick_params(labelsize=7)
    fig.supylabel("SoLEXS c/s (blue)")
    fig.tight_layout()
    fig.savefig(out / "reference_flares.png", dpi=110)
    plt.close(fig)


def plot_shapes(shapes: pd.DataFrame, out) -> None:
    columns = ["rise_min", "decay_half_min", "background", "amplitude"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, col in zip(axes, columns, strict=True):
        data = [shapes.loc[shapes.letter == c, col].dropna() for c in CLASSES]
        ax.boxplot(data, tick_labels=list(CLASSES), showfliers=False)
        ax.set_title(col)
        if col in ("background", "amplitude"):
            ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(out / "shape_by_class.png", dpi=110)
    plt.close(fig)


def plot_daily_background(rate: pd.Series, goes: pd.Series, out) -> None:
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.semilogy(rate.resample("1D").quantile(0.1), lw=0.8, label="SoLEXS daily 10th pct (c/s)")
    twin = ax.twinx()
    twin.semilogy(goes.resample("1D").quantile(0.1), color="C3", lw=0.8)
    twin.axhline(1e-6, color="C3", ls="--", lw=0.6)
    twin.set_ylabel("GOES 1-8 Å daily 10th pct (W/m², C1 dashed)", color="C3")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "daily_background.png", dpi=110)
    plt.close(fig)


def plot_hardness(epochs: dict, offsets: np.ndarray, out) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, e in epochs.items():
        ax.plot(offsets, np.nanmedian(e - e[:, :1], axis=0), label=f"{label} (n={len(e)})")
    ax.axvline(0, color="k", ls=":")
    ax.set_xlabel("minutes from GOES start")
    ax.set_ylabel("median Δ log10(hard/soft) vs t−60")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "hardness_before_onset.png", dpi=110)
    plt.close(fig)


def main() -> None:
    cfg = load("detector")["sxr"]
    start, end = (t.tz_localize(None) for t in split_window("train"))
    out = path("reports") / "sxr/figures"
    out.mkdir(parents=True, exist_ok=True)

    joint_all = pd.read_parquet(path("processed") / "joint_1min.parquet")
    flares_all = pd.read_parquet(path("interim") / "goes_flares.parquet")
    joint = joint_all[start:end]
    flares = flares_all[flares_all.start.between(start, end, inclusive="left")]
    rate = split_rate(joint, cfg["min_valid_s"])
    days = rate.notna().sum() / 1440

    shapes = flare_shapes(rate, flares)
    shapes.to_parquet(path("interim") / "sxr_flare_shapes.parquet")
    summary = shapes.groupby("letter")[["rise_min", "decay_half_min", "background", "amplitude"]].quantile(
        [0.1, 0.5, 0.9]
    )
    print(f"train: {len(flares)} GOES flares, {len(shapes)} with SoLEXS coverage, {days:.0f} observed days")
    print(summary.round(1).unstack().to_string())
    print("overlapping fraction:", shapes.groupby("letter").overlapping.mean().round(2).to_dict())
    print("start-to-start gap median (min):", shapes.start.diff().dt.total_seconds().div(60).median())

    grid = pd.DataFrame(
        [
            {"span": s, "n_rise": n, "ratio": r, **score_rule(rising_triggers(rate, s, n, r), shapes, flares, days)}
            for s in RULE_GRID["span"]
            for n in RULE_GRID["n_rise"]
            for r in RULE_GRID["ratio"]
        ]
    )
    grid.to_csv(out.parent / "start_rule_grid.csv", index=False)
    print(grid.round(2).to_string(index=False))

    offsets = np.arange(-60, 11)
    random_times = pd.Series(joint.index[np.random.default_rng(0).choice(len(joint), 3000, replace=False)])
    epochs = {"random": hardness_epochs(joint, random_times, cfg["min_valid_s"], offsets)}
    epochs |= {c: hardness_epochs(joint, shapes.start[shapes.letter == c], cfg["min_valid_s"], offsets) for c in "CMX"}
    for label, e in epochs.items():
        rel = e - e[:, :1]
        print(
            f"hardness {label}: Δ at t-5 {np.nanmedian(rel[:, 55]):+.3f}, at t+5 {np.nanmedian(rel[:, 65]):+.3f}, "
            f"level at t-60 {np.nanmedian(e[:, 0]):.2f}"
        )

    fixture_flares = [
        flares_all[flares_all.start.dt.strftime("%Y-%m-%d") == day].nlargest(1, "peak_flux") for day in FIXTURES
    ]
    sample = pd.concat(
        shapes[shapes.letter == c].sample(n, random_state=0) for c, n in zip(CLASSES, (4, 5, 5, 2), strict=True)
    )
    picks = pd.concat([*fixture_flares, flares_all[flares_all.start.isin(sample.start)]]).sort_values("start")
    full_rate = split_rate(joint_all, cfg["min_valid_s"])
    plot_reference_flares(full_rate, joint_all.goes_xrsb, picks, out)
    plot_shapes(shapes, out)
    plot_daily_background(full_rate, joint_all.goes_xrsb, out)
    plot_hardness(epochs, offsets, out)
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
