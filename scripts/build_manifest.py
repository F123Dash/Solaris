import hashlib

import matplotlib.pyplot as plt
import pandas as pd

import config
from data_io import coverage, manifest


def fingerprint(man: pd.DataFrame) -> str:
    zips = man[["zip_path", "zip_size"]].drop_duplicates().sort_values("zip_path")
    return hashlib.sha256(zips.to_csv(index=False).encode()).hexdigest()


def plot_daily(cov: pd.DataFrame, path) -> None:
    daily = cov.resample("1D").mean()
    fig, axes = plt.subplots(len(daily.columns), 1, figsize=(14, 4), sharex=True)
    for ax, col in zip(axes, daily.columns, strict=True):
        ax.fill_between(daily.index, daily[col], step="mid")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(col)
    axes[0].set_title("Daily coverage (fraction of valid seconds)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    out, figs = config.path("manifest"), config.path("reports") / "data/figures"
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    solexs = manifest.index_solexs(config.path("raw_solexs"), config.ROOT)
    hel1os = manifest.index_hel1os(config.path("raw_hel1os"), config.ROOT)
    man = pd.concat([solexs, hel1os], ignore_index=True)
    man.to_parquet(out / "manifest.parquet", index=False)
    (out / "manifest_fingerprint.txt").write_text(fingerprint(man) + "\n")

    selected = manifest.select_solexs(solexs)
    segments = manifest.select_hel1os(hel1os)
    selected.to_parquet(out / "solexs_selected.parquet", index=False)
    segments.to_parquet(out / "hel1os_segments.parquet", index=False)
    print(f"SoLEXS {len(selected)} days from {solexs.zip_path.nunique()} zips")
    print(f"HEL1OS {len(segments)} segments from {segments.zip_path.nunique()}/{hel1os.zip_path.nunique()} dumps")

    start = min(selected.date.min(), segments.seg_start.min())
    stop = max(selected.date.max() + pd.Timedelta(days=1), segments.seg_stop.max())
    cov = coverage.build(selected, solexs, segments, hel1os, start, stop)
    cov.to_parquet(out / "coverage_1min.parquet")
    plot_daily(cov, figs / "coverage_daily.png")
    print((cov.resample("QS").mean() * 100).round(1).to_string())


if __name__ == "__main__":
    main()
