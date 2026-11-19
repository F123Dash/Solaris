"""Measure catalogue coverage, fixed-lag Neupert evidence and SEP context over a UTC range or a train/val split.

Confidence rules are provisional review categories, not probabilities. The test split is not offered.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config
from config import sha256
from detect.merge import enrich_catalogue
from evaluate.catalogue import coverage_fractions


def measure_context(*, master_path, data, out, start, end, lag_s, min_coverage, neupert_min_corr):
    if isinstance(lag_s, bool) or not isinstance(lag_s, int) or lag_s % 10:
        raise ValueError("lag_s must be an integer multiple of ten seconds")
    master_path, data, out = Path(master_path), Path(data), Path(out)
    if isinstance(min_coverage, bool) or not np.isfinite(min_coverage) or not 0 < min_coverage <= 1:
        raise ValueError("min_coverage must be within (0, 1]")
    if isinstance(neupert_min_corr, bool) or not np.isfinite(neupert_min_corr) or not -1 <= neupert_min_corr <= 1:
        raise ValueError("neupert_min_corr must be within [-1, 1]")
    master = pd.read_parquet(master_path)
    soft_rows = master.sxr_event_id.notna()
    standin_rows = soft_rows & master["flags"].str.contains(
        r"(?:^|;)(?:goes_reference_standin|not_part_a_detection)(?:;|$)", regex=True, na=False
    )
    sxr_source_kind = (
        "none"
        if not soft_rows.any()
        else "goes_standin"
        if standin_rows.sum() == soft_rows.sum()
        else "mixed"
        if standin_rows.any()
        else "supplied_event_table"
    )
    sxr_description = {
        "none": "No SXR event rows are present. ",
        "goes_standin": "SXR rows use GOES reference events as a temporary stand-in. ",
        "mixed": "SXR rows mix marked GOES stand-ins and supplied event-table records. ",
        "supplied_event_table": "SXR rows come from the supplied event table, with no marked GOES stand-ins. "
        "Producer provenance must be verified separately. ",
    }[sxr_source_kind]
    lo, hi = pd.to_datetime([start, end], utc=True)
    if not lo < hi or lo.value % 10_000_000_000 or hi.value % 10_000_000_000:
        raise ValueError("archive bounds require increasing ten-second UTC boundaries")
    earliest = master[["sxr_start", "hxr_start"]].min(axis=1)
    if not (earliest.ge(lo) & earliest.lt(hi)).all():
        raise ValueError("Master catalogue contains events outside the selected archive range")
    sources = [
        master_path,
        data / "processed/hel1os_10s.parquet",
        data / "reference/hel1os_sep_intervals.csv",
        config.ROOT / "config/model.yaml",
        config.ROOT / "config/bands.yaml",
        Path(__file__),
    ]
    month_paths = [
        data / "processed/solexs_1s" / f"{month:%Y-%m}.parquet"
        for month in pd.date_range(lo.replace(day=1, hour=0, minute=0, second=0), hi, freq="MS", inclusive="left")
    ]
    sources += [p for p in month_paths if p.exists()]
    missing_soft_months = [p.stem for p in month_paths if not p.exists()]
    if (data / "interim/sep_detected.parquet").exists():
        sources.append(data / "interim/sep_detected.parquet")
    source_hashes = {str(p): sha256(p) for p in sources}
    out.mkdir(parents=True, exist_ok=False)
    grid = pd.date_range(lo, hi, freq="10s", inclusive="left")
    soft_parts = []
    for path in month_paths:
        if not path.exists():
            continue
        seconds = pd.read_parquet(path, columns=["counts"])
        seconds.index = pd.to_datetime(seconds.index, utc=True)
        binned = seconds.counts.resample("10s", origin="start_day").agg(["mean", "count", "max"])
        binned["mean"] = binned["mean"].where(binned["count"].eq(10))
        soft_parts.append(binned)
    soft = (
        (
            pd.concat(soft_parts)
            if soft_parts
            else pd.DataFrame(columns=["mean", "count", "max"], index=pd.DatetimeIndex([], tz="UTC"))
        )
        .reindex(grid)
        .astype(float)
    )
    raw = pd.read_parquet(
        data / "processed/hel1os_10s.parquet",
        filters=[("time", ">=", lo.tz_localize(None)), ("time", "<", hi.tz_localize(None))],
    )
    raw.index = pd.to_datetime(raw.index, utc=True)
    hard = raw.reindex(grid)
    valid_hard = hard.live_s.eq(10) & np.isfinite(hard[["L", "M", "H"]]).all(axis=1)
    valid_soft = soft["count"].eq(10) & np.isfinite(soft["mean"])

    context = master[["flare_id"]].copy()
    context["coverage_frac"] = np.nan

    def intervals(mask):
        edges = np.diff(np.r_[False, mask, False].astype(np.int8))
        start, end = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        return pd.DataFrame(
            {
                "start": grid[0] + pd.to_timedelta(start * 10, unit="s"),
                "end": grid[0] + pd.to_timedelta(end * 10, unit="s"),
            }
        )

    windows = {}
    for kind in ("sxr", "hxr", "both"):
        selected = master.loc[master.detected_by.eq(kind)]
        starts = selected.sxr_start if kind == "sxr" else selected.hxr_start - pd.Timedelta("10s")
        ends = selected.sxr_end if kind == "sxr" else selected.hxr_end
        if kind == "both":
            starts = pd.concat([starts, selected.sxr_start], axis=1).min(axis=1)
            ends = pd.concat([ends, selected.sxr_end], axis=1).max(axis=1)
        frame = pd.DataFrame({"event_id": selected.flare_id, "start": starts, "end": ends})
        windows[kind] = frame
        valid = valid_soft if kind == "sxr" else valid_hard if kind == "hxr" else valid_hard & valid_soft
        measured = coverage_fractions(frame, intervals(valid))
        context.loc[context.flare_id.isin(selected.flare_id), "coverage_frac"] = context.flare_id.map(measured)
        print(f"Measured {kind} coverage for {len(selected)} master flares", flush=True)
    all_windows = pd.concat(windows.values()).set_index("event_id")
    boundary = pd.Timestamp("2026-01-01T00:00Z")
    sep_sources = [("reference/hel1os_sep_intervals.csv", lo, min(hi, boundary), "published")]
    if (data / "interim/sep_detected.parquet").exists():
        # The archive detector receives this supplied retrospective table over
        # its complete range. Preserve its positives alongside published ones.
        sep_sources.append(("interim/sep_detected.parquet", lo, hi, "retrospective_computed"))
    interval_tables = []
    for relative, first, last, label in sep_sources:
        path = data / relative
        table = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
        table.start, table.end = pd.to_datetime(table.start, utc=True), pd.to_datetime(table.end, utc=True)
        interval_tables.append((table, first, last, label))
    particle_flags, particle_sources = [], []
    for flare_id in context.flare_id:
        window = all_windows.loc[flare_id]
        flag, labels = False, []
        for table, first, last, label in interval_tables:
            a, b = max(window.start, first), min(window.end, last)
            if b > a:
                flag |= bool(((table.start < b) & (table.end > a)).any())
                labels.append(label)
        particle_flags.append(flag if labels else pd.NA)
        particle_sources.append(";".join(labels))
    context["sep_flag"] = pd.array(particle_flags, dtype="boolean")
    context["sep_source"] = particle_sources
    compression_limit = config.load("bands")["solexs"]["compressed_from_cps"]
    compressed = []
    for flare_id in context.flare_id:
        window = all_windows.loc[flare_id]
        left = soft.index.searchsorted(window.start - pd.Timedelta("10s"), side="right")
        right = soft.index.searchsorted(window.end, side="left")
        values = soft.iloc[left:right]
        any_compressed = values["max"].ge(compression_limit).any()
        complete = len(values) > 0 and values["count"].eq(10).all() and window.start >= lo and window.end <= hi
        compressed.append(True if any_compressed else False if complete else pd.NA)
    context["compressed"] = pd.array(compressed, dtype="boolean")
    signal = pd.DataFrame({"m_rate": (hard.M / 10).where(valid_hard), "solexs_rate": soft["mean"]}, index=grid)
    signal.index += pd.Timedelta("10s")
    signal = signal.rolling(3, min_periods=3).mean()
    signal["dsxr_dt"] = signal.solexs_rate.diff() / 10
    context["neupert_corr"] = np.nan
    details = []
    for row in master.loc[master.detected_by.eq("both")].itertuples():
        times = pd.date_range(
            (row.sxr_start - pd.Timedelta("5min")).ceil("10s"),
            (row.sxr_peak + pd.Timedelta("5min")).floor("10s"),
            freq="10s",
        )
        x = signal.m_rate.reindex(times).to_numpy()
        y = signal.dsxr_dt.reindex(times + pd.Timedelta(seconds=lag_s)).to_numpy()
        common = np.isfinite(x) & np.isfinite(y)
        n, fraction = int(common.sum()), float(common.mean())
        eligible = n >= 30 and fraction >= 0.8 and np.std(x[common]) > 0 and np.std(y[common]) > 0
        corr = float(np.corrcoef(x[common], y[common])[0, 1]) if eligible else np.nan
        context.loc[context.flare_id.eq(row.flare_id), "neupert_corr"] = corr
        details.append(
            dict(
                flare_id=row.flare_id,
                requested_pairs=len(times),
                common_pairs=n,
                common_fraction=fraction,
                lag_s=lag_s,
                smooth_s=30,
                eligible=bool(eligible),
                pearson_r=corr,
            )
        )
    context.to_parquet(out / "measured_context.parquet", index=False)
    context.to_csv(out / "measured_context.csv", index=False)
    pd.DataFrame(details).to_csv(out / "neupert_measurements.csv", index=False)
    enriched = enrich_catalogue(master, context, min_coverage=min_coverage, neupert_min_corr=neupert_min_corr)
    computed = context.set_index("flare_id").sep_source.str.contains("retrospective_computed")
    for i in enriched.index[enriched.flare_id.map(computed).fillna(False)]:
        flags = set(enriched.at[i, "flags"].split(";"))
        flags.add("sep_context_retrospective_computed")
        enriched.at[i, "flags"] = ";".join(sorted(flags))
        if pd.notna(enriched.at[i, "confidence"]) and enriched.at[i, "confidence"] == "high":
            enriched.at[i, "confidence"] = "medium"
    enriched.to_parquet(out / "master_catalogue_PROVISIONAL.parquet", index=False)
    enriched.to_csv(out / "master_catalogue_PROVISIONAL.csv", index=False)
    summary = dict(
        rows=len(enriched),
        measured_coverage=int(enriched.coverage_frac.notna().sum()),
        both_instrument_flares=int(master.detected_by.eq("both").sum()),
        measured_neupert_correlations=int(enriched.neupert_corr.notna().sum()),
        sep_flagged=int(enriched.sep_flag.sum()),
        confidence=enriched.confidence.fillna("unassessed").value_counts().to_dict(),
        rule_status="explicit provisional review categories, not calibrated probabilities",
        confidence_min_coverage=min_coverage,
        neupert_min_corr=neupert_min_corr,
        fixed_lag_s=lag_s,
        lag_basis="caller-supplied fixed lag; no per-flare lag optimisation",
        coverage_rule="physical flare envelope: complete native 10s bins; intersection of SXR/HXR when both",
        compression_rule="any processed one-second rate >= configured threshold; false only with full coverage",
        sxr_source_kind=sxr_source_kind,
        marked_goes_standin_groups=int(standin_rows.sum()),
        pending=("actual SXR events for remaining stand-ins; " if standin_rows.any() else "")
        + "independent confidence validation, onset accuracy, detector threshold validation",
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "README.md").write_text(
        "# Measured master-catalogue context\n\n"
        "This catalogue remains provisional. "
        + sxr_description
        + "Coverage measures the physical flare envelope, using complete native ten-second observations. "
        "Rows detected by both require the intersection of SoLEXS and HEL1OS usable bins; "
        "single-instrument rows use that instrument. "
        "SEP intervals are retrospective published annotations and never exclude flares. Compression "
        "is flagged if any observed "
        "one-second SoLEXS rate crosses the configured threshold; missing measurements cannot "
        "establish a negative flag.\n\n"
        f"Neupert correlation uses caller-supplied lag {lag_s:+d} s (positive = SXR follows "
        f"M), with 30-second trailing averages "
        "and backward differences. It requires 30 common pairs and 80% valid timing coverage. "
        "The caller supplies a fixed lag; the first candidate uses the training median. "
        "This is offline evidence, not live triggering or an independently "
        "validated correlation test.\n\n"
        f"Confidence categories are explicit uncalibrated review rules (coverage >= {min_coverage}, "
        f"r >= {neupert_min_corr}). "
        "HXR-only SEP candidates stay in the table with low confidence. Truncations and ambiguous "
        "associations are low; "
        "recovery backgrounds and GOES stand-ins cannot be high. Unknown evidence remains unknown. "
        "These categories are not calibrated probabilities, and they do not establish final catalogue acceptance.\n",
        encoding="utf-8",
    )
    assert all(sha256(p) == h for p, h in source_hashes.items())
    summary["source_hashes"] = source_hashes
    summary["scope"] = "post-test descriptive full archive; no scoring or model selection"
    summary["native_bin_start_range"] = [lo.isoformat(), hi.isoformat()]
    summary["missing_solexs_months"] = missing_soft_months
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "source_hashes"}, indent=2), flush=True)
    return {"master": enriched, "context": context, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--split", choices=("train", "val"), help="use this split's window instead of --start/--end")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--lag-s", required=True, type=int, help="Fixed lag; positive = SXR derivative follows HXR")
    parser.add_argument("--min-coverage", required=True, type=float)
    parser.add_argument("--neupert-min-corr", required=True, type=float)
    args = parser.parse_args()
    start, end = config.split_window(args.split) if args.split else (args.start, args.end)
    if start is None or end is None:
        parser.error("give --split or both --start and --end")
    return measure_context(
        master_path=args.master,
        data=args.data_root,
        out=args.out,
        start=start,
        end=end,
        lag_s=args.lag_s,
        min_coverage=args.min_coverage,
        neupert_min_corr=args.neupert_min_corr,
    )


if __name__ == "__main__":
    main()
