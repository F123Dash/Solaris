"""Development-only GOES assessment of the actual SXR/HXR catalogue."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import config
from config import sha256
from evaluate.catalogue import evaluate_catalogue, write_validation


def master_events(master):
    """Use the physical source envelope, SXR peak when present and real trigger."""
    if not master.detected_by.isin(["sxr", "hxr", "both"]).all():
        raise ValueError("unknown detected_by")
    result = pd.DataFrame({"event_id": master.flare_id})
    starts = pd.concat([master.sxr_start, master.hxr_start - pd.Timedelta("10s")], axis=1)
    ends = master[["sxr_end", "hxr_end"]]
    result["start"] = starts.min(axis=1)
    result["peak"] = master.sxr_peak.combine_first(master.hxr_peak)
    result["end"] = ends.max(axis=1)
    result["trigger_time"] = master.trigger_time
    result["goes_class_est"] = master.goes_class_est
    result["detected_by"] = master.detected_by
    if not ((result.start < result.end) & result.peak.between(result.start, result.end)).all():
        raise ValueError("master source envelope is invalid")
    return result


def complete_soft_bins(counts):
    """Complete exposure requires ten finite observed seconds; real zeros count."""
    observed = counts.where(np.isfinite(counts))
    return observed.resample("10s", origin="start_day").count().eq(10)


def intervals(grid, mask):
    """Union only complete, contiguous physical ten-second bins."""
    grid = pd.DatetimeIndex(grid)
    if grid.tz is None or not grid.is_unique or not grid.is_monotonic_increasing:
        raise ValueError("coverage grid must be unique, increasing and timezone aware")
    if len(grid) > 1 and not np.all(np.diff(grid.asi8) == 10_000_000_000):
        raise ValueError("coverage grid must be contiguous at ten seconds")
    mask = np.asarray(mask)
    if mask.dtype != bool or len(mask) != len(grid):
        raise ValueError("coverage mask must be boolean and match grid")
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    first, last = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return pd.DataFrame({"start": grid[first], "end": grid[last - 1] + pd.Timedelta("10s")})


def run(*, data, integration, out):
    data, integration, out = map(Path, (data, integration, out))
    if out.exists():
        raise FileExistsError(out)
    model = config.load("model")
    protocols = dict(
        scope="train and already-inspected validation only; no detector replay or fitting",
        primary=(
            "Actual SXR SXR component with complete ten-second SoLEXS coverage; "
            "class/recall criterion belongs to joint A+B"
        ),
        secondary=(
            "All master rows: own-instrument whole-envelope coverage must equal one; "
            "references use union of full SoLEXS or HEL1OS bins"
        ),
        matching="one-to-one maximum cardinality then minimum absolute peak offset; fixed 3min inclusive tolerance",
        reference_coverage="whole-event coverage equals one; retain all excluded references in audit",
        detection_coverage=(
            "primary full SXR event; secondary full measured source envelope; both requires intersection"
        ),
        classes="SXR estimates copied; no HXR-only class inferred; unknown class excluded from accuracy denominator",
        trigger="actual SXR trigger for primary; minimum known source trigger from master for secondary",
        unmatched="unmatched detections are not established false alarms",
        validation_previously_inspected=True,
        final_test_scored=False,
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "protocol_before_assessment.json").write_text(json.dumps(protocols, indent=2) + "\n", encoding="utf-8")
    all_rows, hashes = [], {}
    goes_path = data / "interim/goes_flares.parquet"
    paths = [
        goes_path,
        Path(__file__),
        config.ROOT / "src/evaluate/catalogue.py",
        config.ROOT / "config/model.yaml",
    ]
    for split in ("train", "val"):
        dates = model["splits"][split]
        begin = pd.Timestamp(dates["start"], tz="UTC").replace(day=1)
        finish = pd.Timestamp(dates["end"], tz="UTC")
        paths += [
            data / "processed/solexs_1s" / f"{month:%Y-%m}.parquet"
            for month in pd.date_range(begin, finish, freq="MS", inclusive="left")
        ]
        paths += [
            integration / split / "sxr_events_UTC.parquet",
            integration / split / "context/master_catalogue_PROVISIONAL.parquet",
        ]
    paths.append(data / "processed/hel1os_10s.parquet")
    before = {os.path.relpath(Path(p).resolve(), config.ROOT): sha256(p) for p in dict.fromkeys(paths)}
    for split in ("train", "val"):
        lo, hi = config.split_window(split)
        grid = pd.date_range(lo, hi, freq="10s", inclusive="left")
        parts = []
        for month in pd.date_range(lo.replace(day=1), hi, freq="MS", inclusive="left"):
            path = data / "processed/solexs_1s" / f"{month:%Y-%m}.parquet"
            paths.append(path)
            table = pd.read_parquet(path, columns=["counts"])
            table.index = pd.to_datetime(table.index, utc=True)
            parts.append(complete_soft_bins(table.counts))
        soft = pd.concat(parts).reindex(grid, fill_value=False)
        native = data / "processed/hel1os_10s.parquet"
        paths.append(native)
        hard = pd.read_parquet(
            native,
            columns=["L", "M", "H", "live_s"],
            filters=[("time", ">=", lo.tz_localize(None)), ("time", "<", hi.tz_localize(None))],
        )
        hard.index = pd.to_datetime(hard.index, utc=True)
        hard = (hard.live_s.eq(10) & np.isfinite(hard[["L", "M", "H"]]).all(axis=1)).reindex(grid, fill_value=False)
        soft_cov, union_cov = intervals(grid, soft.to_numpy()), intervals(grid, (soft | hard).to_numpy())
        selected = out / split
        selected.mkdir()
        soft_cov.to_parquet(selected / "solexs_usable_intervals.parquet", index=False)
        union_cov.to_parquet(selected / "union_usable_intervals.parquet", index=False)
        # Predicate pushdown preserves the untouched test event selection.
        ref = pd.read_parquet(
            goes_path, filters=[("start", ">=", lo.tz_localize(None)), ("start", "<", hi.tz_localize(None))]
        )
        ref["event_id"] = "GOES18_" + ref.flare_id.astype(str)
        for col in ("start", "peak", "end"):
            ref[col] = pd.to_datetime(ref[col], utc=True)
        sxr_path = integration / split / "sxr_events_UTC.parquet"
        master_path = integration / split / "context/master_catalogue_PROVISIONAL.parquet"
        paths += [sxr_path, master_path]
        source = pd.read_parquet(sxr_path)
        master = pd.read_parquet(master_path)
        events = master_events(master)
        own_eligible = master.coverage_frac.eq(1.0)
        audit = events.copy()
        audit["own_instrument_coverage_frac"] = master.coverage_frac
        audit["own_instrument_eligible"] = own_eligible
        audit.to_csv(selected / "all_master_coverage_audit.csv", index=False)
        for kind, detections, coverage in (
            ("sxr_component", source, soft_cov),
            ("all_master", events.loc[own_eligible], union_cov),
        ):
            result = evaluate_catalogue(
                detections,
                ref,
                coverage,
                analysis_start=lo,
                analysis_end=hi,
                anchor="peak",
                tolerance="3min",
                min_coverage=1.0,
            )
            write_validation(result, selected / kind, label=f"{split.upper()} actual {kind}; development only")
            mp = result.per_class.set_index("class_letter").loc["M+"]
            all_rows.append(
                dict(
                    split=split,
                    catalogue=kind,
                    total_source_detections=len(source) if kind == "sxr_component" else len(events),
                    detections_own_instrument_coverage_excluded=0
                    if kind == "sxr_component"
                    else int((~own_eligible).sum()),
                    mplus_eligible=int(mp.eligible),
                    mplus_recovered=int(mp.recovered),
                    mplus_recall=float(mp.recall),
                    **result.summary,
                )
            )
        print(f"{split}: actual SXR and all-master GOES tables saved", flush=True)
    # Hash stable source files and include their size without exposing any credentials.
    hashes = {os.path.relpath(Path(p).resolve(), config.ROOT): sha256(p) for p in dict.fromkeys(paths)}
    if hashes != before:
        raise RuntimeError("an input changed during assessment; results must not be promoted")
    pd.DataFrame(all_rows).to_csv(out / "comparison.csv", index=False)
    result = dict(protocol=protocols, assessments=all_rows, source_sha256=hashes, final_test_scored=False)
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=True) + "\n", encoding="utf-8")
    print(
        pd.DataFrame(all_rows)[
            [
                "split",
                "catalogue",
                "mplus_eligible",
                "mplus_recovered",
                "mplus_recall",
                "class_comparable_pairs",
                "matched_class_letter_accuracy",
                "unmatched_detections",
            ]
        ].to_string(index=False)
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "integration", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
