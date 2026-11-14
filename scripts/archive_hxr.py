"""Run the HXR detector over the whole archive in one pass; never select or score a model."""

import argparse
import json
import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from config import script, sha256
from detect.hxr import HxrSettings
from detect.hxr_compensated_pulse import HxrCompensatedPulseDetector


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def stream_archive(prepared, settings, *, chunk_size=250_000, progress=None):
    """Same per-bin update and formatting as detect_hxr.py; chunks never reset state."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    helper = script("detect_hxr.py")
    detector = HxrCompensatedPulseDetector(settings)
    records, deliveries = [], []
    ready = np.zeros(len(prepared), dtype=bool)
    columns = prepared.columns
    for left in range(0, len(prepared), chunk_size):
        part = prepared.iloc[left : left + chunk_size]
        for offset, (time, values) in enumerate(zip(part.index, part.itertuples(index=False, name=None), strict=True)):
            emitted = detector.update(time, dict(zip(columns, values, strict=True)))
            records.extend(emitted)
            deliveries.extend([time] * len(emitted))
            scores = detector.last_scores
            ready[left + offset] = (
                scores is not None
                and np.isfinite(scores["M"]["z"])
                and (np.isfinite(scores["L"]["z"]) or np.isfinite(scores["H"]["z"]))
            )
        if progress is not None:
            progress(part.index[-1], left + len(part), len(records))
    pending = detector.active_event
    usable = prepared.live_s.eq(10) & prepared[["L", "M", "H"]].notna().all(axis=1)
    physical = prepared.index - pd.Timedelta("10s")
    bins = pd.DataFrame({"native_month": physical.strftime("%Y-%m"), "usable": usable.to_numpy(), "ready": ready})
    monthly = bins.groupby("native_month", sort=True).agg(
        input_bins=("usable", "size"), usable_bins=("usable", "sum"), score_ready_bins=("ready", "sum")
    )
    return dict(
        events=helper._events(records, deliveries, prepared),
        provisional=helper._events(
            [pending] if pending else [], [pd.NaT] if pending else [], prepared, provisional=True
        ),
        usable_intervals=helper.intervals_from_bins(prepared.index, usable),
        ready_intervals=helper.intervals_from_bins(prepared.index, ready),
        monthly=monthly,
        terminal_state=detector.state,
        counts=dict(
            input_bins=len(prepared),
            usable_bins=int(usable.sum()),
            score_ready_bins=int(ready.sum()),
            completed_events=len(records),
            provisional_events=int(pending is not None),
        ),
    )


def run_archive(*, input_path, policy_path, bands_path, sep_path, out):
    paths = dict(
        input=Path(input_path),
        policy=Path(policy_path),
        bands=Path(bands_path),
        sep_intervals=Path(sep_path),
        archive_adapter=Path(__file__),
    )
    before = {name: sha256(path) for name, path in paths.items()}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    save(
        out / "ARCHIVE_CLAIM.json",
        dict(
            created_utc=datetime.now(UTC).isoformat(),
            scope="Post-test descriptive full archive census, not a new blind evaluation or model selection",
            no_retuning=True,
            no_reference_values_loaded=True,
            reset="once at first observation; never at chunk boundaries",
        ),
    )

    def progress(time, bins, count):
        record = dict(
            state="running", through_availability=time, bins_processed=bins, completed_candidates_so_far=count
        )
        save(out / "run_status.json", record)
        print(f"ARCHIVE {time}: {bins:,} bins; {count:,} completed candidates", flush=True)

    save(out / "run_status.json", dict(state="preparing"))
    helper = script("detect_hxr.py")
    raw = pd.read_parquet(paths["input"])
    index = helper._index(raw, "HEL1OS")
    sep = pd.read_parquet(paths["sep_intervals"])
    context = pd.DataFrame({"sep_flag": False}, index=index)
    for interval in sep.itertuples(index=False):
        begin, end = pd.to_datetime([interval.start, interval.end], utc=True)
        context.loc[(index >= begin) & (index < end), "sep_flag"] = True
    policy = yaml.safe_load(paths["policy"].read_text(encoding="utf-8-sig"))
    bands = yaml.safe_load(paths["bands"].read_text(encoding="utf-8-sig"))
    prepared = helper.prepare_bins(
        raw, cdte_threshold_lowered=bands["hel1os"]["cdte_threshold_lowered"], sep_context=context
    )
    del raw, context
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The 'generic' unit for NumPy timedelta", category=DeprecationWarning)
        result = stream_archive(prepared, HxrSettings(**policy["hxr"]), progress=progress)
    for name, key in (
        ("hxr_events", "events"),
        ("provisional_hxr_events", "provisional"),
        ("usable_intervals", "usable_intervals"),
        ("detector_ready_intervals", "ready_intervals"),
    ):
        result[key].to_parquet(out / f"{name}.parquet", index=False)
        result[key].to_csv(out / f"{name}.csv", index=False)
    monthly = result["monthly"]
    event_months = result["events"].start.dt.strftime("%Y-%m").value_counts()
    monthly["completed_events_by_start"] = event_months.reindex(monthly.index, fill_value=0)
    monthly.to_csv(out / "monthly_census.csv")
    assert monthly.completed_events_by_start.sum() == len(result["events"])
    assert before == {name: sha256(path) for name, path in paths.items()}, "archive input changed"
    provenance = dict(
        created_utc=datetime.now(UTC).isoformat(),
        scope="Descriptive full archive census; no reference scoring",
        native_bin_start_range=[index.min(), index.max() + pd.Timedelta("10s")],
        reset_policy="one fresh detector at first bin, continuous across chunks and months",
        end_policy="no forced terminal closure",
        terminal_state=result["terminal_state"],
        counts=result["counts"],
        hxr=policy["hxr"],
        pair_policy=policy["pair_policy"],
        sep="Retrospective supplied processed interval annotation only; never solar-event certification",
        time_convention="UTC; one native bin-start to availability shift of10s",
        input_sha256={str(paths[name].resolve()): digest for name, digest in before.items()},
        scientific_acceptance=False,
        parameters_changed=False,
        held_out_test_rerun=False,
    )
    save(out / "provenance.json", provenance)
    save(out / "run_status.json", dict(state="complete", counts=result["counts"], parameters_changed=False))
    print(json.dumps(result["counts"]), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "policy", "bands", "sep", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    return run_archive(
        input_path=args.input,
        policy_path=args.policy,
        bands_path=args.bands,
        sep_path=args.sep,
        out=args.out,
    )


if __name__ == "__main__":
    main()
