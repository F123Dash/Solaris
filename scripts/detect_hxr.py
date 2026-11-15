"""Run the compensated-pulse HXR detector on processed ten-second HEL1OS counts (train/val only).

Settings come from config/hxr.yaml; existing outputs are never overwritten."""

import argparse
import inspect
import json
from dataclasses import asdict, fields
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import config
from config import sha256
from detect.hxr import BIN, DETECT_BANDS, HxrDetector, HxrEvent, HxrSettings
from detect.hxr_compensated_pulse import HxrCompensatedPulseDetector
from detect.hxr_confirmation_background import HxrConfirmationBackgroundDetector

ENGINE = "detect.hxr_compensated_pulse.HxrCompensatedPulseDetector"


def _utc(value, name, *, native_utc=False):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or (stamp.tzinfo is None and not native_utc):
        raise ValueError(f"{name} must have an explicit timezone")
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _index(frame, name):
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(f"{name} must have a DatetimeIndex of native UTC bin starts")
    times = pd.to_datetime(frame.index, utc=True)  # the processed naive index is documented UTC.
    if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError(f"{name} timestamps must be valid, unique and ordered")
    if np.any(times.as_unit("ns").asi8 % BIN.value):
        raise ValueError(f"{name} timestamps must lie on the ten-second UTC grid")
    return times


def prepare_bins(raw: pd.DataFrame, *, cdte_threshold_lowered, sep_context: pd.DataFrame | None = None):
    """Adapt a native processed table without interpolation, smoothing or refilling.

    Counts stay summed per ten-second bin and missing timestamps are not bridged. SEP context shares the
    bin-start index; unknown stays unknown and never masks data."""
    required = {*DETECT_BANDS, "live_s"}
    if not required.issubset(raw.columns):
        raise ValueError(f"input is missing required columns: {sorted(required - set(raw.columns))}")
    frame = raw[list(DETECT_BANDS) + ["live_s"]].copy(deep=True)
    frame.index = _index(raw, "HEL1OS")
    for column in frame:
        if not pd.api.types.is_numeric_dtype(frame[column]) or pd.api.types.is_bool_dtype(frame[column]):
            raise ValueError(f"{column} must contain numeric counts/exposure, not text or booleans")
        values = frame[column].to_numpy(dtype=float, na_value=np.nan)
        upper = 10 if column == "live_s" else np.inf
        if np.isinf(values).any() or ((values[np.isfinite(values)] < 0) | (values[np.isfinite(values)] > upper)).any():
            raise ValueError(f"{column} must be nonnegative, finite or NaN; live_s cannot exceed ten")
        frame[column] = values
    # The band configuration's calendar threshold is documented in UTC.
    change = _utc(cdte_threshold_lowered, "cdte_threshold_lowered", native_utc=True)
    if change.value % BIN.value:
        raise ValueError("CdTe threshold change must lie on the ten-second UTC grid")
    frame["cdte_epoch"] = np.where(frame.index >= change, "after", "before")
    flags = pd.Series(pd.NA, index=frame.index, dtype="boolean")
    if sep_context is not None:
        if "sep_flag" not in sep_context:
            raise ValueError("SEP context requires sep_flag")
        context = sep_context.copy(deep=True)
        context.index = _index(context, "SEP context")
        if any(not pd.isna(v) and not isinstance(v, (bool, np.bool_)) for v in context.sep_flag):
            raise ValueError("SEP context must contain boolean flags or missing values")
        flags = context.sep_flag.astype("boolean").reindex(frame.index)
    frame["sep_known"] = flags.notna()
    frame["sep_flag"] = flags.fillna(False).astype(bool)
    frame.index = (frame.index + BIN).rename("available_time")
    return frame


def intervals_from_bins(availability: pd.DatetimeIndex, selected) -> pd.DataFrame:
    """Union selected physical [availability-10s, availability) intervals."""
    times = availability[np.asarray(selected, dtype=bool)]
    rows = []
    for end in times:
        start = end - BIN
        if rows and start == rows[-1][1]:
            rows[-1][1] = end
        else:
            rows.append([start, end])
    result = pd.DataFrame(rows, columns=["start", "end"])
    for column in result:
        result[column] = pd.to_datetime(result[column], utc=True)
    return result


def _events(records, deliveries, prepared, *, provisional=False):
    rows = []
    for event, delivery in zip(records, deliveries, strict=True):
        row = asdict(event)
        flags = set(row["flags"])
        if provisional:
            flags.update(("end_of_archive", "provisional"))
        context = prepared.loc[event.start : event.end]
        expected = (event.end - event.start) // BIN + 1
        row["sep_flag"] = (
            True
            if "sep" in flags or context.sep_flag.any()
            else False
            if len(context) == expected and context.sep_known.all()
            else pd.NA
        )
        if pd.isna(row["sep_flag"]):
            flags.add("sep_context_unknown")
        row["flags"] = ";".join(sorted(flags))
        row["delivery_time"] = delivery
        row["event_status"] = "provisional" if provisional else "completed"
        rows.append(row)
    columns = list(HxrEvent.__dataclass_fields__) + ["sep_flag", "delivery_time", "event_status"]
    result = pd.DataFrame(rows, columns=columns)
    for column in ("start", "peak", "end", "trigger_time", "delivery_time"):
        result[column] = pd.to_datetime(result[column], utc=True)
    for column in ("peak_rate", "background", "peak_sig"):
        result[column] = result[column].astype(float)
    for column in ("event_id", "flags", "event_status"):
        result[column] = result[column].astype("string")
    result["sep_flag"] = result.sep_flag.astype("boolean")
    return result


def detect_bins(prepared, settings):
    """Run the detector over prepared bins; add versioned output and coverage only."""
    detector = HxrCompensatedPulseDetector(settings)
    records, deliveries, ready = [], [], []
    for time, values in zip(prepared.index, prepared.itertuples(index=False, name=None), strict=True):
        emitted = detector.update(time, dict(zip(prepared.columns, values, strict=True)))
        records.extend(emitted)
        deliveries.extend([time] * len(emitted))
        scores = detector.last_scores
        ready.append(
            scores is not None
            and np.isfinite(scores["M"]["z"])
            and (np.isfinite(scores["L"]["z"]) or np.isfinite(scores["H"]["z"]))
        )
    pending = detector.active_event
    usable = prepared.live_s.eq(10) & prepared[list(DETECT_BANDS)].notna().all(axis=1)
    return dict(
        events=_events(records, deliveries, prepared),
        provisional=_events([pending] if pending else [], [pd.NaT] if pending else [], prepared, provisional=True),
        usable_intervals=intervals_from_bins(prepared.index, usable),
        ready_intervals=intervals_from_bins(prepared.index, ready),
        terminal_state=detector.state,
        counts=dict(
            input_bins=len(prepared),
            usable_bins=int(usable.sum()),
            score_ready_bins=int(np.count_nonzero(ready)),
            completed_events=len(records),
            provisional_events=int(pending is not None),
        ),
    )


def run_detector(*, input_path, config_path, bands_path, start, end, output_dir, label, split, sep_path=None):
    """Explicit candidate/config and bounded train/val selection; never test."""
    if split not in {"train", "val"}:
        raise ValueError("only train/val development runs are allowed; final test is reserved")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("a descriptive label is required")
    begin, finish = _utc(start, "start"), _utc(end, "end")
    model = config.load("model")
    allowed = model["splits"][split]
    lower, upper = pd.Timestamp(allowed["start"], tz="UTC"), pd.Timestamp(allowed["end"], tz="UTC")
    if split == "val":
        lower += pd.Timedelta(hours=model["split_gap_h"])
    if not lower <= begin < finish <= upper or begin.value % 10_000_000_000 or finish.value % 10_000_000_000:
        raise ValueError("range must be ten-second UTC boundaries inside the selected development split")
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(destination)
    paths = dict(
        input=Path(input_path),
        config=Path(config_path),
        bands=Path(bands_path),
        engine=Path(inspect.getfile(HxrCompensatedPulseDetector)),
        base_engine=Path(inspect.getfile(HxrDetector)),
        confirmation_base=Path(inspect.getfile(HxrConfirmationBackgroundDetector)),
        adapter=Path(__file__),
        runner=Path(__file__),
        model=config.ROOT / "config/model.yaml",
    )
    if sep_path is not None:
        paths["sep_context"] = Path(sep_path)
    before = {name: sha256(path) for name, path in paths.items()}
    policy = yaml.safe_load(paths["config"].read_text(encoding="utf-8-sig"))
    if (
        not isinstance(policy, dict)
        or policy.get("implementation") != ENGINE
        or policy.get("pair_policy") != "LM_or_MH"
    ):
        raise ValueError("config must explicitly select the compensated-pulse engine and LM_or_MH")
    parameters = policy.get("hxr")
    required = {field.name for field in fields(HxrSettings)}
    if not isinstance(parameters, dict) or set(parameters) != required:
        raise ValueError("hxr config must supply exactly all six detector settings")
    if any(isinstance(value, bool) for value in parameters.values()):
        raise ValueError("detector settings cannot be booleans")
    if not all(isinstance(parameters[name], str) for name in ("window", "merge_gap")):
        raise ValueError("window and merge_gap must be explicit duration strings")
    settings = HxrSettings(**parameters)
    bands = yaml.safe_load(paths["bands"].read_text(encoding="utf-8-sig"))
    if not isinstance(bands, dict) or "cdte_threshold_lowered" not in bands.get("hel1os", {}):
        raise ValueError("bands require hel1os.cdte_threshold_lowered")
    raw = pd.read_parquet(
        paths["input"],
        filters=[("time", ">=", begin.tz_localize(None)), ("time", "<", finish.tz_localize(None))],
    )
    times = _index(raw, "HEL1OS")
    raw = raw.loc[(times >= begin) & (times < finish)]
    if raw.empty:
        raise ValueError("no observations in requested development range")
    context = pd.read_parquet(paths["sep_context"]) if sep_path is not None else None
    prepared = prepare_bins(raw, cdte_threshold_lowered=bands["hel1os"]["cdte_threshold_lowered"], sep_context=context)
    result = detect_bins(prepared, settings)
    after = {name: sha256(path) for name, path in paths.items()}
    if after != before:
        raise RuntimeError("an input or source changed during detection")
    destination.mkdir(parents=True, exist_ok=False)
    for name, key in [
        ("hxr_events", "events"),
        ("provisional_hxr_events", "provisional"),
        ("usable_intervals", "usable_intervals"),
        ("detector_ready_intervals", "ready_intervals"),
    ]:
        result[key].to_parquet(destination / f"{name}.parquet", index=False)
        result[key].to_csv(destination / f"{name}.csv", index=False)
    metadata = dict(
        created_utc=datetime.now(UTC).isoformat(),
        label=label,
        split=split,
        implementation=ENGINE,
        hxr=parameters,
        requested_bin_start_range=[begin.isoformat(), finish.isoformat()],
        inputs={name: dict(path=str(path.resolve()), sha256=after[name]) for name, path in paths.items()},
        counts=result["counts"],
        terminal_state=result["terminal_state"],
        time_convention="UTC completed-bin availability; native bin-start labels shifted once by10 seconds",
        end_policy="unfinished confirmed events remain separate provisional records; no forced close",
        scientific_status="development candidate, not accepted production or final freeze",
        final_test_scored=False,
    )
    (destination / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (destination / "README.md").write_text(
        "# Compensated-pulse development candidate\n\n"
        "This runner selects the reviewed compensated-pulse engine. "
        "The algorithm is unchanged from the recorded trial. Counts are per 10-second bin; rates are M counts/s. "
        "Times are UTC availability times, with later delivery times saved separately. "
        "Partial bins, zero exposure and gaps are preserved. Provisional events are not forced closed. "
        "Coverage, SEP annotation and source hashes follow the shared input adapter. "
        "These outputs do not establish scientific acceptance or authorize final-test evaluation.\n",
        encoding="utf-8",
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "config", "bands", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--sep-context", type=Path)
    args = parser.parse_args(argv)
    result = run_detector(
        input_path=args.input,
        config_path=args.config,
        bands_path=args.bands,
        start=args.start,
        end=args.end,
        output_dir=args.out,
        label=args.label,
        split=args.split,
        sep_path=args.sep_context,
    )
    print(f"Saved {len(result['events'])} completed candidate events to {args.out}")
    return result


if __name__ == "__main__":
    main()
