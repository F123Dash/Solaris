"""Coverage-aware offline validation of event catalogues."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from data_io.coverage import covered_per_bin


@dataclass(frozen=True)
class CatalogueValidation:
    """Tables retain excluded references and unmatched detections for audit."""

    references: pd.DataFrame
    detections: pd.DataFrame
    per_class: pd.DataFrame
    summary: dict
    matches: pd.DataFrame


def _utc(value, name):
    if pd.isna(value) or pd.Timestamp(value).tzinfo is None:
        raise ValueError(f"{name} requires an explicit timezone-aware timestamp")
    return pd.Timestamp(value).tz_convert("UTC")


def _utc_column(values, name):
    """Whole-column version of _utc: one timezone check instead of one per element."""
    times = pd.to_datetime(pd.Series(values).reset_index(drop=True), utc=False)
    if times.empty:
        return pd.Series(pd.DatetimeIndex([], tz="UTC"))
    if times.isna().any() or times.dt.tz is None:
        raise ValueError(f"{name} requires explicit timezone-aware timestamps")
    return times.dt.tz_convert("UTC")


def _duration(value):
    if isinstance(value, (bool, int, float)):
        raise ValueError("tolerance must be an explicit finite nonnegative duration")
    result = pd.Timedelta(value)
    if pd.isna(result) or result < pd.Timedelta(0):
        raise ValueError("tolerance must be an explicit finite nonnegative duration")
    return result


def _events(frame, name):
    required = {"event_id", "start", "end"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{name} requires event_id, start, end")
    result = frame.copy(deep=True)
    result["event_id"] = result.event_id.astype("string")
    if result.event_id.isna().any() or result.event_id.str.strip().eq("").any() or result.event_id.duplicated().any():
        raise ValueError(f"{name} event IDs must be nonempty and unique")
    for column in ("start", "end", "peak"):
        if column in result:
            result[column] = _utc_column(result[column], f"{name}.{column}").set_axis(result.index)
    if not (result.start < result.end).all():
        raise ValueError(f"{name} requires start < end")
    if "peak" in result and not ((result.start <= result.peak) & (result.peak <= result.end)).all():
        raise ValueError(f"{name} requires start <= peak <= end")
    if "trigger_time" in result:
        result["trigger_time"] = pd.to_datetime(
            [pd.NaT if pd.isna(t) else _utc(t, f"{name}.trigger_time") for t in result.trigger_time],
            utc=True,
        )
        if (result.trigger_time.dropna() < result.loc[result.trigger_time.notna(), "start"]).any():
            raise ValueError(f"{name}.trigger_time cannot precede event start")
    return result.sort_values(["start", "event_id"], kind="stable").reset_index(drop=True)


def _intervals(frame):
    if not {"start", "end"}.issubset(frame.columns):
        raise ValueError("coverage requires start and end columns")
    intervals = sorted(
        zip(_utc_column(frame.start, "coverage.start"), _utc_column(frame.end, "coverage.end"), strict=True)
    )
    merged = []
    for start, end in intervals:
        if start >= end:
            raise ValueError("coverage intervals require start < end")
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def coverage_fractions(events: pd.DataFrame, coverage: pd.DataFrame) -> pd.Series:
    """Fraction of each [start, end) window covered by the union of usable intervals, keyed by event ID."""
    if not {"event_id", "start", "end"}.issubset(events.columns) or events.event_id.duplicated().any():
        raise ValueError("coverage windows require unique event_id, start and end")
    starts = pd.DatetimeIndex(_utc_column(events.start, "events.start"))
    ends = pd.DatetimeIndex(_utc_column(events.end, "events.end"))
    if not (ends > starts).all():
        raise ValueError("coverage windows require positive duration")
    intervals = _intervals(coverage)
    if not intervals or not len(starts):  # nothing observed, or nothing to measure
        return pd.Series(0.0, index=events.event_id.to_numpy(), name="coverage_frac").rename_axis("event_id")
    origin = intervals[0][0]
    seconds = lambda times: np.asarray((pd.DatetimeIndex(times) - origin) / pd.Timedelta("1s"))  # noqa: E731
    edges = np.empty(2 * len(starts))
    edges[::2], edges[1::2] = seconds(starts), seconds(ends)
    observed = covered_per_bin(seconds([a for a, _ in intervals]), seconds([b for _, b in intervals]), edges)[
        ::2
    ]  # diff of [s0, e0, s1, e1, ...] at even positions = covered seconds inside each window
    fraction = np.clip(observed / (edges[1::2] - edges[::2]), 0, 1)
    return pd.Series(fraction, index=events.event_id.to_numpy(), dtype="float64", name="coverage_frac").rename_axis(
        "event_id"
    )


def match_catalogues(
    detections: pd.DataFrame,
    references: pd.DataFrame,
    *,
    anchor: str,
    tolerance: str | pd.Timedelta,
) -> pd.DataFrame:
    """One-to-one maximum-cardinality matches within tolerance, then minimum total time offset."""
    if anchor not in {"start", "peak"}:
        raise ValueError("anchor must be start or peak")
    delta = _duration(tolerance)
    detected, reference = (
        _events(detections, "detections"),
        _events(references, "references"),
    )
    if anchor not in detected or anchor not in reference:
        raise ValueError(f"both catalogues require {anchor} for this matching policy")
    columns = [
        "reference_id",
        "detection_id",
        "anchor_offset_s",
        "reference_candidates",
        "detection_candidates",
    ]
    if reference.empty or detected.empty:
        return pd.DataFrame(columns=columns)
    ordered = detected.sort_values([anchor, "event_id"], kind="stable").reset_index(drop=True)
    times = ordered[anchor].array.as_unit("ns").asi8
    limit = delta.value
    rows, cols, costs, offsets = [], [], [], {}
    for i, stamp in enumerate(reference[anchor]):
        lo = np.searchsorted(times, stamp.value - limit, side="left")
        hi = np.searchsorted(times, stamp.value + limit, side="right")
        for j in range(lo, hi):
            offset = (ordered.iloc[j][anchor] - stamp).total_seconds()
            rows.append(i)
            cols.append(j)
            costs.append(1.0 + abs(offset) / max(delta.total_seconds(), 1e-9))
            offsets[i, j] = offset
    nr, nd = len(reference), len(ordered)
    rcounts = np.bincount(rows, minlength=nr)
    dcounts = np.bincount(cols, minlength=nd)
    # One private dummy per reference permits misses. Its penalty exceeds the
    # total possible real-edge cost, prioritising number recovered over timing.
    graph = coo_matrix(
        (
            costs + [float(2 * nr + 1)] * nr,
            (rows + list(range(nr)), cols + list(range(nd, nd + nr))),
        ),
        shape=(nr, nd + nr),
    ).tocsr()
    row_ids, col_ids = min_weight_full_bipartite_matching(graph)
    return pd.DataFrame(
        [
            (
                reference.iloc[i].event_id,
                ordered.iloc[j].event_id,
                offsets[i, j],
                int(rcounts[i]),
                int(dcounts[j]),
            )
            for i, j in zip(row_ids, col_ids, strict=True)
            if j < nd
        ],
        columns=columns,
    )


def _letter(value):
    if pd.isna(value) or str(value).strip() == "":
        return "unknown"
    text = str(value).strip().upper()
    if not re.fullmatch(r"[ABCMX](?:\d+(?:\.\d+)?)?", text):
        raise ValueError(f"invalid GOES class: {text!r}")
    return text[0]


def evaluate_catalogue(
    detections: pd.DataFrame,
    references: pd.DataFrame,
    coverage: pd.DataFrame,
    *,
    analysis_start,
    analysis_end,
    anchor: str,
    tolerance: str | pd.Timedelta,
    min_coverage: float,
) -> CatalogueValidation:
    """Recall, unmatched events, signed offsets and trigger latency.

    Events whose whole [start, end) is below min coverage stay in the audit tables but cannot match or count.
    Unmatched detections are not proven false alarms."""
    if isinstance(min_coverage, bool) or not np.isfinite(min_coverage) or not 0 < min_coverage <= 1:
        raise ValueError("min_coverage must be finite and in (0, 1]")
    begin, finish = (
        _utc(analysis_start, "analysis_start"),
        _utc(analysis_end, "analysis_end"),
    )
    if begin >= finish:
        raise ValueError("analysis_start must precede analysis_end")
    det, ref = _events(detections, "detections"), _events(references, "references")
    intervals = [(max(a, begin), min(b, finish)) for a, b in _intervals(coverage) if b > begin and a < finish]
    clipped = pd.DataFrame(intervals, columns=["start", "end"])
    for frame in (ref, det):
        frame["in_period"] = (frame.start >= begin) & (frame.start < finish)
        frame["coverage_frac"] = coverage_fractions(frame, clipped).to_numpy()
        frame["eligible"] = frame.in_period & (frame.coverage_frac >= min_coverage)
    ref["class_letter"] = ref.get("goes_class", pd.Series(pd.NA, index=ref.index)).map(_letter)
    det["class_letter"] = det.get("goes_class_est", pd.Series(pd.NA, index=det.index)).map(_letter)
    pairs = match_catalogues(det.loc[det.eligible], ref.loc[ref.eligible], anchor=anchor, tolerance=tolerance)
    matched_refs = pairs.set_index("reference_id")
    ref["detection_id"] = ref.event_id.map(matched_refs.detection_id).astype("string")
    ref["found"] = ref.detection_id.notna()
    candidate_times = det.loc[det.eligible, anchor].sort_values().array.as_unit("ns").asi8
    delta = _duration(tolerance).value
    ref["candidate_detections"] = [
        int(
            np.searchsorted(candidate_times, t.value + delta, side="right")
            - np.searchsorted(candidate_times, t.value - delta, side="left")
        )
        if eligible
        else 0
        for t, eligible in zip(ref[anchor], ref.eligible, strict=True)
    ]
    det["reference_id"] = det.event_id.map(pairs.set_index("detection_id").reference_id).astype("string")
    det["status"] = np.select(
        [~det.in_period, ~det.eligible, det.reference_id.notna()],
        ["outside_period", "coverage_excluded", "matched"],
        default="unmatched",
    )
    by_id = det.set_index("event_id")
    for column in ("start", "peak", "trigger_time"):
        output = "latency_s" if column == "trigger_time" else f"{column}_offset_s"
        baseline = "start" if column == "trigger_time" else column
        ref[output] = np.nan
        if column in det and baseline in ref:
            aligned = pd.to_datetime(ref.detection_id.map(by_id[column]), utc=True)
            ref[output] = (aligned - ref[baseline]).dt.total_seconds()
    ref["detected_class_letter"] = ref.detection_id.map(by_id.class_letter).fillna("unknown")
    comparable = ref.found & ref.class_letter.ne("unknown") & ref.detected_class_letter.ne("unknown")
    ref["class_letter_correct"] = pd.Series(pd.NA, index=ref.index, dtype="boolean")
    ref.loc[comparable, "class_letter_correct"] = (
        ref.loc[comparable, "class_letter"] == ref.loc[comparable, "detected_class_letter"]
    )
    class_rows = []
    for letter in ["A", "B", "C", "M", "X", "unknown", "M+"]:
        class_mask = ref.class_letter.isin(["M", "X"]) if letter == "M+" else ref.class_letter.eq(letter)
        subset = ref.loc[ref.in_period & class_mask]
        eligible = subset.loc[subset.eligible]
        recovered = int(eligible.found.sum())
        class_rows.append(
            (
                letter,
                len(subset),
                len(eligible),
                len(subset) - len(eligible),
                recovered,
                recovered / len(eligible) if len(eligible) else np.nan,
            )
        )
    classes = pd.DataFrame(
        class_rows,
        columns=[
            "class_letter",
            "references",
            "eligible",
            "excluded",
            "recovered",
            "recall",
        ],
    )
    observed_days = sum((b - a).total_seconds() for a, b in intervals) / 86400
    eligible_n, recovered = int(ref.eligible.sum()), int(ref.found.sum())
    unmatched = int(det.status.eq("unmatched").sum())
    summary = {
        "analysis_start": begin.isoformat(),
        "analysis_end": finish.isoformat(),
        "anchor": anchor,
        "tolerance_s": _duration(tolerance).total_seconds(),
        "min_coverage": min_coverage,
        "coverage_policy": "whole_event_interval",
        "observed_days": observed_days,
        "references_in_period": int(ref.in_period.sum()),
        "references_outside_period": int((~ref.in_period).sum()),
        "references_coverage_excluded": int((ref.in_period & ~ref.eligible).sum()),
        "eligible_references": eligible_n,
        "recovered": recovered,
        "recall": recovered / eligible_n if eligible_n else np.nan,
        "eligible_detections": int(det.eligible.sum()),
        "detections_outside_period": int((~det.in_period).sum()),
        "detections_coverage_excluded": int((det.in_period & ~det.eligible).sum()),
        "unmatched_detections": unmatched,
        "unmatched_per_observed_day": unmatched / observed_days if observed_days else np.nan,
        "class_comparable_pairs": int(comparable.sum()),
        "matched_class_letter_accuracy": float(ref.loc[comparable, "class_letter_correct"].mean())
        if comparable.any()
        else np.nan,
    }
    for column in ("start_offset_s", "peak_offset_s", "latency_s"):
        values = ref.loc[ref.found, column].dropna()
        summary[f"{column}_count"] = len(values)
        summary[f"{column}_median"] = float(values.median()) if len(values) else np.nan
        summary[f"{column}_abs_median"] = float(values.abs().median()) if len(values) else np.nan
        summary[f"{column}_abs_p90"] = float(values.abs().quantile(0.9)) if len(values) else np.nan
    return CatalogueValidation(ref, det, classes, summary, pairs)


def write_validation(result: CatalogueValidation, directory: str | Path, *, label: str) -> Path:
    """Write CSV/JSON/Markdown audit products; refuses existing directories."""
    if not isinstance(label, str) or not label.strip():
        raise ValueError("a descriptive report label is required")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    result.references.to_csv(root / "reference_audit.csv", index=False)
    result.detections.to_csv(root / "detection_audit.csv", index=False)
    result.per_class.to_csv(root / "recall_per_class.csv", index=False)
    result.matches.to_csv(root / "matches.csv", index=False)
    summary = {k: None if isinstance(v, float) and not np.isfinite(v) else v for k, v in result.summary.items()}
    (root / "summary.json").write_text(
        json.dumps({"label": label, **summary}, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    pd.DataFrame(result.summary.items(), columns=["metric", "value"]).to_csv(root / "summary.csv", index=False)

    def cell(value):
        if pd.isna(value):
            return "n/a"
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [f"# Catalogue validation: {cell(label)}", "", "| Metric | Value |", "| --- | --- |"]
    lines.extend(f"| {cell(k)} | {cell(v)} |" for k, v in result.summary.items())
    lines.extend(
        [
            "",
            "| Class | References | Eligible | Excluded | Recovered | Recall |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    lines.extend(
        "| " + " | ".join(cell(v) for v in row) + " |" for row in result.per_class.itertuples(index=False, name=None)
    )
    lines.extend(
        [
            "",
            "Offsets are seconds: detection minus reference. Latency uses trigger minus reference start.",
            "Coverage uses the whole event interval and an explicit threshold. Exclusions remain in the audit.",
            "Unmatched detections are not established false alarms. Missing metrics are n/a, not zero.",
            "Class accuracy covers matched pairs with both class letters known; unknown classes are excluded from it.",
            "Matching tolerance and detector settings must be fixed before the final test evaluation.",
            "This report alone does not establish acceptance, causality, class calibration or fluence agreement.",
            "",
        ]
    )
    (root / "validation.md").write_text("\n".join(lines), encoding="utf-8")
    return root
