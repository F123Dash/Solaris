"""Offline SXR/HXR association and provisional master-catalogue assembly."""

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

EVENT_COLUMNS = ("event_id", "start", "peak", "end")
ASSOCIATION_DTYPES = {
    "sxr_event_id": "string",
    "hxr_event_id": "string",
    "detected_by": "string",
    "candidate_sxr_count": "int64",
    "peak_gap_s": "float64",
    "ambiguous": "bool",
}


def _validated_events(events: pd.DataFrame, name: str) -> pd.DataFrame:
    missing = set(EVENT_COLUMNS) - set(events.columns)
    if missing:
        raise ValueError(f"{name} is missing event columns: {sorted(missing)}")
    result = events[list(EVENT_COLUMNS)].copy(deep=True)
    if result.event_id.isna().any():
        raise ValueError(f"{name} event IDs must be nonempty and unique")
    result["event_id"] = result.event_id.astype("string")
    if result.event_id.str.strip().eq("").any() or result.event_id.duplicated().any():
        raise ValueError(f"{name} event IDs must be nonempty and unique")
    for column in ("start", "peak", "end"):
        if any(pd.isna(value) or pd.Timestamp(value).tzinfo is None for value in result[column]):
            raise ValueError(f"{name}.{column} requires explicit timezone-aware timestamps without NaT")
        result[column] = pd.to_datetime(result[column], utc=True)
    if not ((result.start <= result.peak) & (result.peak <= result.end)).all():
        raise ValueError(f"{name} events require start <= peak <= end")
    return result.sort_values(["start", "peak", "event_id"], kind="stable").reset_index(drop=True)


def match_events(sxr: pd.DataFrame, hxr: pd.DataFrame, *, pre_start: str | pd.Timedelta) -> pd.DataFrame:
    """Associate HXR peaks with SXR rising windows: SXR start - pre_start <= HXR peak <= SXR peak.

    One row per HXR event; ties prefer the nearest following SXR peak. SXR events with no HXR get a
    detected_by="sxr" row. Times must be timezone aware."""
    if isinstance(pre_start, bool):
        raise ValueError("pre_start must be a finite nonnegative duration")
    duration = pd.Timedelta(pre_start)
    if pd.isna(duration) or duration < pd.Timedelta(0):
        raise ValueError("pre_start must be a finite nonnegative duration")
    soft, hard = _validated_events(sxr, "SXR"), _validated_events(hxr, "HXR")

    def row(sxr_id, hxr_id, kind, count, gap, ambiguous, start):
        return {
            "sxr_event_id": sxr_id,
            "hxr_event_id": hxr_id,
            "detected_by": kind,
            "candidate_sxr_count": count,
            "peak_gap_s": gap,
            "ambiguous": ambiguous,
            "_start": start,
            "_source_id": hxr_id if hxr_id is not pd.NA else sxr_id,
        }

    rows, assigned_sxr = [], set()
    for event in hard.itertuples(index=False):
        candidates = soft.loc[(soft.start - duration <= event.peak) & (soft.peak >= event.peak)]
        if candidates.empty:
            rows.append(row(pd.NA, event.event_id, "hxr", 0, np.nan, False, event.start))
            continue
        chosen = candidates.sort_values(["peak", "start", "event_id"], kind="stable").iloc[0]
        assigned_sxr.add(chosen.event_id)
        gap = (chosen.peak - event.peak).total_seconds()
        rows.append(
            row(chosen.event_id, event.event_id, "both", len(candidates), gap, len(candidates) > 1, chosen.start)
        )
    rows += [
        row(event.event_id, pd.NA, "sxr", 0, np.nan, False, event.start)
        for event in soft.loc[~soft.event_id.isin(assigned_sxr)].itertuples(index=False)
    ]
    if not rows:
        return pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in ASSOCIATION_DTYPES.items()})
    result = pd.DataFrame(rows).sort_values(["_start", "detected_by", "_source_id"], kind="stable")
    return result[list(ASSOCIATION_DTYPES)].astype(ASSOCIATION_DTYPES).reset_index(drop=True)


MASTER_DTYPES = {
    "flare_id": "string",
    "sxr_start": "datetime64[ns, UTC]",
    "sxr_peak": "datetime64[ns, UTC]",
    "sxr_end": "datetime64[ns, UTC]",
    "hxr_start": "datetime64[ns, UTC]",
    "hxr_peak": "datetime64[ns, UTC]",
    "hxr_end": "datetime64[ns, UTC]",
    "sxr_peak_rate": "float64",
    "hxr_peak_sig": "float64",
    "goes_class_est": "string",
    "class_uncertainty_dex": "float64",
    "detected_by": "string",
    "neupert_corr": "float64",
    "confidence": "string",
    "compressed": "boolean",
    "sep_flag": "boolean",
    "coverage_frac": "float64",
    "flags": "string",
    # Traceability fields supplement the agreed master schema.
    "sxr_event_id": "string",
    "hxr_peak_event_id": "string",
    "hxr_count": "int64",
    "association_ambiguous": "bool",
    "trigger_time": "datetime64[ns, UTC]",
    "catalogue_status": "string",
}


@dataclass(frozen=True)
class CatalogueAssembly:
    """Provisional flare rows and complete source-event association links."""

    master: pd.DataFrame
    links: pd.DataFrame


def _flags(value):
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return set()
    if isinstance(value, str):
        return {part.strip() for part in value.split(";") if part.strip()}
    if isinstance(value, (tuple, list, set)) and all(isinstance(v, str) and ";" not in v for v in value):
        return {part.strip() for part in value if part.strip()}
    raise ValueError("flags must be semicolon-separated text or a collection of individual strings")


def _optional_bool(value, name):
    if pd.isna(value):
        return pd.NA
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be boolean or missing")
    return bool(value)


def _number(value, name, *, required=False):
    if pd.isna(value):
        if required:
            raise ValueError(f"{name} is required for every HXR event")
        return np.nan
    if isinstance(value, (bool, str)) or not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative, or missing when optional")
    return float(value)


def _source_events(events, name):
    times = _validated_events(events, name)
    source = events.copy(deep=True)
    source["event_id"] = source.event_id.astype("string")
    source = source.set_index("event_id").loc[times.event_id].reset_index()
    for column in ("start", "peak", "end"):
        source[column] = times[column]
    source["flags"] = source.get("flags", pd.Series("", index=source.index)).map(_flags)
    for column in ("peak_rate", "peak_sig", "class_uncertainty_dex"):
        required = name == "HXR" and column in {"peak_rate", "peak_sig"}
        source[column] = [
            _number(value, f"{name}.{column}", required=required)
            for value in source.get(column, pd.Series(np.nan, index=source.index))
        ]
    for column, positive_tokens in (
        ("compressed", {"compressed"}),
        ("sep_flag", {"sep", "sep_catalogue", "sep_detected"}),
    ):
        values = []
        for raw, flags in zip(source.get(column, pd.Series(pd.NA, index=source.index)), source["flags"], strict=True):
            value = _optional_bool(raw, f"{name}.{column}")
            if flags & positive_tokens:
                if value is False:
                    raise ValueError(f"{name}.{column} contradicts a positive source flag")
                value = True
            values.append(value)
        source[column] = pd.Series(values, dtype="boolean")
    triggers = []
    for value, start in zip(
        source.get("trigger_time", pd.Series(pd.NaT, index=source.index)), source.start, strict=True
    ):
        if pd.isna(value):
            triggers.append(pd.NaT)
        else:
            stamp = pd.Timestamp(value)
            if stamp.tzinfo is None or stamp < start:
                raise ValueError(f"{name}.trigger_time must be timezone aware and cannot precede start")
            triggers.append(stamp.tz_convert("UTC"))
    source["trigger_time"] = pd.to_datetime(triggers, utc=True)
    if name == "SXR":
        classes = source.get("goes_class_est", pd.Series(pd.NA, index=source.index))
        for value in classes.dropna():
            if not isinstance(value, str) or not re.fullmatch(r"[ABCMX](?:\d+(?:\.\d+)?)?", value):
                raise ValueError("SXR.goes_class_est must be a GOES class string or missing")
        source["goes_class_est"] = classes.astype("string")
        if (source.goes_class_est.isna() & source.class_uncertainty_dex.notna()).any():
            raise ValueError("class uncertainty requires a class estimate")
    return source.set_index("event_id", drop=False).rename_axis("_source_id")


def _any_known(values):
    if any(v is not pd.NA and bool(v) for v in values):
        return True
    return pd.NA if any(pd.isna(v) for v in values) else False


def assemble_catalogue(sxr: pd.DataFrame, hxr: pd.DataFrame, *, pre_start: str | pd.Timedelta) -> CatalogueAssembly:
    """One provisional master row per SXR flare or unmatched HXR event.

    Every matched HXR burst survives in links; the dominant burst is the highest M-band peak. Classes come
    only from SXR. trigger_time is NaT unless every source trigger is known."""
    links = match_events(sxr, hxr, pre_start=pre_start)
    soft, hard = _source_events(sxr, "SXR"), _source_events(hxr, "HXR")
    groups = []
    for event in soft.itertuples():
        selected = links.loc[links.sxr_event_id.eq(event.event_id).fillna(False)]
        groups.append((event.event_id, selected))
    for _, link in links.loc[links.detected_by.eq("hxr")].iterrows():
        groups.append((None, links.loc[links.hxr_event_id.eq(link.hxr_event_id).fillna(False)]))
    rows, link_keys = [], {}
    for soft_id, associations in groups:
        sx = soft.loc[soft_id] if soft_id is not None else None
        hard_ids = associations.hxr_event_id.dropna().tolist()
        bursts = hard.loc[hard_ids]
        selected = (
            bursts.sort_values(["peak_rate", "peak", "event_id"], ascending=[False, True, True]).iloc[0]
            if len(bursts)
            else None
        )
        sources = ([sx] if sx is not None else []) + [row for _, row in bursts.iterrows()]
        flags = set().union(*(row["flags"] for row in sources))
        flags.update(("coverage_unassessed", "confidence_unassessed"))
        flags.add("neupert_unassessed" if sx is not None and len(bursts) else "neupert_not_applicable")
        if len(bursts) > 1:
            flags.add("multiple_hxr_bursts")
        ambiguous = bool(associations.ambiguous.any())
        if ambiguous:
            flags.add("association_ambiguous")
        trigger_times = [row.trigger_time for row in sources]
        trigger = min(trigger_times) if all(pd.notna(t) for t in trigger_times) else pd.NaT
        if pd.isna(trigger):
            flags.add("trigger_time_incomplete")
        if sx is not None and pd.isna(sx.peak_rate):
            flags.add("sxr_rate_unavailable")
        if sx is None or pd.isna(sx.goes_class_est):
            flags.add("class_unavailable")
        key = f"SXR:{soft_id}" if sx is not None else f"HXR:{hard_ids[0]}"
        for index in associations.index:
            link_keys[index] = key
        rows.append(
            {
                "flare_id": "",
                "sxr_start": sx.start if sx is not None else pd.NaT,
                "sxr_peak": sx.peak if sx is not None else pd.NaT,
                "sxr_end": sx.end if sx is not None else pd.NaT,
                "hxr_start": bursts.start.min() if len(bursts) else pd.NaT,
                "hxr_peak": selected.peak if selected is not None else pd.NaT,
                "hxr_end": bursts.end.max() if len(bursts) else pd.NaT,
                "sxr_peak_rate": sx.peak_rate if sx is not None else np.nan,
                "hxr_peak_sig": selected.peak_sig if selected is not None else np.nan,
                "goes_class_est": sx.goes_class_est if sx is not None else pd.NA,
                "class_uncertainty_dex": sx.class_uncertainty_dex if sx is not None else np.nan,
                "detected_by": "both" if sx is not None and len(bursts) else "sxr" if sx is not None else "hxr",
                "neupert_corr": np.nan,
                "confidence": pd.NA,
                "compressed": sx.compressed if sx is not None else pd.NA,
                "sep_flag": _any_known([row.sep_flag for row in sources]),
                "coverage_frac": np.nan,
                "flags": ";".join(sorted(flags)),
                "sxr_event_id": soft_id if sx is not None else pd.NA,
                "hxr_peak_event_id": selected.event_id if selected is not None else pd.NA,
                "hxr_count": len(bursts),
                "association_ambiguous": ambiguous,
                "trigger_time": trigger,
                "catalogue_status": "provisional",
                "_start": min(row.start for row in sources),
                "_key": key,
            }
        )
    if not rows:
        master = pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in MASTER_DTYPES.items()})
        links["flare_id"] = pd.Series(dtype="string")
        return CatalogueAssembly(master, links)
    master = pd.DataFrame(rows).sort_values(["_start", "_key"], kind="stable").reset_index(drop=True)
    dates = master._start.dt.strftime("%Y%m%d")
    sequence = dates.groupby(dates, sort=False).cumcount() + 1
    master["flare_id"] = dates + "_" + sequence.astype(str).str.zfill(4)
    id_by_key = master.set_index("_key").flare_id
    links["flare_id"] = links.index.to_series().map(link_keys).map(id_by_key).astype("string")
    for name, dtype in MASTER_DTYPES.items():
        if dtype.startswith("datetime64"):
            master[name] = pd.to_datetime(master[name], utc=True)
    master = master[list(MASTER_DTYPES)].astype(MASTER_DTYPES)
    return CatalogueAssembly(master, links)


def enrich_catalogue(
    master: pd.DataFrame,
    context: pd.DataFrame,
    *,
    min_coverage: float,
    neupert_min_corr: float,
) -> pd.DataFrame:
    """Attach measured context and uncalibrated confidence categories; unknown values stay unknown."""
    if isinstance(min_coverage, bool) or not np.isfinite(min_coverage) or not 0 < min_coverage <= 1:
        raise ValueError("min_coverage must be within (0, 1]")
    if isinstance(neupert_min_corr, bool) or not np.isfinite(neupert_min_corr) or not -1 <= neupert_min_corr <= 1:
        raise ValueError("neupert_min_corr must be within [-1, 1]")
    if "flare_id" not in master or "flare_id" not in context:
        raise ValueError("master and context require flare_id")
    for name, table in (("master", master), ("context", context)):
        if table.flare_id.isna().any() or table.flare_id.duplicated().any():
            raise ValueError(f"{name} flare_id must be unique and nonmissing")
    if not set(context.flare_id).issubset(master.flare_id):
        raise ValueError("context contains unknown flare IDs")
    result = master.copy(deep=True)
    values = context.set_index("flare_id")
    for index, row in result.iterrows():
        flags = _flags(row["flags"])
        supplied = values.loc[row.flare_id] if row.flare_id in values.index else pd.Series(dtype=object)
        for name in ("coverage_frac", "neupert_corr"):
            value = supplied.get(name, np.nan)
            if pd.isna(value):
                continue
            bound = (0, 1) if name == "coverage_frac" else (-1, 1)
            if isinstance(value, (bool, str)) or not np.isfinite(value) or not bound[0] <= value <= bound[1]:
                raise ValueError(f"invalid {name}")
            if name == "neupert_corr" and row.detected_by != "both":
                raise ValueError("Neupert evidence requires both SXR and HXR")
            result.at[index, name] = float(value)
            flags.discard("coverage_unassessed" if name == "coverage_frac" else "neupert_unassessed")
        for name in ("sep_flag", "compressed"):
            value = _optional_bool(supplied.get(name, pd.NA), f"context.{name}")
            if pd.isna(value):
                continue
            original = _optional_bool(row[name], f"master.{name}")
            positive_flags = {"sep", "sep_catalogue", "sep_detected"} if name == "sep_flag" else {"compressed"}
            if value is False and (original is True or flags & positive_flags):
                raise ValueError(f"context contradicts positive {name}")
            result.at[index, name] = value
            if name == "sep_flag":
                flags.discard("sep_context_unknown")
        coverage, sep = result.at[index, "coverage_frac"], result.at[index, "sep_flag"]
        corr = result.at[index, "neupert_corr"]
        confidence = pd.NA
        if pd.notna(coverage) and coverage < min_coverage:
            confidence = "low"
        elif row.detected_by == "hxr":
            confidence = "low"
        elif "truncated" in flags or row.association_ambiguous:
            confidence = "low"
        elif pd.notna(coverage) and pd.notna(sep):
            if row.detected_by == "both" and pd.notna(corr):
                confidence = "high" if corr >= neupert_min_corr else "medium"
        if (
            pd.notna(confidence)
            and confidence == "high"
            and ("background_recovery" in flags or "background_after_gap" in flags or "goes_reference_standin" in flags)
        ):
            confidence = "medium"
        if pd.notna(confidence):
            flags.discard("confidence_unassessed")
            flags.add("confidence_rule_unvalidated")
        result.at[index, "confidence"] = confidence
        result.at[index, "flags"] = ";".join(sorted(flags))
    return result.astype(MASTER_DTYPES)
