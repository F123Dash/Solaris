"""Coverage-aware HXR candidate validation and GOES stand-in catalogue."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import config
from config import sha256
from detect.merge import assemble_catalogue
from evaluate.catalogue import coverage_fractions, evaluate_catalogue, write_validation
from evaluate.reference import hel1os_fluence_ratios


def validate_run(*, run, data, out, split):
    if split not in {"train", "val"}:
        raise ValueError("This HXR development validator accepts train or val only")
    run, data, out = Path(run), Path(data), Path(out)
    lo, hi = config.split_window(split)
    provenance = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
    actual = [pd.Timestamp(x) for x in provenance["requested_bin_start_range"]]
    if actual != [lo, hi]:
        raise ValueError("Run bounds do not match the configured split and gap")
    input_path = data / "processed/hel1os_10s.parquet"
    source_hash = sha256(input_path)
    if source_hash != provenance["inputs"]["input"]["sha256"]:
        raise ValueError("Validation source differs from the detector's input")
    evidence_paths = [
        input_path,
        data / "reference/hel1os_hxr_flares.csv",
        data / "interim/goes_flares.parquet",
        run / "hxr_events.parquet",
        run / "usable_intervals.parquet",
        Path(__file__),
    ]
    source_hashes = {os.path.relpath(Path(p).resolve(), config.ROOT): sha256(p) for p in evidence_paths}
    out.mkdir(parents=True, exist_ok=False)
    events = pd.read_parquet(run / "hxr_events.parquet")
    coverage = pd.read_parquet(run / "usable_intervals.parquet")
    refs = pd.read_csv(data / "reference/hel1os_hxr_flares.csv")
    for col in ("czt_start", "czt_end", "cdte_start", "cdte_end", "goes_start", "goes_peak", "goes_end"):
        refs[col] = pd.to_datetime(refs[col], utc=True)
    refs = refs.loc[refs.czt_start.ge(lo) & refs.czt_start.lt(hi)].copy()
    refs["event_id"] = refs.no.map(lambda n: f"HEL1OS_{n:03d}")
    refs["start"], refs["end"] = refs.czt_start, refs.czt_end
    reference_result = evaluate_catalogue(
        events, refs, coverage, analysis_start=lo, analysis_end=hi, anchor="start", tolerance="10min", min_coverage=1.0
    )
    write_validation(
        reference_result, out / "hel1os_reference", label=f"{split.upper()} only; selected bright CZT references"
    )
    audit = reference_result.references.copy()
    audit["start_within_20s"] = audit.found & audit.start_offset_s.abs().le(20)
    by_id = events.set_index("event_id")
    audit["trigger_after_goes_start_s"] = (
        pd.to_datetime(audit.detection_id.map(by_id.trigger_time), utc=True) - audit.goes_start
    ).dt.total_seconds()
    audit.to_csv(out / "hel1os_onset_audit.csv", index=False)
    goes = pd.read_parquet(data / "interim/goes_flares.parquet")
    for col in ("start", "peak", "end"):
        goes[col] = pd.to_datetime(goes[col], utc=True)
    goes = goes.loc[goes.start.ge(lo) & goes.start.lt(hi)].copy()
    goes["event_id"] = "GOES18_" + goes.flare_id.astype(str)
    goes_result = evaluate_catalogue(
        events, goes, coverage, analysis_start=lo, analysis_end=hi, anchor="peak", tolerance="10min", min_coverage=1.0
    )
    write_validation(
        goes_result, out / "goes_peak_diagnostic", label=f"{split.upper()} HXR versus GOES; peak ±10min diagnostic"
    )
    raw = pd.read_parquet(
        data / "processed/hel1os_10s.parquet",
        filters=[("time", ">=", lo.tz_localize(None)), ("time", "<", hi.tz_localize(None))],
    )
    raw.index = pd.to_datetime(raw.index, utc=True)
    fluence = hel1os_fluence_ratios(raw, refs, config.load("bands")["hel1os"]["area_cm2"])
    eligibility = []
    for ref in refs.itertuples():
        # Reproduce the reference-centre convention exactly, and separately
        # audit sample/exposure completeness before counting a fluence agreement.
        first, last = ref.czt_start - pd.Timedelta("5s"), ref.czt_end + pd.Timedelta("5s")
        selected = raw.loc[(raw.index >= first) & (raw.index < last)]
        bg = raw.loc[ref.czt_start - pd.Timedelta("15min") : ref.czt_start - pd.Timedelta("5min")]
        expected = int((last - first).total_seconds() / 10)
        full = selected.live_s.eq(10) & np.isfinite(selected[["H", "P"]]).all(axis=1)
        bg_full = bg.live_s.eq(10) & np.isfinite(bg[["H", "P"]]).all(axis=1)
        eligible = len(selected) == expected and bool(full.all()) and len(bg) == 60 and bool(bg_full.all())
        eligibility.append(
            dict(
                no=ref.no,
                expected_event_bins=expected,
                actual_event_bins=len(selected),
                full_event_bins=int(full.sum()),
                background_bins=len(bg),
                full_background_bins=int(bg_full.sum()),
                fluence_eligible=eligible,
            )
        )
    fluence = fluence.merge(pd.DataFrame(eligibility), on="no", validate="one_to_one")
    fluence["czt_within_10pct"] = (fluence.czt_ratio - 1).abs().le(0.1)
    fluence.to_csv(out / "reference_interval_fluence.csv", index=False)
    soft = goes[["event_id", "start", "peak", "end"]].copy()
    soft["flags"] = "goes_reference_standin;not_part_a_detection"
    soft["trigger_time"] = pd.NaT
    soft["reference_goes_class"] = goes.goes_class
    soft.to_parquet(out / "goes_sxr_standin.parquet", index=False)
    assembly = assemble_catalogue(soft, events, pre_start="5min")
    assembly.master.to_parquet(out / "master_catalogue_PROVISIONAL.parquet", index=False)
    assembly.master.to_csv(out / "master_catalogue_PROVISIONAL.csv", index=False)
    assembly.links.to_parquet(out / "event_associations.parquet", index=False)
    assembly.links.to_csv(out / "event_associations.csv", index=False)
    assert assembly.links.hxr_event_id.dropna().nunique() == len(events)
    goes["hxr_associated"] = goes.event_id.isin(
        set(assembly.links.loc[assembly.links.hxr_event_id.notna(), "sxr_event_id"].dropna())
    )
    goes["coverage_frac"] = goes.event_id.map(coverage_fractions(goes, coverage))
    goes["coverage_eligible"] = goes.coverage_frac.eq(1)
    goes.to_csv(out / "goes_rising_window_association_audit.csv", index=False)
    class_rows = []
    for letter in ("A", "B", "C", "M", "X"):
        cohort = goes.loc[goes.goes_class.str.startswith(letter) & goes.coverage_eligible]
        class_rows.append(
            dict(
                class_letter=letter,
                eligible_goes_flares=len(cohort),
                hxr_associated=int(cohort.hxr_associated.sum()),
                fraction_with_hxr=float(cohort.hxr_associated.mean()) if len(cohort) else None,
            )
        )
    pd.DataFrame(class_rows).to_csv(out / "goes_rising_window_by_class.csv", index=False)
    valid_fluence = fluence.loc[fluence.fluence_eligible]
    summary = dict(
        native_bins=len(raw),
        completed_hxr_candidates=len(events),
        reference_flares=len(refs),
        covered_czt_references=int(audit.eligible.sum()),
        associated_czt_references=int(audit.found.sum()),
        czt_onsets_within_20s=int(audit.start_within_20s.sum()),
        fluence_eligible_references=len(valid_fluence),
        czt_fluence_within_10pct=int(valid_fluence.czt_within_10pct.sum()),
        median_czt_fluence_ratio=float(valid_fluence.czt_ratio.median()),
        provisional_master_flares=len(assembly.master),
        master_detected_by=assembly.master.detected_by.value_counts().to_dict(),
        all_hxr_links_preserved=True,
        all_scientific_acceptance_targets_met=False,
        test_data_scored=False,
        production_settings_fitted=False,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        f"# {split.title()} detector and provisional catalogue audit",
        "",
        f"{split.title()} only: {lo} through {hi} (exclusive). Thresholds remain caller-supplied "
        f"candidate choices. This is not final-test acceptance.",
        "",
        f"The detector produced {len(events)} completed candidate events. Of {len(refs)} published "
        f"{split} reference flares, {summary['covered_czt_references']} have full usable coverage, "
        f"{summary['associated_czt_references']} associate within 10 minutes, and only "
        f"{summary['czt_onsets_within_20s']} "
        f"meet the separate 20-second onset target. Misses and late/early starts remain in "
        f"the audit.",
        "",
        f"Reference-window fluence: {len(valid_fluence)} have complete H/P exposure and the "
        f"complete pre-event background window. {summary['czt_fluence_within_10pct']} of these "
        f"agree within 10%; median ratio {summary['median_czt_fluence_ratio']:.3f}. This reproduces "
        f"the existing integration convention: the validator treats published timestamps "
        f"as bin centres; integrate H+P, subtract the [-15,-5] minute median background and "
        f"divide by the CZT-pair 32 cm² area. It tests the processed data/reference integration, "
        f"not automatically the detector's predicted boundaries. Incomplete cases are explicitly "
        f"retained, not counted as validated fluences.",
        "",
        f"The GOES stand-in assembly has {len(assembly.master)} provisional master rows. Every "
        f"HXR source link is preserved. GOES supplies reference times only: no SXR trigger, "
        f"measured SoLEXS rate or estimated class is fabricated. Neupert/confidence/flare-wide "
        f"coverage remain unassessed in this provisional catalogue.",
        "",
        "Two GOES diagnostics are distinct: one-to-one peak association within ±10 minutes, "
        "and the issue's rising-window merge rule (HXR peak between GOES start minus 5 minutes "
        "and GOES peak). Their per-class results describe observed HXR association, not detection "
        "of every SXR flare. Unmatched HXR candidates are not proven false alarms. Full usable "
        "exposure, never model readiness, determines reference eligibility.",
        "",
        "The ~6,000 HEL1OS figure covers a different mission period and is only a sanity reference. "
        "Do not rescale or tune this split-specific count to force it to that total. Final "
        "the test split is not scored here.",
        "",
        "Acceptance remains incomplete: onset accuracy, missed events, post-change/validation "
        "behaviour, false triggers and measured catalogue context need further work. Raw downloads "
        "and the old cleaning project remain paused.",
        "",
    ]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(
        audit.loc[
            audit.eligible & (~audit.found | ~audit.start_within_20s), ["no", "goes_class", "found", "start_offset_s"]
        ].to_string(index=False),
        flush=True,
    )

    assert all(sha256(p) == h for p, h in source_hashes.items())
    evidence = dict(
        source_hashes=source_hashes,
        split=split,
        source_sha256=source_hash,
        detector_run=str(run),
        source_data_root=str(data),
        final_test_scored=False,
        distinction="Reference-interval fluence is not detector-boundary fluence",
    )
    (out / "validation_provenance.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed detect_hxr.py run folder")
    parser.add_argument("--data-root", type=Path, required=True, help="Matching processed/reference/interim dataset")
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="New audit output folder")
    args = parser.parse_args()
    return validate_run(run=args.run, data=args.data_root, out=args.out, split=args.split)


if __name__ == "__main__":
    main()
