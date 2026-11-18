"""Assemble the archive handover, preserving all supplied source events."""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
import yaml

from config import script, sha256


def utc_copy(frame):
    """SXR's producer-confirmed UTC: localize naive copies, never shift clocks."""
    result = frame.copy(deep=True)
    for column in ("start", "peak", "end", "trigger_time"):
        if column in result:
            result[column] = pd.to_datetime(result[column], utc=True)
    return result


def check_sources(sxr, hxr, master, links):
    soft = master.loc[master.sxr_event_id.notna()].set_index("sxr_event_id")
    if soft.index.duplicated().any() or set(soft.index) != set(sxr.event_id):
        raise AssertionError("SXR source preservation failed")
    hard = links.hxr_event_id.dropna()
    if hard.duplicated().any() or set(hard) != set(hxr.event_id):
        raise AssertionError("HXR source preservation failed")
    expected = sxr.set_index("event_id").sort_index()
    actual = soft.loc[expected.index]
    for source, target in (("start", "sxr_start"), ("peak", "sxr_peak"), ("end", "sxr_end")):
        pd.testing.assert_series_equal(expected[source], actual[target], check_names=False, check_index_type=False)
    pd.testing.assert_series_equal(
        expected.goes_class_est.astype("string"),
        actual.goes_class_est.astype("string"),
        check_names=False,
        check_index_type=False,
    )
    pd.testing.assert_series_equal(
        expected.class_uncertainty_dex, actual.class_uncertainty_dex, check_names=False, check_index_type=False
    )
    if not master.loc[master.detected_by.eq("hxr") | master.association_ambiguous, "confidence"].eq("low").all():
        raise AssertionError("HXR-only and ambiguous confidence rule changed")
    return dict(
        sxr_sources_preserved=len(sxr),
        hxr_sources_preserved=len(hxr),
        sxr_time_changes=0,
        sxr_class_changes=0,
        sxr_uncertainty_changes=0,
        every_hxr_has_one_source_link=True,
        hxr_only_and_ambiguous_low=True,
    )


def build(*, sxr_path, archive, data, out, policy_path):
    helper = script("archive_hxr.py")
    archive, out, data, sxr_path = map(Path, (archive, out, data, sxr_path))
    provenance = json.loads((archive / "provenance.json").read_text(encoding="utf-8"))
    status = json.loads((archive / "run_status.json").read_text(encoding="utf-8"))
    if status["state"] != "complete":
        raise ValueError("wait for the existing archive job; never duplicate it")
    sources = [
        sxr_path,
        archive / "hxr_events.parquet",
        archive / "provenance.json",
        Path(policy_path),
        Path(__file__),
    ]
    before = {str(p.resolve()): sha256(p) for p in sources}
    out.mkdir(parents=True, exist_ok=False)
    original = pd.read_parquet(sxr_path)
    sxr = utc_copy(original)
    sxr.to_parquet(out / "sxr_events_UTC.parquet", index=False)
    policy = yaml.safe_load(Path(policy_path).read_text(encoding="utf-8-sig"))
    assembly = script("build_catalogue.py").build_catalogue(
        sxr_path=out / "sxr_events_UTC.parquet",
        hxr_path=archive / "hxr_events.parquet",
        config_path=policy_path,
        output_dir=out / "assembly",
        allow_provisional=True,
    )
    lo, hi = provenance["native_bin_start_range"]
    merge = policy["merge"]
    measured = script("measure_context.py").measure_context(
        master_path=out / "assembly/master_catalogue.parquet",
        data=data,
        out=out / "context",
        start=lo,
        end=hi,
        lag_s=merge["neupert_lag_s"],
        min_coverage=merge["min_coverage"],
        neupert_min_corr=merge["neupert_min_corr"],
    )
    master, hxr = measured["master"], pd.read_parquet(archive / "hxr_events.parquet")
    checks = check_sources(sxr, hxr, master, assembly.links)
    master.to_parquet(out / "master_catalogue.parquet", index=False)
    master.to_csv(out / "master_catalogue.csv", index=False)
    shutil.copyfile(archive / "hxr_events.parquet", out / "hxr_events.parquet")
    shutil.copyfile(archive / "hxr_events.csv", out / "hxr_events.csv")
    shutil.copyfile(out / "assembly/event_associations.parquet", out / "event_associations.parquet")
    shutil.copyfile(out / "assembly/event_associations.csv", out / "event_associations.csv")
    summary = dict(
        scope="Versioned full-archive HXR handover; no model selection or benchmark replay",
        catalogue_status="provisional; scientific acceptance pending",
        sxr_sources=len(sxr),
        hxr_sources=len(hxr),
        master_rows=len(master),
        source_links=len(assembly.links),
        detected_by=master.detected_by.value_counts().to_dict(),
        sxr_source_start_range=[sxr.start.min(), sxr.start.max()],
        native_bin_start_range=[lo, hi],
        source_preservation=checks,
        context={k: v for k, v in measured["summary"].items() if k != "source_hashes"},
        no_part_a_changes=True,
        no_post_test_tuning=True,
        held_out_test_rerun=False,
        online_use="HxrCompensatedPulseDetector.update; final catalogue context/associations are offline",
    )
    helper.save(out / "summary.json", summary)
    assert before == {str(p.resolve()): sha256(p) for p in sources}, "source changed during assembly"
    helper.save(out / "input_sha256.json", {**before, **measured["summary"]["source_hashes"]})
    helper.save(out / "SOURCE_PRESERVATION.json", checks)
    print(
        json.dumps({k: summary[k] for k in ("sxr_sources", "hxr_sources", "master_rows", "source_links")}), flush=True
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sxr", "archive", "data", "out", "policy"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    return build(
        sxr_path=args.sxr,
        archive=args.archive,
        data=args.data,
        out=args.out,
        policy_path=args.policy,
    )


if __name__ == "__main__":
    main()
