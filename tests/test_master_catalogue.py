"""Master catalogue assembly, source preservation and measured context."""

from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from detect.hxr import HxrEvent
from detect.merge import MASTER_DTYPES, assemble_catalogue, enrich_catalogue

BASE = pd.Timestamp("2024-10-03", tz="UTC")


def events(rows=()):
    frame = pd.DataFrame(rows, columns=["event_id", "start", "peak", "end", "peak_rate", "peak_sig"])
    for name in ("start", "peak", "end"):
        frame[name] = pd.to_datetime([BASE + pd.Timedelta(seconds=int(x)) for x in frame[name]], utc=True)
    return frame


def soft():
    frame = events([("s1", 100, 700, 1200, 200.0, np.nan)])
    frame["goes_class_est"] = "M5.0"
    frame["class_uncertainty_dex"] = 0.15
    frame["compressed"] = False
    frame["sep_flag"] = False
    return frame


def bursts():
    # Strongest rate and strongest significance belong to DIFFERENT bursts.
    frame = events([("h1", 150, 200, 250, 50.0, 30.0), ("h2", 350, 400, 450, 80.0, 12.0)])
    frame["sep_flag"] = False
    return frame


def assemble(sxr=None, hxr=None):
    return assemble_catalogue(soft() if sxr is None else sxr, bursts() if hxr is None else hxr, pre_start="5min")


def test_multiple_bursts_make_one_flare_and_all_links_survive_with_correct_peak_significance():
    result = assemble()
    row = result.master.iloc[0]
    assert len(result.master) == 1
    assert row.hxr_count == 2
    assert row.detected_by == "both"
    assert row.hxr_start == BASE + pd.Timedelta(seconds=150)
    assert row.hxr_end == BASE + pd.Timedelta(seconds=450)
    assert row.hxr_peak == BASE + pd.Timedelta(seconds=400)
    assert row.hxr_peak_event_id == "h2"
    assert row.hxr_peak_sig == 12  # Not 30 from the other burst.
    assert row.sxr_start == soft().start.iloc[0]
    assert row.sxr_end == soft().end.iloc[0]
    assert result.links.hxr_event_id.tolist() == ["h1", "h2"]
    assert result.links.flare_id.nunique() == 1
    assert "multiple_hxr_bursts" in row["flags"].split(";")


def test_sxr_classification_is_passed_through_unchanged_never_inferred_from_hxr():
    result = assemble().master.iloc[0]
    assert result.goes_class_est == "M5.0"
    assert result.class_uncertainty_dex == 0.15
    assert result.sxr_peak_rate == 200
    assert not result.compressed
    hard_only = assemble(events(), bursts()).master
    assert hard_only.goes_class_est.isna().all()
    assert hard_only.class_uncertainty_dex.isna().all()
    assert hard_only.sxr_peak_rate.isna().all()
    assert hard_only.compressed.isna().all()


def test_unmatched_sources_are_retained_with_nullable_absent_band_times():
    sxr = pd.concat([soft(), events([("s2", 2000, 2300, 2600, 30.0, np.nan)])], ignore_index=True)
    hxr = pd.concat([bursts(), events([("h3", 4000, 4100, 4200, 15.0, 8.0)])], ignore_index=True)
    result = assemble(sxr, hxr)
    assert result.master.detected_by.tolist() == ["both", "sxr", "hxr"]
    assert result.master.hxr_count.tolist() == [2, 0, 1]
    assert pd.isna(result.master.iloc[1].hxr_start)
    assert pd.isna(result.master.iloc[2].sxr_start)
    assert set(result.links.hxr_event_id.dropna()) == {"h1", "h2", "h3"}
    assert set(result.links.sxr_event_id.dropna()) == {"s1", "s2"}
    assert result.links.flare_id.notna().all()


@pytest.mark.parametrize("sxr,hxr", [(False, False), (True, False), (False, True)])
def test_empty_or_one_band_inputs_have_consistent_schema_and_utc_dtypes(sxr, hxr):
    result = assemble(soft() if sxr else events(), bursts() if hxr else events())
    assert list(result.master.columns) == list(MASTER_DTYPES)
    for name, dtype in MASTER_DTYPES.items():
        assert str(result.master[name].dtype) == dtype
    assert len(result.master) == (1 if sxr else 2 if hxr else 0)


def test_context_unknown_is_not_false_zero_or_a_calibrated_confidence():
    sxr, hxr = soft().drop(columns=["sep_flag", "compressed"]), bursts().drop(columns="sep_flag")
    sxr["neupert_corr"], hxr["confidence"] = 0.99, "high"
    sxr["coverage_frac"], hxr["coverage_frac"] = 1.0, 1.0
    row = assemble(sxr, hxr).master.iloc[0]
    assert pd.isna(row.neupert_corr) and pd.isna(row.confidence) and pd.isna(row.coverage_frac)
    assert pd.isna(row.sep_flag) and pd.isna(row.compressed)
    assert row.catalogue_status == "provisional"
    assert "confidence_unassessed" in row["flags"]


@pytest.mark.parametrize(
    "soft_sep,hard_sep,expected",
    [(False, False, False), (False, True, True), (pd.NA, False, pd.NA), (pd.NA, True, True)],
)
def test_sep_or_preserves_positive_evidence_and_unknowns(soft_sep, hard_sep, expected):
    sxr, hxr = soft(), bursts()
    sxr["sep_flag"], hxr["sep_flag"] = soft_sep, hard_sep
    actual = assemble(sxr, hxr).master.iloc[0].sep_flag
    assert pd.isna(actual) if expected is pd.NA else actual == expected


def test_positive_source_flags_are_preserved_and_can_supply_missing_metadata():
    sxr, hxr = soft().drop(columns="compressed"), bursts().drop(columns="sep_flag")
    sxr["flags"] = ["compressed;custom_source_note"]
    hxr["flags"] = [("sep", "truncated"), ("rejoined",)]
    row = assemble(sxr, hxr).master.iloc[0]
    assert row.compressed and row.sep_flag
    assert {"compressed", "custom_source_note", "sep", "truncated", "rejoined"}.issubset(row["flags"].split(";"))


def test_ambiguous_association_is_not_hidden_by_aggregation():
    sxr = pd.concat([soft(), events([("s2", 110, 600, 1100, 100.0, np.nan)])], ignore_index=True)
    result = assemble(sxr, bursts().iloc[:1])
    both = result.master.loc[result.master.detected_by.eq("both")].iloc[0]
    assert both.sxr_event_id == "s2"
    assert both.association_ambiguous
    assert result.links.loc[result.links.hxr_event_id.notna(), "candidate_sxr_count"].tolist() == [2]
    assert "association_ambiguous" in both["flags"]


def test_all_known_triggers_use_earliest_actual_time_not_peak():
    sxr, hxr = soft(), bursts()
    sxr["trigger_time"] = [BASE + pd.Timedelta(seconds=180)]
    hxr["trigger_time"] = [BASE + pd.Timedelta(seconds=x) for x in (170, 370)]
    assert assemble(sxr, hxr).master.iloc[0].trigger_time == BASE + pd.Timedelta(seconds=170)
    sxr["trigger_time"] = pd.NaT
    row = assemble(sxr, hxr).master.iloc[0]
    assert pd.isna(row.trigger_time)
    assert "trigger_time_incomplete" in row["flags"]


def test_ids_use_utc_observation_start_dates_reset_daily_and_ignore_input_order():
    sxr = events([("s_late", 86400, 86500, 86600, 20, np.nan), ("s_early", -10, 0, 50, 20, np.nan)])
    result = assemble(sxr, events()).master
    assert result.flare_id.tolist() == ["20241002_0001", "20241004_0001"]
    assert_frame_equal(result, assemble(sxr.iloc[::-1], events()).master)
    original = assemble().master
    assert_frame_equal(original, assemble(soft().iloc[::-1], bursts().iloc[::-1]).master)


def test_equal_rate_peak_uses_earliest_time_then_id():
    hard = events([("b", 150, 300, 350, 20, 10), ("z", 150, 200, 250, 20, 30), ("a", 150, 200, 250, 20, 8)])
    row = assemble(hxr=hard).master.iloc[0]
    assert row.hxr_peak_event_id == "a" and row.hxr_peak_sig == 8


def test_hxr_dataclass_contract_is_accepted_without_losing_source_flags():
    event = HxrEvent("native", BASE, BASE, BASE, 40.0, 3.0, BASE, ("pair_LM",), 12.0)
    hxr = pd.DataFrame([asdict(event)])
    row = assemble(events(), hxr).master.iloc[0]
    assert row.hxr_peak_sig == 12
    assert "pair_LM" in row["flags"]
    assert row.trigger_time == BASE


def test_inputs_and_source_specific_columns_are_unchanged():
    sxr, hxr = soft(), bursts()
    sxr["kevin_metadata"], hxr["fluence_diagnostic"] = "original", 42
    before_soft, before_hard = sxr.copy(deep=True), hxr.copy(deep=True)
    assemble(sxr, hxr)
    assert_frame_equal(sxr, before_soft)
    assert_frame_equal(hxr, before_hard)


def test_missing_optional_soft_rate_and_class_are_flagged_without_borrowing_goes_class():
    sxr = soft().drop(columns=["peak_rate", "goes_class_est", "class_uncertainty_dex"])
    sxr["goes_class"] = "X9.0"  # A reference class is not a SXR estimate.
    row = assemble(sxr, bursts()).master.iloc[0]
    assert pd.isna(row.sxr_peak_rate) and pd.isna(row.goes_class_est)
    assert {"class_unavailable", "sxr_rate_unavailable"}.issubset(row["flags"].split(";"))


@pytest.mark.parametrize(
    "case",
    [
        "negative_rate",
        "missing_hard_rate",
        "missing_sig",
        "bad_sep",
        "bad_flags",
        "contradictory_compression",
        "contradictory_sep",
        "naive_trigger",
        "early_trigger",
        "bad_class",
        "uncertainty_without_class",
    ],
)
def test_invalid_metadata_is_rejected_before_silent_corruption(case):
    sxr, hxr = soft(), bursts()
    if case == "negative_rate":
        hxr["peak_rate"] = -1.0
    elif case == "missing_hard_rate":
        hxr = hxr.drop(columns="peak_rate")
    elif case == "missing_sig":
        hxr["peak_sig"] = np.nan
    elif case == "bad_sep":
        hxr["sep_flag"] = "false"
    elif case == "bad_flags":
        hxr["flags"] = 123
    elif case == "contradictory_compression":
        sxr["flags"] = "compressed"
    elif case == "contradictory_sep":
        hxr["flags"] = "sep"
    elif case == "naive_trigger":
        sxr["trigger_time"] = BASE.tz_localize(None)
    elif case == "early_trigger":
        sxr["trigger_time"] = BASE
    elif case == "bad_class":
        sxr["goes_class_est"] = "banana"
    else:
        sxr["goes_class_est"] = pd.NA
    with pytest.raises(ValueError):
        assemble(sxr, hxr)


def test_parquet_roundtrip_preserves_nullable_context_and_source_links(tmp_path):
    result = assemble()
    for name, frame in (("master", result.master), ("links", result.links)):
        path = tmp_path / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        assert_frame_equal(frame, pd.read_parquet(path))


def master():
    times = pd.to_datetime(["2024-07-17T00:00Z", "2024-07-17T00:02Z", "2024-07-17T00:10Z"])
    sxr = pd.DataFrame(dict(event_id=["s"], start=[times[0]], peak=[times[1]], end=[times[2]]))
    hxr = pd.DataFrame(
        dict(
            event_id=["h"],
            start=[times[0]],
            peak=[times[1]],
            end=[times[2]],
            peak_rate=[10.0],
            peak_sig=[7.0],
            sep_flag=[False],
        )
    )
    return assemble_catalogue(sxr, hxr, pre_start="5min").master


def test_measured_fields_replace_unknowns_and_preserve_inputs():
    base = master()
    before = base.copy(deep=True)
    context = pd.DataFrame(
        dict(flare_id=base.flare_id, coverage_frac=[1.0], neupert_corr=[0.8], sep_flag=[False], compressed=[False])
    )
    result = enrich_catalogue(base, context, min_coverage=0.9, neupert_min_corr=0.5)
    assert result.confidence.iloc[0] == "high"
    assert result.neupert_corr.iloc[0] == 0.8
    assert "confidence_rule_unvalidated" in result["flags"].iloc[0]
    assert "coverage_unassessed" not in result["flags"].iloc[0]
    assert_frame_equal(base, before)


def test_unknown_context_does_not_invent_confidence_or_coverage():
    base = master()
    result = enrich_catalogue(base, pd.DataFrame({"flare_id": []}), min_coverage=0.9, neupert_min_corr=0.5)
    assert pd.isna(result.confidence.iloc[0])
    assert pd.isna(result.coverage_frac.iloc[0])


@pytest.mark.parametrize("flag", ["background_recovery", "background_after_gap", "goes_reference_standin"])
def test_recovery_and_goes_standins_cannot_claim_high_confidence(flag):
    base = master()
    base.loc[0, "flags"] += ";" + flag
    context = pd.DataFrame(dict(flare_id=base.flare_id, coverage_frac=[1.0], neupert_corr=[0.8], sep_flag=[False]))
    result = enrich_catalogue(base, context, min_coverage=0.9, neupert_min_corr=0.5)
    assert result.confidence.iloc[0] == "medium"


def test_sep_retains_hxr_only_event_at_low_confidence():
    base = master()
    base.loc[0, "detected_by"] = "hxr"
    context = pd.DataFrame(dict(flare_id=base.flare_id, coverage_frac=[1.0], sep_flag=[True]))
    result = enrich_catalogue(base, context, min_coverage=0.9, neupert_min_corr=0.5)
    assert len(result) == 1
    assert result.sep_flag.iloc[0]
    assert result.confidence.iloc[0] == "low"


@pytest.mark.parametrize("name,value", [("coverage_frac", 1.1), ("neupert_corr", np.inf), ("sep_flag", 1)])
def test_invalid_measurements_are_rejected(name, value):
    base = master()
    context = pd.DataFrame({"flare_id": base.flare_id, name: [value]})
    with pytest.raises(ValueError):
        enrich_catalogue(base, context, min_coverage=0.9, neupert_min_corr=0.5)


def test_positive_source_sep_annotation_cannot_be_erased():
    base = master()
    base.loc[0, "sep_flag"] = True
    context = pd.DataFrame(dict(flare_id=base.flare_id, sep_flag=[False]))
    with pytest.raises(ValueError, match="contradicts"):
        enrich_catalogue(base, context, min_coverage=0.9, neupert_min_corr=0.5)


@pytest.mark.parametrize("sep", [True, False, pd.NA])
@pytest.mark.parametrize("coverage", [1.0, 0.8, np.nan])
def test_all_hxr_only_events_are_low_even_when_context_is_unknown(sep, coverage):
    base = master()
    base.loc[0, "detected_by"] = "hxr"
    base.loc[0, "sep_flag"] = pd.NA
    before = base.copy(deep=True)
    context = pd.DataFrame(dict(flare_id=base.flare_id, coverage_frac=[coverage], sep_flag=[sep]))
    result = enrich_catalogue(base, context, min_coverage=0.9, neupert_min_corr=0.5)
    assert result.confidence.iloc[0] == "low"
    assert_frame_equal(base, before)
    if pd.isna(sep):
        assert pd.isna(result.sep_flag.iloc[0])
    if pd.isna(coverage):
        assert pd.isna(result.coverage_frac.iloc[0])
