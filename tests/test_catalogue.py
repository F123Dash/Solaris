"""Independent validation fixtures: exposure, assignment and metric arithmetic."""

import itertools
import json

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from evaluate.catalogue import coverage_fractions, evaluate_catalogue, match_catalogues, write_validation

BASE = pd.Timestamp("2024-07-17", tz="UTC")


def stamp(seconds):
    return BASE + pd.Timedelta(seconds=seconds)


def events(rows=()):
    frame = pd.DataFrame(rows, columns=["event_id", "start", "peak", "end"])
    for column in ("start", "peak", "end"):
        frame[column] = pd.to_datetime([stamp(x) for x in frame[column]], utc=True)
    return frame


def coverage(rows=((0, 86400),)):
    return pd.DataFrame([(stamp(a), stamp(b)) for a, b in rows], columns=["start", "end"])


def evaluate(det, ref, cov=None, **kwargs):
    settings = dict(analysis_start=BASE, analysis_end=stamp(86400), anchor="peak", tolerance="3min", min_coverage=1.0)
    settings.update(kwargs)
    return evaluate_catalogue(det, ref, coverage() if cov is None else cov, **settings)


def test_coverage_unions_overlap_and_adjacency_without_counting_gaps():
    ref = events([("r", 0, 50, 100), ("gap", 80, 90, 100), ("right", 100, 105, 110)])
    result = coverage_fractions(ref, coverage([(0, 20), (10, 30), (30, 50), (60, 80), (100, 110)]))
    assert result["r"] == pytest.approx(0.7)
    assert result["gap"] == 0
    assert result["right"] == 1


def test_global_matching_recovers_pair_that_nearest_first_greedy_loses():
    # r1 is closest to d1, but r2 can only use d1; maximum recovery uses r1-d2.
    ref = events([("r1", 0, 10, 30), ("r2", 0, 14, 30)])
    det = events([("d1", 0, 11, 30), ("d2", 0, 7, 30)])
    pairs = match_catalogues(det, ref, anchor="peak", tolerance="4s")
    assert dict(zip(pairs.reference_id, pairs.detection_id, strict=True)) == {"r1": "d2", "r2": "d1"}
    assert pairs.anchor_offset_s.tolist() == [-3, -3]
    assert pairs.reference_candidates.tolist() == [2, 1]


def test_matching_minimises_total_offset_after_recovery_and_is_order_independent():
    ref = events([("r1", 0, 10, 40), ("r2", 0, 30, 40)])
    det = events([("d1", 0, 12, 40), ("d2", 0, 28, 40)])
    forward = match_catalogues(det, ref, anchor="peak", tolerance="30s")
    reverse = match_catalogues(det.iloc[::-1], ref.iloc[::-1], anchor="peak", tolerance="30s")
    assert_frame_equal(forward, reverse)
    assert forward.detection_id.tolist() == ["d1", "d2"]


@pytest.mark.parametrize("offset,found", [(-181, False), (-180, True), (0, True), (180, True), (181, False)])
def test_association_tolerance_inclusive_boundaries(offset, found):
    ref = events([("r", 0, 400, 800)])
    det = events([("d", 0, 400 + offset, 800)])
    assert bool(len(match_catalogues(det, ref, anchor="peak", tolerance="3min"))) == found


def test_zero_tolerance_keeps_exact_edges_sparse_solver_does_not_drop_them():
    ref = events([("r", 0, 10, 20)])
    det = events([("d", 0, 10, 20)])
    assert len(match_catalogues(det, ref, anchor="peak", tolerance="0s")) == 1


def test_extra_detections_do_not_inflate_recall_and_class_accuracy_uses_matched_pairs():
    ref = events([("m", 100, 200, 300), ("x", 400, 500, 600), ("c", 700, 800, 900)])
    ref["goes_class"] = ["M5.0", "X9.0", "C2.1"]
    det = events([("m1", 110, 201, 310), ("duplicate", 110, 205, 310), ("x1", 410, 501, 610)])
    det["goes_class_est"] = ["M4.0", "M4.0", "M9.0"]
    result = evaluate(det, ref, tolerance="20s")
    assert result.summary["recall"] == pytest.approx(2 / 3)
    assert result.summary["recovered"] == 2
    assert result.summary["unmatched_detections"] == 1
    assert result.summary["unmatched_per_observed_day"] == 1
    assert result.summary["matched_class_letter_accuracy"] == 0.5
    by_class = result.per_class.set_index("class_letter")
    assert by_class.loc["M+", "recall"] == 1
    assert by_class.loc["C", "recall"] == 0
    assert np.isnan(by_class.loc["A", "recall"])


def test_no_coverage_is_excluded_instead_of_missed_or_false_alarm():
    ref = events([("covered", 10, 20, 30), ("gap", 100, 110, 120)])
    det = events([("d", 100, 110, 120)])
    result = evaluate(det, ref, coverage([(0, 50)]))
    assert result.summary["eligible_references"] == 1
    assert result.summary["recall"] == 0
    assert result.summary["unmatched_detections"] == 0
    assert result.detections.status.tolist() == ["coverage_excluded"]
    assert not result.references.set_index("event_id").loc["gap", "eligible"]


def test_uncovered_reference_does_not_steal_match_from_eligible_reference():
    ref = events([("covered", 10, 20, 30), ("incomplete", 0, 21, 100)])
    det = events([("d", 10, 21, 30)])
    result = evaluate(det, ref, coverage([(10, 30)]))
    assert result.references.loc[result.references.found, "event_id"].tolist() == ["covered"]


def test_fraction_threshold_and_observed_day_denominator_use_union_duration():
    ref = events([("r", 0, 50, 100)])
    det = events([("d", 0, 50, 100), ("extra", 200, 210, 220)])
    cov = coverage([(0, 40), (20, 80), (200, 220)])
    result = evaluate(det, ref, cov, min_coverage=0.8)
    assert result.summary["recovered"] == 1
    assert result.summary["observed_days"] == pytest.approx(100 / 86400)
    assert result.summary["unmatched_per_observed_day"] == pytest.approx(864)
    assert evaluate(det, ref, cov, min_coverage=0.81).summary["eligible_references"] == 0


def test_latency_is_trigger_minus_reference_start_not_peak_or_final_delivery():
    ref = events([("r", 100, 200, 300)])
    det = events([("d", 90, 210, 310)])
    det["trigger_time"] = [stamp(140)]
    result = evaluate(det, ref)
    assert result.references.start_offset_s.tolist() == [-10]
    assert result.references.peak_offset_s.tolist() == [10]
    assert result.references.latency_s.tolist() == [40]
    assert result.summary["start_offset_s_abs_median"] == 10
    assert result.summary["latency_s_median"] == 40


def test_missing_trigger_or_class_is_unknown_not_zero_latency_or_class_failure():
    ref = events([("r", 100, 200, 300)])
    ref["goes_class"] = "M5.0"
    result = evaluate(events([("d", 100, 200, 300)]), ref)
    assert result.summary["latency_s_count"] == 0
    assert np.isnan(result.summary["latency_s_median"])
    assert result.summary["class_comparable_pairs"] == 0
    assert np.isnan(result.summary["matched_class_letter_accuracy"])
    assert result.references.class_letter_correct.isna().all()


def test_czt_references_need_no_invented_peak_and_twenty_second_target_does_not_define_recovery():
    ref = events([("czt", 100, 150, 300)]).drop(columns="peak")
    det = events([("d", 130, 190, 300)])
    result = evaluate(det, ref, anchor="start", tolerance="2min")
    assert result.summary["recovered"] == 1
    assert result.summary["start_offset_s_abs_median"] == 30
    assert np.isnan(result.summary["peak_offset_s_median"])


def test_period_is_start_selected_half_open_and_coverage_clipped_to_period():
    ref = events([("before", -10, 5, 20), ("begin", 0, 10, 20), ("edge", 90, 95, 110), ("after", 100, 110, 120)])
    result = evaluate(events(), ref, analysis_end=stamp(100))
    audit = result.references.set_index("event_id")
    assert audit.in_period.tolist() == [False, True, True, False]
    assert audit.loc["edge", "coverage_frac"] == 0.5
    assert result.summary["eligible_references"] == 1
    assert result.summary["observed_days"] == pytest.approx(100 / 86400)
    assert result.summary["references_outside_period"] == 2
    assert result.per_class.set_index("class_letter").loc["unknown", "references"] == 2


def test_empty_catalogues_and_no_exposure_have_undefined_not_perfect_scores():
    result = evaluate(events(), events(), coverage([]))
    assert result.references.empty and result.detections.empty
    assert result.summary["recovered"] == 0
    assert np.isnan(result.summary["recall"])
    assert np.isnan(result.summary["unmatched_per_observed_day"])


def test_input_tables_are_preserved_and_timezone_offsets_compare_in_utc():
    ref = events([("r", 0, 10, 20)])
    det = events([("d", 0, 10, 20)])
    for column in ("start", "peak", "end"):
        det[column] = det[column].dt.tz_convert("Asia/Kolkata")
    original = det.copy(deep=True)
    cov, old_cov = coverage(), coverage()
    result = evaluate(det, ref, cov)
    assert result.summary["recovered"] == 1
    assert_frame_equal(det, original)
    assert_frame_equal(cov, old_cov)
    assert_series_equal(coverage_fractions(ref, cov), coverage_fractions(ref.iloc[::-1], cov))


@pytest.mark.parametrize("value", [True, 180, -1, "-1s", "NaT"])
def test_invalid_tolerance_rejected(value):
    with pytest.raises(ValueError, match="tolerance"):
        evaluate(events(), events(), tolerance=value)


@pytest.mark.parametrize("value", [0, -0.1, 1.01, np.nan, True])
def test_invalid_coverage_threshold_rejected(value):
    with pytest.raises(ValueError, match="min_coverage"):
        evaluate(events(), events(), min_coverage=value)


@pytest.mark.parametrize(
    "case", ["duplicate", "naive", "nat", "reversed", "peak_outside", "early_trigger", "bad_class"]
)
def test_malformed_catalogues_fail_clearly(case):
    ref = events([("r", 0, 10, 20)])
    det = events([("d", 0, 10, 20)])
    if case == "duplicate":
        det = pd.concat([det, det])
    elif case == "naive":
        det["start"] = det.start.dt.tz_localize(None)
    elif case == "nat":
        det["start"] = pd.NaT
    elif case == "reversed":
        det["end"] = stamp(-1)
    elif case == "peak_outside":
        det["peak"] = stamp(30)
    elif case == "early_trigger":
        det["trigger_time"] = stamp(-1)
    else:
        ref["goes_class"] = "banana"
    with pytest.raises(ValueError):
        evaluate(det, ref)


def test_invalid_intervals_and_missing_peak_are_not_silently_repaired():
    ref = events([("r", 0, 10, 20)])
    with pytest.raises(ValueError, match="start < end"):
        coverage_fractions(ref, coverage([(10, 10)]))
    with pytest.raises(ValueError, match="require peak"):
        evaluate(ref, ref.drop(columns="peak"))
    with pytest.raises(ValueError, match="analysis_start"):
        evaluate(ref, ref, analysis_end=BASE)


def test_contended_missed_reference_retains_nonzero_candidate_count():
    ref = events([("r1", 0, 10, 20), ("r2", 0, 12, 20)])
    det = events([("d", 0, 10, 20)])
    result = evaluate(det, ref)
    assert result.references.candidate_detections.tolist() == [1, 1]
    assert result.summary["recall"] == 0.5
    assert result.matches.detection_candidates.tolist() == [2]


def test_assignment_matches_independent_exhaustive_oracle_on_small_random_graphs():
    rng = np.random.default_rng(91)
    for _ in range(12):
        rp, dp = rng.integers(1, 30, 4), rng.integers(1, 30, 3)
        ref = events([(f"r{i}", 0, int(t), 40) for i, t in enumerate(rp)])
        det = events([(f"d{i}", 0, int(t), 40) for i, t in enumerate(dp)])
        tolerance = 7
        candidates = []
        for assignment in itertools.product(range(-1, len(dp)), repeat=len(rp)):
            used = [j for j in assignment if j >= 0]
            if len(used) != len(set(used)):
                continue
            offsets = [abs(int(rp[i]) - int(dp[j])) for i, j in enumerate(assignment) if j >= 0]
            if any(x > tolerance for x in offsets):
                continue
            candidates.append((-len(used), sum(offsets)))
        pairs = match_catalogues(det, ref, anchor="peak", tolerance="7s")
        actual = (-len(pairs), int(pairs.anchor_offset_s.abs().sum()))
        assert actual == min(candidates)


def test_report_writes_reusable_tables_null_missing_scores_and_refuses_overwrite(tmp_path):
    result = evaluate(events(), events(), coverage([]))
    root = write_validation(result, tmp_path / "SYNTHETIC", label="SYNTHETIC empty validation")
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert summary["recall"] is None
    assert "SYNTHETIC" in summary["label"]
    assert len(pd.read_csv(root / "recall_per_class.csv")) == 7
    assert pd.read_csv(root / "matches.csv").empty
    assert "not established false alarms" in (root / "validation.md").read_text(encoding="utf-8")
    before = (root / "summary.json").read_bytes()
    with pytest.raises(FileExistsError):
        write_validation(result, root, label="replacement")
    assert (root / "summary.json").read_bytes() == before


def test_microsecond_datetime_storage_is_compared_in_seconds_not_as_nanoseconds():
    ref, det = events([("r", 0, 10, 20)]), events([("d", 0, 11, 20)])
    for frame in (ref, det):
        for column in ("start", "peak", "end"):
            frame[column] = frame[column].dt.as_unit("us")
    pairs = match_catalogues(det, ref, anchor="peak", tolerance="2s")
    assert pairs.anchor_offset_s.tolist() == [1]


def test_coverage_matches_brute_force_union_at_fractional_edges():
    rng = np.random.default_rng(10)
    grid = pd.date_range("2024-07-01", periods=600, freq="10s", tz="UTC")
    valid = rng.random(len(grid)) > 0.2
    edges = np.diff(np.r_[False, valid, False].astype(np.int8))
    cover = pd.DataFrame(
        {
            "start": grid[0] + pd.to_timedelta(np.flatnonzero(edges == 1) * 10, unit="s"),
            "end": grid[0] + pd.to_timedelta(np.flatnonzero(edges == -1) * 10, unit="s"),
        }
    )
    starts = grid[0] + pd.to_timedelta(rng.integers(-100, 6100, size=150) + 0.25, unit="s")
    ends = starts + pd.to_timedelta(rng.integers(1, 500, size=150) + 0.5, unit="s")
    events = pd.DataFrame({"event_id": [f"e{i}" for i in range(150)], "start": starts, "end": ends})
    expected = [
        sum(max(0.0, (min(e, b) - max(s, a)).total_seconds()) for a, b in zip(cover.start, cover.end, strict=True))
        / (e - s).total_seconds()
        for s, e in zip(starts, ends, strict=True)
    ]
    np.testing.assert_allclose(coverage_fractions(events, cover).to_numpy(), np.clip(expected, 0, 1), atol=1e-6)
