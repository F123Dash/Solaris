"""HXR runner: native bin timing, real gaps, unknown context, engine selection and I/O contracts."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml
from pandas.testing import assert_frame_equal

from config import script
from detect.hxr import HxrSettings
from detect.hxr_compensated_pulse import HxrCompensatedPulseDetector
from detect.merge import assemble_catalogue


def runner():
    return script("detect_hxr.py")


def settings():
    return HxrSettings(window="5min", min_samples=20, trigger_sigma=6, end_sigma=2, persistence_bins=3, merge_gap="60s")


def raw(n=120, *, tail=False):
    base = 100.0 + np.resize([-10, 0, 10], n)
    frame = pd.DataFrame(
        {"L": base, "M": base, "H": base, "P": base, "live_s": 10.0},
        index=pd.date_range("2024-07-17", periods=n, freq="10s", name="time"),
    )
    frame.iloc[50:58, :2] += 5000
    if tail:
        frame.iloc[-6:, :2] += 5000
    return frame


def prepared(frame=None, context=None):
    return runner().prepare_bins(
        raw() if frame is None else frame, cdte_threshold_lowered="2025-09-17", sep_context=context
    )


def test_adapter_shifts_native_utc_bin_starts_once_without_rescaling_counts():
    source = raw()
    original = source.copy(deep=True)
    result = prepared(source)
    assert result.index[0] == pd.Timestamp("2024-07-17T00:00:10Z")
    assert result.M.iloc[50] == source.M.iloc[50]
    assert not result.sep_known.any()
    assert not result.sep_flag.any()
    assert_frame_equal(source, original)
    aware = source.copy()
    aware.index = source.index.tz_localize("UTC").tz_convert("Asia/Kolkata")
    assert_frame_equal(result, prepared(aware))


def test_epoch_uses_observation_bin_start_not_shifted_availability():
    source = raw(4)
    source.index = pd.date_range("2025-09-16T23:59:40", periods=4, freq="10s")
    result = prepared(source)
    assert result.cdte_epoch.tolist() == ["before", "before", "after", "after"]
    assert result.index[1] == pd.Timestamp("2025-09-17T00:00:00Z")


def test_sep_context_is_exact_nullable_and_never_masks_counts():
    source = raw()
    context = pd.DataFrame(
        {"sep_flag": pd.array([True, False, pd.NA], dtype="boolean")}, index=source.index[[50, 51, 52]]
    )
    before = context.copy(deep=True)
    result = prepared(source, context)
    assert result.sep_flag.iloc[50] and not result.sep_flag.iloc[51]
    assert result.sep_known.iloc[50] and result.sep_known.iloc[51]
    assert not result.sep_known.iloc[52] and not result.sep_known.iloc[53]
    assert result.M.iloc[50] == source.M.iloc[50]
    assert_frame_equal(context, before)
    detected = runner().detect_bins(result, settings())["events"]
    assert detected.sep_flag.tolist() == [True]


def test_completed_and_archive_boundary_events_are_saved_separately():
    result = runner().detect_bins(prepared(raw(tail=True)), settings())
    assert len(result["events"]) == len(result["provisional"]) == 1
    assert result["events"].event_status.tolist() == ["completed"]
    assert result["provisional"].event_status.tolist() == ["provisional"]
    assert "end_of_archive" in result["provisional"].iloc[0]["flags"]
    assert pd.isna(result["provisional"].delivery_time.iloc[0])
    assert result["terminal_state"] == "active"
    assert result["events"].delivery_time.iloc[0] > result["events"].trigger_time.iloc[0]
    assert result["events"].sep_flag.isna().all()
    assert "sep_context_unknown" in result["events"].iloc[0]["flags"]


def test_runner_matches_engine_for_completed_times_rates_and_ids():
    frame = prepared()
    expected = HxrCompensatedPulseDetector(settings()).detect(frame)
    actual = runner().detect_bins(frame, settings())["events"]
    assert_frame_equal(actual[expected.columns].drop(columns="flags"), expected.drop(columns="flags"))


def test_coverage_retains_gaps_partial_exposure_and_warmup_is_separate():
    source = raw()
    source.loc[source.index[10], "live_s"] = 5
    source = source.drop(source.index[51])
    result = runner().detect_bins(prepared(source), settings())
    usable, ready = result["usable_intervals"], result["ready_intervals"]
    assert len(usable) == 3
    assert ((usable.end - usable.start).dt.total_seconds().sum()) == (len(source) - 1) * 10
    assert result["counts"]["score_ready_bins"] < result["counts"]["usable_bins"]
    assert ready.start.min() > usable.start.min()
    # The hole interrupts confirmation, while real recent quiet counts remain
    # available. Confirmation must restart from the first valid bin after it.
    assert len(result["events"]) == 1
    event = result["events"].iloc[0]
    assert event.start == pd.Timestamp("2024-07-17T00:08:50Z")
    assert event.trigger_time == pd.Timestamp("2024-07-17T00:09:10Z")
    assert "background_after_gap" in event["flags"]


def test_measured_zero_counts_remain_valid_but_zero_mad_cannot_claim_ready_scores():
    source = raw()
    source[["L", "M", "H"]] = 0.0
    result = runner().detect_bins(prepared(source), settings())
    assert result["counts"]["usable_bins"] == len(source)
    assert result["counts"]["score_ready_bins"] == 0
    assert result["events"].empty and result["ready_intervals"].empty


def test_sep_observed_during_merge_wait_keeps_output_flag_consistent_for_assembler():
    source = raw()
    context = pd.DataFrame({"sep_flag": False}, index=source.index)
    context.loc[source.index[59], "sep_flag"] = True
    result = runner().detect_bins(prepared(source, context), settings())
    assert result["events"].sep_flag.tolist() == [True]
    empty_soft = pd.DataFrame(columns=["event_id", "start", "peak", "end"])
    master = assemble_catalogue(empty_soft, result["events"], pre_start="5min").master
    assert master.sep_flag.tolist() == [True]


@pytest.mark.parametrize(
    "case",
    [
        "duplicate",
        "unordered",
        "off_grid",
        "negative",
        "infinite",
        "text",
        "bad_live",
        "missing_band",
        "bad_context",
        "duplicate_context",
    ],
)
def test_bad_native_inputs_fail_clearly(case):
    source, context = raw(), None
    if case == "duplicate":
        source = pd.concat([source, source.iloc[-1:]])
    elif case == "unordered":
        source = source.iloc[::-1]
    elif case == "off_grid":
        source.index = source.index + pd.Timedelta("1s")
    elif case == "negative":
        source["M"] = -1
    elif case == "infinite":
        source["M"] = np.inf
    elif case == "text":
        source["M"] = "100"
    elif case == "bad_live":
        source["live_s"] = 11
    elif case == "missing_band":
        source = source.drop(columns="M")
    elif case == "bad_context":
        context = pd.DataFrame({"sep_flag": "False"}, index=source.index)
    else:
        context = pd.DataFrame({"sep_flag": False}, index=source.index[[0, 0]])
    with pytest.raises(ValueError):
        prepared(source, context)


def files(tmp_path):
    source = tmp_path / "input.parquet"
    counts = 100.0 + np.resize([-10, 0, 10], 300)
    raw = pd.DataFrame(
        dict(L=counts, M=counts, H=counts, P=counts, live_s=10),
        index=pd.date_range("2024-07-17", periods=300, freq="10s", name="time"),
    )
    raw.iloc[60:260, :3] += 40
    raw.iloc[180:190, :2] += 5000
    raw.iloc[-6:, :2] += 5000
    raw.to_parquet(source)
    policy = tmp_path / "candidate.yaml"
    policy.write_text(
        yaml.safe_dump(
            dict(
                implementation=runner().ENGINE,
                pair_policy="LM_or_MH",
                hxr=dict(
                    window="5min", min_samples=20, trigger_sigma=6, end_sigma=2, persistence_bins=3, merge_gap="60s"
                ),
            )
        )
    )
    bands = tmp_path / "bands.yaml"
    bands.write_text('hel1os:\n  cdte_threshold_lowered: "2025-09-17"\n')
    return dict(
        input_path=source,
        config_path=policy,
        bands_path=bands,
        start="2024-07-17T00:00:00Z",
        end="2024-07-17T00:50:00Z",
        output_dir=tmp_path / "result",
        label="SYNTHETIC explicit candidate",
        split="train",
    )


def test_explicit_runner_uses_new_engine_not_legacy_and_preserves_inputs(tmp_path):
    module, paths = runner(), files(tmp_path)
    raw = pd.read_parquet(paths["input_path"])
    prepared = runner().prepare_bins(raw, cdte_threshold_lowered="2025-09-17")
    expected = HxrCompensatedPulseDetector(HxrSettings("5min", 20, 6, 2, 3, "60s")).detect(prepared)
    before = paths["input_path"].read_bytes()
    result = module.run_detector(**paths)
    columns = [name for name in expected.columns if name != "flags"]
    assert_frame_equal(result["events"][columns], expected[columns])
    assert result["events"].start.iloc[0] == prepared.index[180]
    assert result["events"]["flags"].str.contains("experimental_confirmation_background").all()
    assert len(result["provisional"]) == 1 and pd.isna(result["provisional"].delivery_time.iloc[0])
    assert_frame_equal(result["events"], pd.read_parquet(paths["output_dir"] / "hxr_events.parquet"))
    metadata = json.loads((paths["output_dir"] / "provenance.json").read_text())
    assert metadata["implementation"] == module.ENGINE
    assert {"engine", "base_engine", "confirmation_base", "adapter", "runner", "config", "model"} <= set(
        metadata["inputs"]
    )
    assert metadata["final_test_scored"] is False
    assert paths["input_path"].read_bytes() == before
    with pytest.raises(FileExistsError):
        module.run_detector(**paths)


@pytest.mark.parametrize(
    "change", ["legacy_engine", "MH", "unknown_hxr", "numeric_duration", "test", "cross_into_test", "missing_timezone"]
)
def test_invalid_policy_or_final_test_cannot_create_outputs(tmp_path, change):
    paths, module = files(tmp_path), runner()
    policy = yaml.safe_load(paths["config_path"].read_text())
    if change == "legacy_engine":
        policy["implementation"] = "detect.hxr.HxrDetector"
    elif change == "MH":
        policy["pair_policy"] = "MH"
    elif change == "unknown_hxr":
        policy["hxr"]["typo"] = 1
    elif change == "numeric_duration":
        policy["hxr"]["window"] = 300
    elif change == "test":
        paths["split"] = "test"
    elif change == "cross_into_test":
        paths.update(split="val", start="2026-02-28T00:00:00Z", end="2026-03-04T00:00:00Z")
    else:
        paths["start"] = "2024-07-17"
    paths["config_path"].write_text(yaml.safe_dump(policy))
    with pytest.raises(ValueError):
        module.run_detector(**paths)
    assert not paths["output_dir"].exists()


def test_mutating_input_during_run_is_detected_before_outputs(tmp_path, monkeypatch):
    paths, module = files(tmp_path), runner()
    original = module.detect_bins

    def change(prepared, settings):
        result = original(prepared, settings)
        paths["config_path"].write_text(paths["config_path"].read_text() + "\n# changed\n")
        return result

    monkeypatch.setattr(module, "detect_bins", change)
    with pytest.raises(RuntimeError, match="changed"):
        module.run_detector(**paths)
    assert not paths["output_dir"].exists()


def test_explicit_runner_detects_compensated_short_pulse(tmp_path):
    module, paths = runner(), files(tmp_path)
    raw = pd.read_parquet(paths["input_path"])
    rng = np.random.default_rng(20261020)
    raw.loc[:, ["L", "M", "H", "P"]] = rng.normal(100, 3, (len(raw), 4))
    raw.iloc[180:184, :3] = [[100] * 3, [300] * 3, [400] * 3, [100] * 3]
    raw.to_parquet(paths["input_path"])
    result = module.run_detector(**paths)
    selected = result["events"].loc[result["events"]["flags"].str.contains("experimental_compensated_pulse")]
    assert len(selected) == 1
    assert selected.start.iloc[0] == pd.Timestamp(raw.index[181], tz="UTC") + pd.Timedelta("10s")
    assert selected.trigger_time.iloc[0] == pd.Timestamp(raw.index[183], tz="UTC") + pd.Timedelta("10s")
    assert selected.delivery_time.iloc[0] >= selected.end.iloc[0] + pd.Timedelta("60s")
