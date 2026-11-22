"""Context measurement keeps its scientific rules, time-grid controls and real missing exposure."""

import numpy as np
import pandas as pd
import pytest

from config import script
from detect.merge import assemble_catalogue


@pytest.mark.parametrize("missing_soft,computed_source", [(False, False), (True, False), (False, True)])
def test_archive_context_exact_measurement(tmp_path, monkeypatch, missing_soft, computed_source):
    module = script("measure_context.py")
    lo, hi = pd.to_datetime(["2024-07-01T00:00Z", "2024-07-01T01:00Z"])
    soft = pd.DataFrame(
        dict(
            event_id=["s1", "s2"],
            start=[lo + pd.Timedelta("15min"), lo + pd.Timedelta("40min")],
            peak=[lo + pd.Timedelta("25min"), lo + pd.Timedelta("42min")],
            end=[lo + pd.Timedelta("30min"), lo + pd.Timedelta("45min")],
            trigger_time=[lo + pd.Timedelta("16min"), lo + pd.Timedelta("41min")],
            peak_rate=[100.0, 200.0],
            goes_class_est=["M1.0", "C1.0"],
            flags=["", ""],
            class_uncertainty_dex=[0.04, 0.05],
        )
    )
    hard = pd.DataFrame(
        dict(
            event_id=["h1", "h2"],
            start=[lo + pd.Timedelta("16min"), lo + pd.Timedelta("50min")],
            peak=[lo + pd.Timedelta("17min"), lo + pd.Timedelta("51min")],
            end=[lo + pd.Timedelta("18min"), lo + pd.Timedelta("52min")],
            trigger_time=[lo + pd.Timedelta("16min20s"), lo + pd.Timedelta("50min20s")],
            peak_rate=[40.0, 30.0],
            peak_sig=[8.0, 10.0],
            flags=["", ""],
        )
    )
    if computed_source:
        hard.loc[0, "flags"] = "sep"
    assembly = assemble_catalogue(soft, hard, pre_start="5min")
    master_path = tmp_path / "master.parquet"
    assembly.master.to_parquet(master_path, index=False)
    for folder in ("config", "processed/solexs_1s", "reference"):
        (tmp_path / folder).mkdir(parents=True)
    for name in ("model", "bands"):
        (tmp_path / f"config/{name}.yaml").write_text("synthetic fixture", encoding="utf-8")
    settings = dict(
        model={"splits": {"train": {"start": "2024-07-01", "end": "2024-07-01T01:00"}}},
        bands={"solexs": {"compressed_from_cps": 14000}},
    )
    monkeypatch.setattr(module.config, "ROOT", tmp_path)
    monkeypatch.setattr(module.config, "load", lambda name: settings[name])
    seconds = pd.date_range(lo.tz_localize(None), hi.tz_localize(None), inclusive="left", freq="s", name="time")
    values = 100 + 30 * np.sin(np.arange(len(seconds)) / 100)
    values[1000] = 15000
    soft_file = tmp_path / "processed/solexs_1s/2024-07.parquet"
    pd.DataFrame({"counts": values}, index=seconds).drop(seconds[1705]).to_parquet(soft_file)
    native = pd.date_range(lo.tz_localize(None), hi.tz_localize(None), inclusive="left", freq="10s", name="time")
    raw = pd.DataFrame(
        {"L": 100.0, "M": 120 + 25 * np.cos(np.arange(len(native)) / 10), "H": 90.0, "P": 20.0, "live_s": 10.0},
        index=native,
    )
    raw.loc[native[105], "live_s"] = 0
    raw.to_parquet(tmp_path / "processed/hel1os_10s.parquet")
    pd.DataFrame({"start": [lo + pd.Timedelta("49min")], "end": [lo + pd.Timedelta("53min")]}).to_csv(
        tmp_path / "reference/hel1os_sep_intervals.csv", index=False
    )
    if computed_source:
        (tmp_path / "interim").mkdir()
        pd.DataFrame({"start": [lo + pd.Timedelta("15min")], "end": [lo + pd.Timedelta("19min")]}).to_parquet(
            tmp_path / "interim/sep_detected.parquet", index=False
        )
    kwargs = dict(master_path=master_path, data=tmp_path, lag_s=10, min_coverage=0.9, neupert_min_corr=0.5)
    if missing_soft:
        soft_file.unlink()
    actual = module.measure_context(**kwargs, out=tmp_path / "archive", start=lo, end=hi)
    if computed_source:
        assert actual["master"].loc[actual["master"].detected_by.eq("both"), "sep_flag"].all()
        assert actual["context"].sep_source.str.contains("retrospective_computed").all()
    elif not missing_soft:
        assert actual["master"].coverage_frac.between(0, 1).all()
        assert (tmp_path / "archive/neupert_measurements.csv").exists()
    else:
        assert actual["summary"]["missing_solexs_months"] == ["2024-07"]
        assert actual["master"].loc[actual["master"].detected_by.ne("hxr"), "coverage_frac"].eq(0).all()
        assert actual["master"].loc[actual["master"].detected_by.eq("hxr"), "coverage_frac"].eq(1).all()
        assert actual["master"].compressed.isna().all()
    assert actual["master"].goes_class_est.dropna().tolist() == ["M1.0", "C1.0"]


def test_bad_lag_is_rejected_without_touching_inputs(tmp_path):
    with pytest.raises(ValueError, match="multiple"):
        script("measure_context.py").measure_context(
            master_path=tmp_path / "missing",
            data=tmp_path,
            out=tmp_path / "out",
            start="2024-07-01",
            end="2024-07-02",
            lag_s=5,
            min_coverage=0.9,
            neupert_min_corr=0.5,
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("standin", [False, True])
def test_measured_context_reports_real_source_kind_and_preserves_classes(tmp_path, monkeypatch, standin):
    import json

    import numpy as np
    import pandas as pd

    from detect.merge import assemble_catalogue

    module = script("measure_context.py")
    lo = pd.Timestamp("2024-07-01T00:00Z")
    soft = pd.DataFrame(
        dict(
            event_id=["s1"],
            start=[lo + pd.Timedelta(minutes=1)],
            peak=[lo + pd.Timedelta(minutes=3)],
            end=[lo + pd.Timedelta(minutes=4)],
            trigger_time=[lo + pd.Timedelta(seconds=70)],
            peak_rate=[100.0],
            goes_class_est=["C1.0"],
            class_uncertainty_dex=[0.04],
            flags=["goes_reference_standin" if standin else ""],
        )
    )
    hard = pd.DataFrame(
        dict(
            event_id=["h1"],
            start=[lo + pd.Timedelta(seconds=70)],
            peak=[lo + pd.Timedelta(seconds=130)],
            end=[lo + pd.Timedelta(seconds=140)],
            trigger_time=[lo + pd.Timedelta(seconds=90)],
            peak_rate=[5.0],
            peak_sig=[8.0],
            flags=[""],
        )
    )
    master = assemble_catalogue(soft, hard, pre_start="5min").master
    master_path = tmp_path / "master.parquet"
    master.to_parquet(master_path, index=False)
    for folder in ["config", "processed/solexs_1s", "reference"]:
        (tmp_path / folder).mkdir(parents=True)
    for name in ["model", "bands"]:
        (tmp_path / f"config/{name}.yaml").write_text("fixture", encoding="utf-8")
    settings = {
        "model": {"splits": {"train": {"start": "2024-07-01", "end": "2024-07-01T00:10:00"}}},
        "bands": {"solexs": {"compressed_from_cps": 14000}},
    }
    monkeypatch.setattr(module.config, "ROOT", tmp_path)
    monkeypatch.setattr(module.config, "load", lambda name: settings[name])
    seconds = pd.date_range(lo.tz_localize(None), periods=600, freq="s", name="time")
    pd.DataFrame({"counts": 100 + np.sin(np.arange(600) / 20)}, index=seconds).to_parquet(
        tmp_path / "processed/solexs_1s/2024-07.parquet"
    )
    native = pd.date_range(lo.tz_localize(None), periods=60, freq="10s", name="time")
    pd.DataFrame({"L": 10.0, "M": 20.0, "H": 15.0, "P": 5.0, "live_s": 10.0}, index=native).to_parquet(
        tmp_path / "processed/hel1os_10s.parquet"
    )
    pd.DataFrame(columns=["start", "end"]).to_csv(tmp_path / "reference/hel1os_sep_intervals.csv", index=False)
    out = tmp_path / "context"
    result = module.measure_context(
        master_path=master_path,
        data=tmp_path,
        out=out,
        start=lo,
        end=lo + pd.Timedelta("10min"),
        lag_s=10,
        min_coverage=0.9,
        neupert_min_corr=0.5,
    )
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["sxr_source_kind"] == ("goes_standin" if standin else "supplied_event_table")
    assert summary["marked_goes_standin_groups"] == int(standin)
    assert result["master"].goes_class_est.iloc[0] == "C1.0"
    assert result["master"].coverage_frac.iloc[0] == 1.0
    note = (out / "README.md").read_text(encoding="utf-8")
    if standin:
        assert "temporary stand-in" in note
        assert "actual SXR events" in summary["pending"]
    else:
        assert "supplied event table" in note
        assert "SXR event table" not in summary["pending"]
