"""Exercise actual HXR catalogue input/output without touching raw data."""

import hashlib
import json

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from config import script


def load_script():
    return script("build_catalogue.py")


def fixtures(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    base = pd.Timestamp("2024-10-03", tz="UTC")
    soft = pd.DataFrame(
        {
            "event_id": ["s"],
            "start": [base],
            "peak": [base + pd.Timedelta("10min")],
            "end": [base + pd.Timedelta("20min")],
            "peak_rate": [100.0],
        }
    )
    hard = pd.DataFrame(
        {
            "event_id": ["h"],
            "start": [base],
            "peak": [base + pd.Timedelta("3min")],
            "end": [base + pd.Timedelta("5min")],
            "peak_rate": [10.0],
            "peak_sig": [12.0],
        }
    )
    soft.to_parquet(source / "sxr.parquet", index=False)
    hard.to_parquet(source / "hxr.parquet", index=False)
    (source / "config.yaml").write_text("merge:\n  pre_start: 5min\n", encoding="utf-8-sig")
    return dict(
        sxr_path=source / "sxr.parquet",
        hxr_path=source / "hxr.parquet",
        config_path=source / "config.yaml",
        output_dir=tmp_path / "run",
        allow_provisional=True,
    )


def test_provisional_cli_saves_reopenable_catalogue_links_and_source_hashes(tmp_path):
    module, settings = load_script(), fixtures(tmp_path)
    original = {key: path.read_bytes() for key, path in settings.items() if key.endswith("_path")}
    result = module.main(
        [
            "--sxr",
            str(settings["sxr_path"]),
            "--hxr",
            str(settings["hxr_path"]),
            "--config",
            str(settings["config_path"]),
            "--out",
            str(settings["output_dir"]),
            "--allow-provisional",
        ]
    )
    assert_frame_equal(result.master, pd.read_parquet(settings["output_dir"] / "master_catalogue.parquet"))
    assert_frame_equal(result.links, pd.read_parquet(settings["output_dir"] / "event_associations.parquet"))
    metadata = json.loads((settings["output_dir"] / "provenance.json").read_text(encoding="utf-8"))
    assert metadata["catalogue_status"] == "provisional"
    assert metadata["counts"]["master_flares"] == 1
    assert metadata["inputs"]["hxr"]["sha256"] == hashlib.sha256(original["hxr_path"]).hexdigest()
    for key, content in original.items():
        assert settings[key].read_bytes() == content


def test_existing_run_is_preserved_and_provisional_acknowledgment_is_required(tmp_path):
    module, settings = load_script(), fixtures(tmp_path)
    settings["allow_provisional"] = False
    with pytest.raises(ValueError, match="provisional"):
        module.build_catalogue(**settings)
    assert not settings["output_dir"].exists()
    settings["allow_provisional"] = True
    module.build_catalogue(**settings)
    before = (settings["output_dir"] / "provenance.json").read_bytes()
    with pytest.raises(FileExistsError):
        module.build_catalogue(**settings)
    assert (settings["output_dir"] / "provenance.json").read_bytes() == before


def test_absent_merge_configuration_or_bad_events_fail_without_writing_run(tmp_path):
    module, settings = load_script(), fixtures(tmp_path)
    settings["config_path"].write_text("sxr: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="merge.pre_start"):
        module.build_catalogue(**settings)
    assert not settings["output_dir"].exists()
    settings["config_path"].write_text("merge:\n  pre_start: 5min\n", encoding="utf-8")
    hard = pd.read_parquet(settings["hxr_path"]).drop(columns="peak_sig")
    hard.to_parquet(settings["hxr_path"], index=False)
    with pytest.raises(ValueError, match="peak_sig"):
        module.build_catalogue(**settings)
    assert not settings["output_dir"].exists()


def test_catalogue_writer_accepts_measured_context_and_hashes_it(tmp_path):
    module, settings = load_script(), fixtures(tmp_path)
    preliminary = module.assemble_catalogue(
        pd.read_parquet(settings["sxr_path"]), pd.read_parquet(settings["hxr_path"]), pre_start="5min"
    )
    context = pd.DataFrame(
        dict(
            flare_id=preliminary.master.flare_id,
            coverage_frac=[1.0],
            neupert_corr=[0.8],
            compressed=[False],
            sep_flag=[False],
        )
    )
    path = tmp_path / "context.parquet"
    context.to_parquet(path, index=False)
    settings["context_path"] = path
    settings["config_path"].write_text(
        "merge:\n  pre_start: 5min\n  min_coverage: 0.9\n  neupert_min_corr: 0.5\n", encoding="utf-8"
    )
    result = module.build_catalogue(**settings)
    assert result.master.confidence.iloc[0] == "high"
    assert result.master.coverage_frac.iloc[0] == 1.0
    metadata = json.loads((settings["output_dir"] / "provenance.json").read_text(encoding="utf-8"))
    assert metadata["inputs"]["context"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert metadata["context_rules"] == {"min_coverage": 0.9, "neupert_min_corr": 0.5}
