"""Guard scientific split boundaries before a report can be written."""

import json

import pytest

from config import script


def test_final_test_split_is_not_scored_by_development_validator(tmp_path):
    with pytest.raises(ValueError, match="train or val"):
        script("validate_hxr.py").validate_run(run=tmp_path, data=tmp_path, out=tmp_path / "out", split="test")
    assert not (tmp_path / "out").exists()


def test_mismatched_candidate_range_is_rejected_before_creating_report(tmp_path):
    (tmp_path / "provenance.json").write_text(
        json.dumps({"requested_bin_start_range": ["2024-07-01T00:00Z", "2025-09-01T00:00Z"]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="bounds"):
        script("validate_hxr.py").validate_run(run=tmp_path, data=tmp_path, out=tmp_path / "out", split="val")
    assert not (tmp_path / "out").exists()
