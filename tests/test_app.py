import pytest

import config


def test_dashboard_without_data_says_what_to_build(monkeypatch, tmp_path):
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setattr(config, "path", lambda name: tmp_path / name)
    app = AppTest.from_file(str(config.ROOT / "src/viz/app.py")).run(timeout=30)
    assert not app.exception
    assert "Build the data first" in app.info[0].value
