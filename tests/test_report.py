import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import config
from viz.replay import load_forecasts, load_hxr, load_inputs, load_master, replay

HAVE_DATA = (config.path("processed") / "predictions_10min.parquet").exists()


def test_runs_are_half_open():
    from viz.figures import runs

    mask = pd.Series([False, True, True, False, True], index=pd.date_range("2024-10-03", periods=5, freq="1min"))
    spans = [(str(a.time()), str(b.time())) for a, b in runs(mask)]
    assert spans == [("00:01:00", "00:03:00"), ("00:04:00", "00:05:00")]
    assert runs(mask.iloc[:0]) == []


@pytest.mark.skipif(not HAVE_DATA, reason="forecast outputs not built")
def test_report_content_and_paper_panels():
    from viz.figures import COLUMNS, day_panels, report_content

    data = load_inputs()
    day = pd.Timestamp("2024-10-03")
    states, events = replay(*data[:3], day, day + pd.Timedelta("1D"))
    content = report_content(data, load_forecasts(), day, events, states, load_hxr(), load_master())
    facts = {k: (v, m) for k, v, m in content["facts"]}
    assert facts["Largest GOES flare"][0] == "X8.8" and "8.8 × 10⁻⁴ W/m²" in facts["Largest GOES flare"][1]
    assert all(m for _, m in facts.values()) and len(content["figures"]) == 6
    assert all(c in COLUMNS for _, _, frame in content["tables"] for c in frame.columns)  # every column explained
    # every paper panel carries a legend, and a replay cut at 12:10 shows no GOES flare that had not ended
    panels = day_panels(data, day, pd.Timestamp("2024-10-03 12:10"), events, states, load_hxr())
    assert set(panels) == {"solexs", "hel1os", "hardness", "forecast_30min"}
    for fig in panels.values():
        ax = fig.axes[0]
        assert ax.get_legend() is not None and fig.get_facecolor()[:3] == (1, 1, 1)
    assert "X8.8" not in {t.get_text() for t in panels["solexs"].axes[0].texts}


@pytest.mark.skipif(not HAVE_DATA, reason="forecast outputs not built")
def test_pdf_and_png_need_no_browser():
    """Build the PDF and a PNG with no browser reachable: PATH holds only the venv, so no Chrome can be found."""
    script = r"""
import sys, pandas as pd
from viz import figures as fg
from viz.replay import load_forecasts, load_hxr, load_inputs, load_master, replay
data = load_inputs(); day = pd.Timestamp("2024-10-03")
states, events = replay(*data[:3], day, day + pd.Timedelta("1D"))
pdf = fg.day_report(data, load_forecasts(), day, events, states, load_hxr(), load_master())
png = fg.png(fg.day_panels(data, day, day + pd.Timedelta("23h59min"), events, states, load_hxr())["solexs"])
pages = pdf.count(b"/Type /Page") - pdf.count(b"/Type /Pages")
assert pdf.startswith(b"%PDF") and pages >= 4, pages
assert png.startswith(b"\x89PNG")
assert not {"kaleido", "choreographer"} & set(sys.modules)
"""
    venv = Path(sys.executable).parent
    env = {"PATH": str(venv), "HOME": os.environ.get("HOME", "/tmp"), "MPLBACKEND": "Agg"}
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
