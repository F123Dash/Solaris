import shutil

import config


def test_report_figures_draws_from_saved_tables_only(tmp_path):
    root = tmp_path / "reports"
    shutil.copytree(config.ROOT / "reports", root, ignore=shutil.ignore_patterns("*.png", "*.pdf"))
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    config.script("report_figures.py").main(root)
    drawn = {p.relative_to(root).as_posix() for p in root.glob("*/figures/*.png")}
    assert {
        "hxr/figures/validation_recall.png",
        "catalogue/figures/recall_per_class.png",
        "forecast/figures/test_tss_by_horizon.png",
        "sxr/figures/recall_by_class.png",
    } <= drawn
    assert all(p.read_bytes() == b for p, b in before.items())  # saved tables, test scores included, untouched
