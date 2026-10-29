import hashlib
import importlib.util
from functools import cache
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


@cache
def load(name: str) -> dict:
    with open(ROOT / "config" / f"{name}.yaml") as f:
        return yaml.safe_load(f) or {}


def path(key: str) -> Path:
    return ROOT / load("paths")[key]


def split_window(name: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    model = load("model")
    start, end = (pd.Timestamp(model["splits"][name][key], tz="UTC") for key in ("start", "end"))
    if name != "train":
        start += pd.Timedelta(hours=model["split_gap_h"])
    return start, end


def script(name: str):
    """Import scripts/<name> as a module, so scripts can share helpers without a package."""
    spec = importlib.util.spec_from_file_location(f"script_{Path(name).stem}", ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(file: str | Path) -> str:
    with Path(file).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
