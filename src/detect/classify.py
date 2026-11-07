import math

import numpy as np

from config import load
from data_io.goes import CLASS_SCALE


def estimate_class(peak_rate: float, compressed: bool) -> tuple[str, float]:
    fit = load("detector")["sxr"]["class_map"]["compressed" if compressed else "normal"]
    flux = 10 ** np.polyval(fit["coefficients"], math.log10(peak_rate))
    letter = next((c for c, scale in reversed(CLASS_SCALE.items()) if flux >= scale), "A")
    return f"{letter}{flux / CLASS_SCALE[letter]:.1f}", fit["scatter_dex"]
