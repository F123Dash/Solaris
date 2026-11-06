import math
from collections import deque

import numpy as np
import pandas as pd


class RunningBackground:
    def __init__(self, window_min: float, quantile: float):
        self.window = pd.Timedelta(minutes=window_min)
        self.quantile = quantile
        self.samples: deque[tuple[pd.Timestamp, float]] = deque()

    def update(self, time: pd.Timestamp, rate: float) -> None:
        self.samples.append((time, rate))
        while self.samples[0][0] <= time - self.window:
            self.samples.popleft()

    def value(self) -> float:
        return float(np.quantile([r for _, r in self.samples], self.quantile)) if self.samples else math.nan
