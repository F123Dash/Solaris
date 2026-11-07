from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Event:
    start: pd.Timestamp
    peak: pd.Timestamp
    peak_rate: float
    background: float
    trigger_time: pd.Timestamp
    end: pd.Timestamp | None = None
    flags: set[str] = field(default_factory=set)
