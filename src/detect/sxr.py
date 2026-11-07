import math
from collections import deque
from dataclasses import asdict, fields

import pandas as pd

from clean.background import RunningBackground
from config import load
from detect import Event

EVENT_COLUMNS = ["event_id", "start", "peak", "end", "peak_rate", "background", "trigger_time", "flags"]
EVENT_TYPES = {
    "start": "datetime64[ns]",
    "peak": "datetime64[ns]",
    "end": "datetime64[ns]",
    "trigger_time": "datetime64[ns]",
    "peak_rate": float,
    "background": float,
    "flags": str,
}


class SxrDetector:
    def __init__(self):
        cfg = load("detector")["sxr"]
        self.alpha = 2 / (cfg["smooth_span_min"] + 1)
        self.n_rise, self.rise_ratio = cfg["n_rise"], cfg["rise_ratio"]
        self.end_fraction = cfg["end_fraction"]
        self.min_valid_s = cfg["min_valid_s"]
        self.max_decay = pd.Timedelta(minutes=cfg["max_decay_min"])
        self.smooth = math.nan
        self.run = 0
        self.recent = deque(maxlen=self.n_rise + 1)
        self.was_fired = False
        self.active: Event | None = None
        self.decaying = False
        self.peak_smooth = math.nan
        self.trace: list[tuple[pd.Timestamp, float]] = []
        self.start_level = math.nan
        self.last_valid: pd.Timestamp | None = None
        self.background = RunningBackground(cfg["background_window_min"], cfg["background_quantile"])

    def update(self, time: pd.Timestamp, values: dict) -> list[Event]:
        rate = values["solexs_counts"] if values["solexs_valid_s"] >= self.min_valid_s else math.nan
        if math.isnan(rate):
            self.run, self.was_fired = 0, False
            if not self.active:
                return []
            self.active.flags.add("gap")
            # a decay that outlasts max_decay inside a gap ends at the last valid minute, not after the gap
            return [self._close(self.last_valid, "timeout")] if time - self.active.peak > self.max_decay else []

        self.last_valid = time
        previous = self.smooth
        self.smooth = rate if math.isnan(previous) else self.alpha * rate + (1 - self.alpha) * previous
        self.run = self.run + 1 if self.smooth > previous else 0
        self.recent.append((time, self.smooth, rate))
        fired = (
            self.run >= self.n_rise
            and len(self.recent) > self.n_rise
            and self.smooth >= self.rise_ratio * self.recent[0][1]
        )
        new_rise, self.was_fired = fired and not self.was_fired, fired
        if not self.active:
            self.background.update(time, rate)

        closed = []
        if self.active and new_rise:
            trace = self.trace
            closed.append(self._close(self.recent[0][0], "overlap_next"))
            self._open(time, "overlap", carry=trace)
        elif self.active and self.decaying:
            half = self.start_level + self.end_fraction * (self.peak_smooth - self.start_level)
            if self.smooth > self.peak_smooth:
                self.decaying = False
            elif self.smooth <= half:
                closed.append(self._close(time))
            elif time - self.active.peak > self.max_decay:
                closed.append(self._close(time, "timeout"))
        elif self.active and self.smooth < self.peak_smooth:
            self.decaying = True
        elif not self.active and new_rise:
            self._open(time)

        if self.active:
            self.peak_smooth = max(self.peak_smooth, self.smooth)
            self._track(time, rate)
            if values["solexs_compressed"]:
                self.active.flags.add("compressed")
        return closed

    def flush(self) -> list[Event]:
        """Close an event still open when the data ends."""
        return [self._close(self.last_valid, "truncated")] if self.active else []

    def _track(self, time: pd.Timestamp, rate: float) -> None:
        self.trace.append((time, rate))
        if rate > self.active.peak_rate:
            self.active.peak, self.active.peak_rate = time, rate

    def _open(self, time: pd.Timestamp, *flags: str, carry: list[tuple[pd.Timestamp, float]] | None = None) -> None:
        start, self.start_level, _ = self.recent[0]
        background = min(self.background.value(), self.start_level)
        self.active = Event(start, time, -math.inf, background, time, flags=set(flags))
        self.decaying, self.peak_smooth, self.trace = False, self.smooth, []
        for t, r in carry or [(t, r) for t, _, r in self.recent]:
            if start <= t < time:
                self._track(t, r)

    def _close(self, end: pd.Timestamp, *flags: str) -> Event:
        event, self.active = self.active, None
        event.end = end
        event.flags.update(flags)
        event.peak, event.peak_rate = max((x for x in self.trace if x[0] <= end), key=lambda x: x[1])
        return event


def detect(frame: pd.DataFrame) -> pd.DataFrame:
    detector = SxrDetector()
    events = [e for t, row in zip(frame.index, frame.to_dict("records"), strict=True) for e in detector.update(t, row)]
    events += detector.flush()
    out = pd.DataFrame(
        [asdict(e) | {"flags": ";".join(sorted(e.flags))} for e in events], columns=[f.name for f in fields(Event)]
    ).astype(EVENT_TYPES)
    out["event_id"] = "sxr_" + out.start.dt.strftime("%Y%m%d_%H%M")
    return out[EVENT_COLUMNS]
