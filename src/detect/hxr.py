"""Configurable, causal HXR detector core."""

from collections import deque
from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

MAD_NORMAL_SCALE = 1.4826


BIN = pd.Timedelta("10s")
DETECT_BANDS = ("L", "M", "H")


@dataclass(frozen=True)
class HxrSettings:
    """All configurable numerical rules must be supplied, not inferred from test data."""

    window: str | pd.Timedelta
    min_samples: int
    trigger_sigma: float
    end_sigma: float
    persistence_bins: int
    merge_gap: str | pd.Timedelta

    def __post_init__(self):
        for name in ("window", "merge_gap"):
            value = pd.Timedelta(getattr(self, name))
            if pd.isna(value) or value <= pd.Timedelta(0) or value % BIN != pd.Timedelta(0):
                raise ValueError(f"{name} must be a positive multiple of ten seconds")
            object.__setattr__(self, name, value)
        for name, minimum in (("min_samples", 3), ("persistence_bins", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.min_samples > self.window // BIN:
            raise ValueError("window cannot contain min_samples earlier bins")
        if not np.isfinite([self.trigger_sigma, self.end_sigma]).all():
            raise ValueError("significance thresholds must be finite")
        if not 0 <= self.end_sigma < self.trigger_sigma:
            raise ValueError("require 0 <= end_sigma < trigger_sigma")


@dataclass(frozen=True)
class HxrEvent:
    """Final event: UTC availability times; M peak/background rates in counts/s."""

    event_id: str
    start: pd.Timestamp
    peak: pd.Timestamp
    end: pd.Timestamp
    peak_rate: float
    background: float
    trigger_time: pd.Timestamp
    flags: tuple[str, ...]
    peak_sig: float


class HxrDetector:
    """Causal HXR detector on completed ten-second bins.

    Triggers when one band pair (L+M or M+H) exceeds trigger_sigma empirical MADs for persistence_bins bins,
    using only earlier quiet bins. The extent uses end_sigma; gaps and epoch changes close an active event."""

    def __init__(self, settings: HxrSettings):
        self._pair_indices = (("LM", (0, 1)), ("MH", (1, 2)))  # L+M or M+H coincidence
        self.settings = settings
        self._history = deque()
        self._recovery = None
        self._last_gap_time = None
        self._last_time = None
        self._epoch = None
        self._sequence = {}
        self._clear_event()
        self.state = "warming_up"
        self.last_scores = None

    def _clear_event(self):
        self._record = None
        self._frozen = None
        self._runs = {pair: 0 for pair, _ in self._pair_indices}
        self._pending = False

    def _snapshot(self):
        record = self._record
        if record is None or record["trigger_time"] is None:
            return None
        return HxrEvent(
            **{
                name: record[name]
                for name in ("event_id", "start", "peak", "end", "peak_rate", "background", "trigger_time", "peak_sig")
            },
            flags=tuple(sorted(record["flags"])),
        )

    @property
    def active_event(self):
        """An immutable provisional snapshot, or None before coincidence triggers."""
        return self._snapshot()

    def _close(self, reason=None):
        if reason:
            self._recovery = None
        elif self._record is not None and self._frozen is not None:
            # Keep the pre-event empirical estimate while new quiet samples
            # accumulate. A recovery-derived flare cannot renew this deadline.
            if "background_recovery" not in self._record["flags"]:
                self._recovery = (
                    self._frozen[0].copy(),
                    self._frozen[1].copy(),
                    self._last_time + self.settings.window,
                )
        if reason and self._record is not None:
            self._record["flags"].update((reason, "truncated"))
        event = self._snapshot()
        self._clear_event()
        return [] if event is None else [event]

    def _estimate(self):
        if self._frozen is not None:
            return self._frozen
        if len(self._history) < self.settings.min_samples:
            if self._recovery is not None and self._last_time < self._recovery[2]:
                return self._recovery[:2]
            self._recovery = None
            return None
        self._recovery = None
        values = np.array([row[1] for row in self._history])
        background = np.median(values, axis=0)
        sigma = MAD_NORMAL_SCALE * np.median(np.abs(values - background), axis=0)
        return background, sigma

    def update(self, time, values: Mapping | pd.Series) -> list[HxrEvent]:
        """Consume one completed bin; never consult later measurements."""
        time = pd.Timestamp(time)
        if pd.isna(time) or time.tzinfo is None:
            raise ValueError("time must be timezone aware and valid")
        time = time.tz_convert("UTC")
        if time.value % BIN.value or (self._last_time is not None and time <= self._last_time):
            raise ValueError("times must increase on the ten-second UTC grid")
        missing = set((*DETECT_BANDS, "live_s", "cdte_epoch")) - set(values.keys())
        if missing:
            raise ValueError(f"missing detector inputs: {sorted(missing)}")
        counts = np.array([values[band] for band in DETECT_BANDS], dtype=float)
        live_s = float(values["live_s"])
        if np.isinf(counts).any() or (counts[np.isfinite(counts)] < 0).any():
            raise ValueError("counts must be finite nonnegative values or NaN")
        if np.isinf(live_s) or (np.isfinite(live_s) and not 0 <= live_s <= 10):
            raise ValueError("live_s must be within [0, 10] or NaN")
        epoch = values["cdte_epoch"]
        if epoch is None or pd.isna(epoch):
            raise ValueError("cdte_epoch must be known for every bin")
        epoch = str(epoch)
        sep = False
        for key in ("sep_flag", "sep_catalogue", "sep_detected"):
            flag = values.get(key, False)
            if not isinstance(flag, (bool, np.bool_)):
                raise ValueError(f"{key} must be boolean")
            sep |= bool(flag)
        emitted = []
        jump = self._last_time is not None and time - self._last_time != BIN
        change = self._epoch is not None and epoch != self._epoch
        valid = live_s == 10 and np.isfinite(counts).all()
        if jump or change or not valid:
            emitted += self._close("epoch_change" if change else "data_gap")
            if change:
                self._history.clear()
                self._last_gap_time = None
            else:
                # A missing sample breaks events and persistence, but it does
                # not erase real quiet measurements still inside the window.
                self._last_gap_time = time
            self.state, self.last_scores = "warming_up", None
        self._last_time, self._epoch = time, epoch
        if not valid:
            return emitted
        while self._history and time - self._history[0][0] > self.settings.window:
            self._history.popleft()
        # Close at >= gap before considering a new extent at this bin.
        if self._pending and time - self._record["end"] >= self.settings.merge_gap:
            emitted += self._close()
        estimate = self._estimate()
        if estimate is None:
            self.state, self.last_scores = "warming_up", None
            self._history.append((time, counts.copy()))
            return emitted
        using_recovery = self._frozen is None and self._recovery is not None
        using_gap_history = (
            self._frozen is None
            and self._last_gap_time is not None
            and bool(self._history)
            and self._history[0][0] < self._last_gap_time
        )
        background, sigma = estimate
        z = np.divide(counts - background, sigma, out=np.full(3, np.nan), where=sigma > 0)
        self.last_scores = {
            band: {"background": float(b), "sigma": float(s), "z": float(score)}
            for band, b, s, score in zip(DETECT_BANDS, background, sigma, z, strict=True)
        }
        extent = any(all(z[index] > self.settings.end_sigma for index in indices) for _, indices in self._pair_indices)
        for pair, indices in self._pair_indices:
            high = all(z[index] > self.settings.trigger_sigma for index in indices)
            self._runs[pair] = self._runs[pair] + 1 if high else 0
        if extent:
            if self._record is None:
                self._frozen = (background.copy(), sigma.copy())
                self._record = dict(
                    event_id=None,
                    start=time,
                    end=time,
                    peak=time,
                    peak_rate=-np.inf,
                    background=np.nan,
                    trigger_time=None,
                    peak_sig=np.nan,
                    flags=set(),
                )
            if using_gap_history:
                self._record["flags"].add("background_after_gap")
            if using_recovery:
                self._record["flags"].add("background_recovery")
            if sep:
                self._record["flags"].add("sep")
            if self._pending:
                self._record["flags"].add("rejoined")
            self._pending = False
            self._record["end"] = time
            rate = counts[1] / 10
            if rate > self._record["peak_rate"]:
                self._record.update(
                    peak=time, peak_rate=float(rate), background=float(background[1] / 10), peak_sig=float(z[1])
                )
            pairs = [pair for pair, run in self._runs.items() if run >= self.settings.persistence_bins]
            if pairs and self._record["trigger_time"] is None:
                date = time.strftime("%Y%m%d")
                self._sequence[date] = self._sequence.get(date, 0) + 1
                self._record.update(event_id=f"HXR_{date}_{self._sequence[date]:04d}", trigger_time=time)
            if self._record["trigger_time"] is not None:
                self._record["flags"].update(f"pair_{pair}" for pair in pairs)
                self.state = "active"
            else:
                self.state = "rising"
        elif self.active_event is not None:
            if sep:
                self._record["flags"].add("sep")
            if time - self._record["end"] >= self.settings.merge_gap:
                emitted += self._close()
                self._history.append((time, counts.copy()))
                self.state = "recovering" if using_recovery else "quiet"
            else:
                self._pending, self.state = True, "merging"
        else:
            self._clear_event()
            self._history.append((time, counts.copy()))
            self.state = "recovering" if using_recovery else "quiet"
        return emitted

    def detect(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Batch/stream-chunk adapter; never flush or reset at the chunk boundary."""
        events = [
            event
            for time, values in zip(frame.index, frame.itertuples(index=False, name=None), strict=True)
            for event in self.update(time, dict(zip(frame.columns, values, strict=True)))
        ]
        columns = list(HxrEvent.__dataclass_fields__)
        result = pd.DataFrame([asdict(event) for event in events], columns=columns)
        for column in ("start", "peak", "end", "trigger_time"):
            result[column] = pd.to_datetime(result[column], utc=True)
        for column in ("peak_rate", "background", "peak_sig"):
            result[column] = result[column].astype(float)
        result["event_id"] = result.event_id.astype("string")
        result["flags"] = result["flags"].map(lambda flags: ";".join(flags)).astype("string")
        return result
