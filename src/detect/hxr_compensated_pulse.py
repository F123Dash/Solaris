"""Short-pulse extension of the HXR detector.

A four-bin contrast [-1,+1,+1,-1]/2 removes constant and linear background and must exceed six contrast-MADs."""

from collections import deque
from copy import deepcopy

import numpy as np

from detect.hxr import BIN, DETECT_BANDS, MAD_NORMAL_SCALE
from detect.hxr_confirmation_background import HxrConfirmationBackgroundDetector


def compensated_contrast(values):
    """Four equally spaced observations; constant/linear response is zero."""
    array = np.asarray(values, dtype=float)
    if array.shape != (4, 3):
        raise ValueError("four three-band observations required")
    return (-array[0] + array[1] + array[2] - array[3]) / 2


def robust_location_scale(values):
    array = np.asarray(values, dtype=float)
    location = np.median(array, axis=0)
    return location, MAD_NORMAL_SCALE * np.median(np.abs(array - location), axis=0)


class HxrCompensatedPulseDetector(HxrConfirmationBackgroundDetector):
    """Normal detector plus a delayed short-pulse confirmation; a three-bin normal confirmation always wins."""

    def __init__(self, settings):
        super().__init__(settings)
        self._pulse_pattern = deque(maxlen=4)
        self._pulse_raw_history = deque()
        self._pulse_contrast_history = deque()
        self._pulse_previous_time = None
        self._pulse_epoch = None
        self.last_pulse_diagnostic = None

    def _reset_pulse(self):
        self._pulse_pattern.clear()
        self._pulse_raw_history.clear()
        self._pulse_contrast_history.clear()
        self.last_pulse_diagnostic = None

    def update(self, time, values):
        # Inherited input validation must run before auxiliary state mutates.
        previous_record = (
            deepcopy(self._record) if self._record is not None and self._record["trigger_time"] is None else None
        )
        emitted = super().update(time, values)
        stamp = self._last_time
        epoch = str(values["cdte_epoch"])
        counts = np.array([values[band] for band in DETECT_BANDS], dtype=float)
        valid = float(values["live_s"]) == 10 and np.isfinite(counts).all()
        discontinuity = (self._pulse_previous_time is not None and stamp - self._pulse_previous_time != BIN) or (
            self._pulse_epoch is not None and epoch != self._pulse_epoch
        )
        if discontinuity or not valid:
            self._reset_pulse()
        self._pulse_previous_time, self._pulse_epoch = stamp, epoch
        if not valid:
            return emitted

        sep = any(bool(values.get(key, False)) for key in ("sep_flag", "sep_catalogue", "sep_detected"))
        self._pulse_pattern.append((stamp, counts.copy(), sep))
        self.last_pulse_diagnostic = None
        if len(self._pulse_pattern) == 4:
            first = self._pulse_pattern[0][0]
            cutoff = first - self.settings.window
            while self._pulse_raw_history and self._pulse_raw_history[0][0] < cutoff:
                self._pulse_raw_history.popleft()
            while self._pulse_contrast_history and self._pulse_contrast_history[0][0] < cutoff:
                self._pulse_contrast_history.popleft()
            waveform = np.array([point[1] for point in self._pulse_pattern])
            contrast = compensated_contrast(waveform)
            shape = (waveform[1:3] > np.maximum(waveform[0], waveform[3])).all(axis=0)
            can_promote = (
                not emitted
                and self.active_event is None
                and self.last_scores is not None
                and previous_record is not None
                and previous_record["start"] < previous_record["end"]
                and previous_record["end"] == self._pulse_pattern[-2][0]
            )
            shape_pair = any(all(shape[index] for index in indices) for _, indices in self._pair_indices)
            pairs = []
            # Exclude all four tested bins from both null distributions. Delay
            # the costly null calculation until a promotable waveform exists.
            raw = [v for t, v in self._pulse_raw_history if t < first] if can_promote and shape_pair else []
            contrasts = (
                [v for begin, end, v in self._pulse_contrast_history if begin >= cutoff and end < first]
                if can_promote and shape_pair
                else []
            )
            if len(raw) >= self.settings.min_samples and len(contrasts) >= self.settings.min_samples:
                background, sigma = robust_location_scale(raw)
                center, contrast_sigma = robust_location_scale(contrasts)
                raw_z = np.divide(
                    waveform[1:3] - background,
                    sigma,
                    out=np.full((2, 3), np.nan),
                    where=sigma > 0,
                )
                contrast_z = np.divide(
                    contrast - center,
                    contrast_sigma,
                    out=np.full(3, np.nan),
                    where=contrast_sigma > 0,
                )
                for name, indices in self._pair_indices:
                    if (
                        all(shape[index] for index in indices)
                        and (raw_z[:, indices] > self.settings.trigger_sigma).all()
                        and all(contrast_z[index] > self.settings.trigger_sigma for index in indices)
                    ):
                        pairs.append(name)
                self.last_pulse_diagnostic = {
                    "first_outside_time": first,
                    "last_outside_time": stamp,
                    "raw_null_n": len(raw),
                    "contrast_null_n": len(contrasts),
                    "raw_z": raw_z.copy(),
                    "contrast_z": contrast_z.copy(),
                    "shape": shape.copy(),
                    "qualifying_pairs": tuple(pairs),
                }
                # No pulse exception without an already-observed positive-duration
                # unconfirmed original rise and an available normal empirical score.
                if pairs and can_promote:
                    record = deepcopy(self._record if self._record is not None else previous_record)
                    # A normal confirmation wins; do not replace any confirmed record.
                    if record["trigger_time"] is None:
                        date = stamp.strftime("%Y%m%d")
                        self._sequence[date] = self._sequence.get(date, 0) + 1
                        record.update(
                            event_id=f"HXR_{date}_{self._sequence[date]:04d}",
                            trigger_time=stamp,
                            background=float(background[1] / 10),
                            peak_sig=float((record["peak_rate"] * 10 - background[1]) / sigma[1]),
                        )
                        record["flags"].update({"experimental_compensated_pulse", *(f"pair_{pair}" for pair in pairs)})
                        if any(point[2] for point in self._pulse_pattern):
                            record["flags"].add("sep")
                        self._record = record
                        self._frozen = (background.copy(), sigma.copy())
                        now_z = np.divide(counts - background, sigma, out=np.full(3, np.nan), where=sigma > 0)
                        extent = any(
                            all(now_z[index] > self.settings.end_sigma for index in indices)
                            for _, indices in self._pair_indices
                        )
                        if extent:
                            self._record["end"] = stamp
                        self._pending = not extent
                        self.state = "active" if extent else "merging"
            # This contrast enters only later null estimates, after its entire
            # four-bin support precedes the new tested waveform.
            self._pulse_contrast_history.append((first, stamp, contrast.copy()))
        self._pulse_raw_history.append((stamp, counts.copy()))
        return emitted
