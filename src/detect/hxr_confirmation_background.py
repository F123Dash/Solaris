"""HXR detector whose background keeps adapting until the assigned trigger confirms."""

from dataclasses import replace

import numpy as np

from detect.hxr import DETECT_BANDS, HxrDetector


class HxrConfirmationBackgroundDetector(HxrDetector):
    """Defer background freezing until confirmation; unconfirmed bins enter later background estimates."""

    def __init__(self, settings):
        super().__init__(settings)

    def _estimate(self):
        if self._record is None or self._record["trigger_time"] is not None:
            return super()._estimate()
        self._frozen = None
        estimate = super()._estimate()
        if estimate is None:
            # Lost readiness must not preserve a stale start or persistence.
            self._clear_event()
        else:
            self._frozen = tuple(value.copy() for value in estimate)
        return estimate

    def _snapshot(self):
        event = super()._snapshot()
        if event is None:
            return None
        return replace(
            event,
            flags=tuple(sorted({*event.flags, "experimental_confirmation_background"})),
        )

    def update(self, time, values):
        emitted = super().update(time, values)
        if self._record is not None and self._record["trigger_time"] is None:
            # Parent validation and scoring already succeeded. Parent appends
            # quiet/warmup samples itself; only rising samples need adding.
            if not self._history or self._history[-1][0] != self._last_time:
                counts = np.array([values[band] for band in DETECT_BANDS], dtype=float)
                self._history.append((self._last_time, counts))
        return emitted
