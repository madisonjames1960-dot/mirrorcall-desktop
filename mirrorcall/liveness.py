"""Simple live presence check: the person in front of the camera must blink and smile.

This proves a real, live person is present when a twin is created (not just an uploaded photo).
It is NOT identity verification - it cannot prove the live person is the person in the photo.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np

from .tracking import FaceMetrics


class LiveCheck:
    def __init__(self, timeout_s: float = 30.0):
        self.timeout_s = timeout_s
        self.reset()

    def reset(self) -> None:
        self.started = time.monotonic()
        self.blinked = False
        self.smiled = False
        self._eye_baseline: Optional[float] = None
        self._smile_baseline: Optional[float] = None
        self._eye_hist = []
        self._smile_hist = []

    def update(self, m: Optional[FaceMetrics]) -> None:
        if m is None or self.passed:
            return
        self._eye_hist.append(m.eye_open)
        self._smile_hist.append(m.smile)
        if len(self._eye_hist) < 8:
            return
        if self._eye_baseline is None:
            self._eye_baseline = float(np.median(self._eye_hist))
            self._smile_baseline = float(np.median(self._smile_hist))
        if m.eye_open < self._eye_baseline * 0.55:
            self.blinked = True
        if m.smile > self._smile_baseline * 1.12:
            self.smiled = True

    @property
    def passed(self) -> bool:
        return self.blinked and self.smiled

    @property
    def timed_out(self) -> bool:
        return not self.passed and time.monotonic() - self.started > self.timeout_s

    def instruction(self) -> str:
        if self.passed:
            return "Live check passed."
        if self.timed_out:
            return "Time is up. Press 'Start live check' to try again."
        if not self.blinked:
            return "Look at the camera and blink slowly."
        return "Now give a big smile."
