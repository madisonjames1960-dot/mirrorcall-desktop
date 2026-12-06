"""Audio/video timing.

Every camera frame gets the time it was captured. Audio goes out with a known delay
(device buffers + processing). The video is held back so the twin's mouth appears at the same
moment as the sound it belongs to. If video is the slower one, nothing is held.
"""
from __future__ import annotations

import collections
import threading
import time
from typing import Any, Deque, Optional, Tuple


class DelayBuffer:
    def __init__(self, max_items: int = 120):
        self._q: Deque[Tuple[float, Any]] = collections.deque(maxlen=max_items)  # bounded: no memory growth
        self._lock = threading.Lock()
        self._last: Optional[Any] = None

    def push(self, capture_ts: float, item: Any) -> None:
        with self._lock:
            self._q.append((capture_ts, item))

    def pop(self, now: float, delay_s: float) -> Optional[Any]:
        """Return the newest item captured at or before (now - delay). Older ones are dropped."""
        cutoff = now - max(0.0, delay_s)
        with self._lock:
            chosen = None
            while self._q and self._q[0][0] <= cutoff:
                chosen = self._q.popleft()[1]
            if chosen is not None:
                self._last = chosen
            return self._last

    def __len__(self):
        with self._lock:
            return len(self._q)


class SyncClock:
    """Keeps track of measured delays and works out how long to hold the video."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.video_latency_s = 0.0   # capture -> twin frame ready
        self.audio_latency_s = 0.0   # mic -> processed audio out
        self.extra_s = 0.0           # manual adjustment from settings
        self.engine_lag_s = 0.0      # extra age of the twin frame made elsewhere (Cloud Face round trip)

    MAX_AUDIO_HOLD_S = 0.5

    def observe_engine_lag(self, seconds: float) -> None:
        s = max(0.0, float(seconds))
        self.engine_lag_s = s if self.engine_lag_s == 0.0 else self.engine_lag_s + self.alpha * (s - self.engine_lag_s)

    def observe_video(self, capture_ts: float, done_ts: Optional[float] = None) -> None:
        done_ts = time.perf_counter() if done_ts is None else done_ts
        lat = max(0.0, done_ts - capture_ts)
        self.video_latency_s += self.alpha * (lat - self.video_latency_s) if self.video_latency_s else lat

    def set_audio_latency(self, seconds: float) -> None:
        self.audio_latency_s = max(0.0, float(seconds))

    @property
    def pop_delay_s(self) -> float:
        """Show the frame captured this long ago, so it matches the audio playing now."""
        return max(0.0, self.audio_latency_s + self.extra_s - self.engine_lag_s)

    @property
    def audio_hold_s(self) -> float:
        """How long to hold the voice back, when the twin's face arrives later than the sound
        (Cloud Face). Zero for engines that run on this computer."""
        return min(self.MAX_AUDIO_HOLD_S, max(0.0, self.engine_lag_s - self.audio_latency_s - self.extra_s))

    @property
    def video_hold_s(self) -> float:
        """Extra time video waits beyond its own processing. Zero when audio is already later."""
        return max(0.0, self.pop_delay_s - self.video_latency_s)

    @property
    def end_to_end_ms(self) -> float:
        return 1000.0 * max(self.audio_latency_s + self.extra_s + self.audio_hold_s,
                             self.video_latency_s + self.engine_lag_s)
