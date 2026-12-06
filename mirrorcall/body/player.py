"""Chooses which recorded body picture to show, frame by frame, from your live gestures.

- Sitting video plays forward and backward (no jump at the loop point).
- Hand raised -> the raise-hand video plays up to its highest point and HOLDS there (gently
  moving a few frames back and forth) while your hand stays up; when you lower it, the video plays
  to its end and blends back into the sitting video.
- Waving -> the wave video (or the raise-hand video if there is no wave video).
- Every change of video is a short cross-fade, so there are no jumps.
"""
from __future__ import annotations

import time
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from .clips import BodyClip

FADE_S = 0.25
HOLD_SWAY = 3            # frames back and forth around the peak while the hand stays up


class BodyPlayer:
    def __init__(self, clips: Dict[str, BodyClip], clock: Callable[[], float] = time.perf_counter):
        if "idle" not in clips:
            raise ValueError("A sitting (idle) video is needed")
        self.clips = clips
        self.clock = clock
        self.mode = "idle"
        self._t0 = clock()            # when the current clip started
        self._idle_i = 0.0            # position in the idle video (frames, can be fractional)
        self._idle_dir = 1
        self._last = clock()
        self._g_i = 0.0               # position in the gesture video
        self._phase = "rise"          # rise / hold / fall
        self._fade_from: Optional[Tuple[str, int]] = None
        self._fade_t = 0.0
        self.shown: Tuple[str, int] = ("idle", 0)

    def _gesture_clip(self, gesture: str) -> Optional[str]:
        if gesture == "wave":
            return "wave" if "wave" in self.clips else ("hand" if "hand" in self.clips else None)
        if gesture == "hand":
            return "hand" if "hand" in self.clips else ("wave" if "wave" in self.clips else None)
        return None

    def _start_fade(self) -> None:
        self._fade_from = self.shown
        self._fade_t = self.clock()

    def step(self, gesture: str) -> Tuple[str, int, Optional[Tuple[str, int, float]]]:
        """Advance by the real time passed. Returns (clip, frame, fade) where fade is
        (from_clip, from_frame, weight_of_old) during a cross-fade, else None."""
        now = self.clock()
        dt = min(0.25, max(0.0, now - self._last))
        self._last = now
        want = self._gesture_clip(gesture)
        idle = self.clips["idle"]
        # always advance the idle position (so returning to it continues naturally)
        self._idle_i += self._idle_dir * dt * idle.fps
        if self._idle_i >= len(idle) - 1:
            self._idle_i, self._idle_dir = len(idle) - 1, -1
        elif self._idle_i <= 0:
            self._idle_i, self._idle_dir = 0, 1

        if self.mode == "idle":
            if want:
                self._start_fade()
                self.mode, self._g_i, self._phase = want, 0.0, "rise"
        if self.mode != "idle":
            clip = self.clips[self.mode]
            step = dt * clip.fps
            if self._phase == "rise":
                self._g_i += step
                if self._g_i >= clip.peak:
                    self._g_i, self._phase, self._hold_dir = float(clip.peak), "hold", -1
            if self._phase == "hold":
                if want:
                    self._g_i += self._hold_dir * step * 0.5
                    if self._g_i <= clip.peak - HOLD_SWAY or self._g_i >= clip.peak:
                        self._hold_dir *= -1
                        self._g_i = float(np.clip(self._g_i, clip.peak - HOLD_SWAY, clip.peak))
                else:
                    self._phase = "fall"
            if self._phase == "rise" and not want and self._g_i < clip.peak * 0.5:
                self._phase = "fall"                      # hand went down early: just go back
            if self._phase == "fall":
                self._g_i += step
                if self._g_i >= len(clip) - 1:
                    self._start_fade()
                    self.mode = "idle"
        if self.mode == "idle":
            cur = ("idle", int(round(self._idle_i)))
        else:
            cur = (self.mode, int(np.clip(round(self._g_i), 0, len(self.clips[self.mode]) - 1)))
        self.shown = cur
        fade = None
        if self._fade_from is not None:
            w = 1.0 - (now - self._fade_t) / FADE_S
            if w > 0:
                fade = (self._fade_from[0], self._fade_from[1], w)
            else:
                self._fade_from = None
        return cur[0], cur[1], fade

    @property
    def state_text(self) -> str:
        if self.mode == "idle":
            return "sitting"
        return {"rise": "raising hand", "hold": "hand up", "fall": "lowering hand"}[self._phase] + \
            (" (wave)" if self.mode == "wave" else "")
