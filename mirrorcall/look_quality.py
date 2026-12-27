"""Video quality for Full Look on your MirrorCall minutes: Auto, Sharp or Smooth (like the website studio).

- Sharp: the sharper model (up to 1080p). Needs fast internet.
- Smooth: the lighter model (720p). Keeps moving on slow internet.
- Auto: Sharp on a computer, unless the last Sharp session struggled (the look came back slowly for 8
  seconds); then the next start is Smooth. A Smooth session that runs well for 30 seconds lets the next
  start be Sharp again. What Auto learned is kept for 3 days.
The minutes on your account count the same for both; the website picks the model and its price.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

from .paths import data_dir

log = logging.getLogger(__name__)

NET_FILE = "look_net.json"
KEEP_S = 3 * 86400
WEAK_FPS, WEAK_S = 15.0, 8.0          # Sharp slower than this for this long = weak internet
STRONG_FPS, STRONG_S = 24.0, 30.0     # Smooth at least this fast for this long = strong internet
NAMES = {"auto": "Auto (best for your internet)", "sharp": "Sharp (needs fast internet)",
         "smooth": "Smooth (for slow internet)"}


def _file(root: Optional[Path] = None) -> Path:
    return (root or data_dir()) / NET_FILE


def remembered(root: Optional[Path] = None, now: Optional[float] = None) -> str:
    """'weak', 'strong' or '' (nothing known, or older than 3 days)."""
    now = time.time() if now is None else now
    try:
        d = json.loads(_file(root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    if not isinstance(d, dict) or d.get("net") not in ("weak", "strong"):
        return ""
    if not 0 <= now - float(d.get("at") or 0) <= KEEP_S:
        return ""
    return d["net"]


def remember(net: str, root: Optional[Path] = None, now: Optional[float] = None) -> None:
    try:
        _file(root).write_text(json.dumps({"net": net, "at": time.time() if now is None else now}), encoding="utf-8")
    except OSError:
        pass


def choose(setting: str, root: Optional[Path] = None, now: Optional[float] = None) -> str:
    """'sharp' or 'smooth' for the next start."""
    if setting in ("sharp", "smooth"):
        return setting
    return "smooth" if remembered(root, now) == "weak" else "sharp"


class Watch:
    """Fed the look's pictures per second once a second; learns weak or strong internet for Auto."""

    def __init__(self, quality: str, root: Optional[Path] = None):
        self.quality = quality
        self.root = root
        self._since: Optional[float] = None
        self.verdict = ""

    def feed(self, fps: float, now: Optional[float] = None) -> str:
        now = time.monotonic() if now is None else now
        if self.verdict:
            return self.verdict
        if self.quality == "sharp":
            bad = fps < WEAK_FPS
            if not bad:
                self._since = None
            elif self._since is None:
                self._since = now
            elif now - self._since >= WEAK_S:
                self.verdict = "weak"
        else:
            good = fps >= STRONG_FPS
            if not good:
                self._since = None
            elif self._since is None:
                self._since = now
            elif now - self._since >= STRONG_S:
                self.verdict = "strong"
        if self.verdict:
            log.info("Auto quality learned: %s internet (%s at %.0f pictures/s)", self.verdict, self.quality, fps)
            remember(self.verdict, self.root)
        return self.verdict
