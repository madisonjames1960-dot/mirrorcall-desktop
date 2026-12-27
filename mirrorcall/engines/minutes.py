"""Full Look paid from your MirrorCall account's minutes (mirrorcall.site), not your own Xmax key.

mirrorcall.site gives this computer a short-lived Xmax key for one session (Xmax itself limits it to
your minutes), and this backend tells the website every 10 seconds that the session is still on,
exactly like the studio page. The picture work itself is the normal Xmax backend.
"""
from __future__ import annotations

import logging
import threading
from typing import Callable, Optional

from .. import account, look_quality
from .base import EngineUnavailable

log = logging.getLogger(__name__)

# Set by the app before each Start (the person's choices on the Live Session page).
OPTIONS = {"quality": "auto", "takeover": True}


def neutral(msg: str) -> str:
    """The same words without the video service's name: people on MirrorCall minutes never see it
    (like the website studio, where only the owner page names it)."""
    m = str(msg or "")
    low = m.lower()
    if "no credits" in low:
        return "Your minutes have run out. Message the owner to buy more."
    if "did not accept this api key" in low:
        return "The video service didn't accept this session. Please press Start again."
    import re
    m = re.sub(r"\s*(Check it|Add credits) at platform\.xmax\.ai\.?", "", m)
    m = m.replace("Full Look (Xmax)", "Full Look").replace("Xmax's", "The video service's")
    m = re.sub(r"\bXmax\b", "the video service", m)
    return m[:1].upper() + m[1:] if m else m


class MinutesBackend:
    def __init__(self, token: str, ref_jpeg: bytes, on_frame, on_tick, on_state, on_error, model: str = "",
                 session_factory: Callable[..., account.StudioSession] = account.StudioSession,
                 xmax_factory: Optional[Callable[..., object]] = None, beat_s: float = account.BEAT_S):
        self.ref = ref_jpeg
        self.on_frame, self.on_tick, self.on_state, self.on_error = on_frame, on_tick, on_state, on_error
        q = look_quality.choose(OPTIONS.get("quality", "auto"))
        self.quality = q
        self.session = session_factory(token=token, quality=q, takeover=bool(OPTIONS.get("takeover", True)))
        self._watch = look_quality.Watch(q)
        self._n, self._t, self._seen = 0, None, False
        self._xmax_factory = xmax_factory
        self.beat_s = beat_s
        self.xmax = None
        self._stop = threading.Event()
        self._beater: Optional[threading.Thread] = None
        self.used_seconds = 0

    def start(self, timeout: float) -> None:
        try:
            self.session.start()
        except account.AccountError as e:
            raise EngineUnavailable(str(e)) from e
        log.info("minutes session started (%s left)", account.minutes_text(self.session.balance))
        self._beater = threading.Thread(target=self._beat_loop, name="minutes-beat", daemon=True)
        self._beater.start()
        factory = self._xmax_factory
        if factory is None:
            from .xmax import XmaxBackend
            factory = XmaxBackend
        try:
            self.xmax = factory(self.session.temp_key, self.ref, self._got_frame, self._got_tick, self.on_state,
                                lambda m: self.on_error(neutral(m)), model=self.session.model)
            self.xmax.start(timeout)
        except EngineUnavailable as e:
            self.close()
            raise EngineUnavailable(neutral(str(e))) from e
        except Exception:
            self.close()
            raise

    def _got_frame(self, rgb) -> None:
        self._n += 1
        self._seen = True
        self.on_frame(rgb)

    def _got_tick(self, seconds: int) -> None:
        # once a second: how fast the look comes back, for Auto quality
        import time
        now = time.monotonic()
        if self._seen and self._t is not None and now > self._t:   # only once the look is showing
            self._watch.feed(self._n / (now - self._t), now)
        self._t, self._n = now, 0
        self.on_tick(seconds)

    def _beat_loop(self) -> None:
        while not self._stop.wait(self.beat_s):
            try:
                why = self.session.beat()
            except Exception:
                log.exception("minutes keep-alive failed")
                continue
            if why:
                self.on_error(why)
                return

    @property
    def balance_seconds(self) -> int:
        return self.session.balance

    def send(self, rgb) -> None:
        if self.xmax is not None:
            self.xmax.send(rgb)

    def close(self) -> None:
        self._stop.set()
        x, self.xmax = self.xmax, None
        if x is not None:
            try:
                x.close()
            except Exception:
                pass
        try:
            self.used_seconds = self.session.stop()
        except Exception:
            log.exception("could not end the minutes session")
