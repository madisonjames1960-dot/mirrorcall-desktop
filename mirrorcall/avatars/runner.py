"""Runs one avatar provider in its own background thread and asyncio loop, so the window never freezes.

The UI calls the plain methods here (check, prepare, start, say, mic_on, stop...). Each one runs the
provider's coroutine on the session loop and waits for it (with a time limit). Pictures and the avatar's
voice come back through callbacks; the UI reads `latest` and `stats` on a timer.

Everything measured here is measured on this computer (stats). Provider-reported numbers are kept apart.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Callable, Dict, Optional

import numpy as np

from .audio_io import MIC_RATE, Mic, Speaker, VoiceGate
from .base import (CONFIGURED, CONNECTED, CONNECTING, ERROR, AvatarProvider, ProviderError,
                   SessionStats, redact)
from .keys import AvatarState, Credentials, RemoteAvatars

log = logging.getLogger(__name__)

STALL_S = 2.0


class AvatarRunner:
    def __init__(self, provider_id: str, creds: Optional[Dict[str, str]] = None, state: Optional[AvatarState] = None,
                 provider_cls=None, mic_device: Optional[str] = None, speaker_device: Optional[str] = None,
                 play_audio: bool = True):
        from . import PROVIDERS
        self.pid = provider_id
        self.cls = provider_cls or PROVIDERS[provider_id]
        self.state = state or AvatarState()
        self.creds = creds if creds is not None else Credentials().get(provider_id)
        self.status = CONFIGURED
        self.detail = ""
        self.latest: Optional[np.ndarray] = None
        self.stats = SessionStats()
        self.live = False
        self._mic_device = mic_device
        self.speaker = Speaker(speaker_device) if play_audio else None
        self.mic: Optional[Mic] = None
        self.gate = VoiceGate()
        self._t_start = 0.0
        self._t_last = 0.0
        self._fps_n, self._fps_t = 0, 0.0
        self._t_said: Optional[float] = None
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True, name=f"avatar-{provider_id}")
        self._thread.start()
        opts = self.state.options(provider_id)
        self.provider: AvatarProvider = self.cls(self.creds, on_video=self._on_video, on_audio=self._on_audio,
                                                 on_event=self._on_event,
                                                 remote_store=RemoteAvatars(self.state, provider_id), options=opts)

    # ---------- run a provider coroutine on the session loop ----------
    def _run(self, coro, timeout: float):
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return fut.result(timeout)
        except ProviderError as e:
            raise ProviderError(redact(str(e), self.creds)) from None
        except TimeoutError:
            fut.cancel()
            raise ProviderError(f"{self.cls.title} did not answer in time.") from None
        except Exception as e:                       # unexpected: never let a key reach the screen or log
            msg = redact(f"{type(e).__name__}: {e}", self.creds)
            log.warning("%s: %s", self.cls.title, msg)
            raise ProviderError(f"{self.cls.title}: {msg}") from None

    def _set(self, status: str, detail: str = "") -> None:
        self.status, self.detail = status, redact(detail, self.creds)

    # ---------- callbacks (session thread) ----------
    def _on_video(self, rgb: np.ndarray) -> None:
        now = time.monotonic()
        if self.stats.first_frame_s is None and self._t_start:
            self.stats.first_frame_s = round(now - self._t_start, 2)
        if self._t_last and now - self._t_last > STALL_S and self.live:
            self.stats.stalls += 1
        self._t_last = now
        self.latest = rgb
        self.stats.frames += 1
        self.stats.height, self.stats.width = int(rgb.shape[0]), int(rgb.shape[1])
        self._fps_n += 1
        if now - self._fps_t >= 1.0:
            self.stats.fps = round(self._fps_n / (now - self._fps_t), 1) if self._fps_t else 0.0
            self._fps_t, self._fps_n = now, 0
        if self.status == CONNECTING:
            self._set(CONNECTED, "Live.")

    def _on_audio(self, pcm: np.ndarray, rate: int) -> None:
        if self._t_said is not None and pcm.size and float(np.abs(pcm.astype(np.int32)).mean()) > 200:
            self.stats.reply_delay_s = round(time.monotonic() - self._t_said, 2)
            self._t_said = None
        if self.speaker is not None:
            self.speaker.play(pcm, rate)

    def _on_event(self, status: str, detail: str) -> None:
        if status == ERROR:
            self.stats.errors.append(redact(detail, self.creds))
        self._set(status, detail or self.detail)

    # ---------- what the UI calls ----------
    def check(self) -> str:
        missing = self.cls.missing(self.creds)
        if missing:
            raise ProviderError("Missing: " + ", ".join(missing))
        msg = self._run(self.provider.check_credentials(), 40)
        for k, v in self.provider.options.items():          # e.g. D-ID's accepted key format
            if self.state.options(self.pid).get(k) != v:
                self.state.set_option(self.pid, k, v)
        return msg

    def prepare(self, jpeg: bytes) -> str:
        t0 = time.monotonic()
        msg = self._run(self.provider.prepare(jpeg), 300)
        self.stats.prepare_s = round(time.monotonic() - t0, 2)
        return msg

    def start(self) -> None:
        self._set(CONNECTING, "Opening the live session...")
        self._t_start = time.monotonic()
        try:
            self._run(self.provider.start(), 120)
        except ProviderError as e:
            self._set(ERROR, str(e))
            self.stats.errors.append(str(e))
            raise
        self.stats.connect_s = round(time.monotonic() - self._t_start, 2)
        self.live = True
        if self.status == CONNECTING and self.latest is not None:
            self._set(CONNECTED, "Live.")

    def say(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        self._t_said = time.monotonic()
        self._run(self.provider.send_text(text[:2000]), 30)

    def send_voice(self, pcm16: bytes) -> None:
        """Send voice audio now (used by the provider test with a recorded sample)."""
        if self._t_said is None:
            self._t_said = time.monotonic()
        self._run(self.provider.send_audio(pcm16, MIC_RATE), 15)

    def end_turn(self) -> None:
        self._run(self.provider.end_turn(), 15)

    def mic_on(self) -> Optional[str]:
        if not self.cls.capabilities.voice_input:
            return f"{self.cls.title} cannot use your microphone voice."
        if self.mic is not None:
            return None
        self.mic = Mic(self._mic_chunk, self._mic_device)
        if not self.mic.start():
            err, self.mic = self.mic.error, None
            return err
        return None

    def mic_off(self) -> None:
        m, self.mic = self.mic, None
        if m is not None:
            m.stop()
            if self.gate.talking:
                asyncio.run_coroutine_threadsafe(self.provider.end_turn(), self._loop)
            self.gate = VoiceGate()

    def _mic_chunk(self, chunk: bytes) -> None:                 # sound thread
        for kind, data in self.gate.feed(chunk):
            if kind == "audio":
                if self._t_said is None:
                    self._t_said = time.monotonic()
                asyncio.run_coroutine_threadsafe(self._safe(self.provider.send_audio(data, MIC_RATE)), self._loop)
            else:
                asyncio.run_coroutine_threadsafe(self._safe(self.provider.end_turn()), self._loop)

    async def _safe(self, coro) -> None:
        try:
            await coro
        except Exception as e:
            self._on_event(ERROR, str(e))

    def interrupt(self) -> None:
        self._run(self.provider.interrupt(), 15)

    def remove_remote(self, pid: str) -> str:
        return self._run(self.provider.remove_remote(pid), 60)

    def stop(self) -> None:
        self.mic_off()
        try:
            self._run(self.provider.stop(), 25)
        except ProviderError as e:
            log.info("%s stop: %s", self.cls.title, e)
        self.live = False
        if self.speaker is not None:
            self.speaker.close()
        if self.status != ERROR:
            self._set(CONFIGURED, "Session ended.")

    def close(self) -> None:
        """Stop everything and end the background thread."""
        if self.live:
            self.stop()
        try:
            self._loop.call_soon_threadsafe(self._loop.stop)
        except RuntimeError:
            pass
        self._thread.join(timeout=5)

    @property
    def stalled(self) -> bool:
        return self.live and self._t_last > 0 and time.monotonic() - self._t_last > STALL_S

    def provider_numbers(self) -> Dict[str, str]:
        out = dict(self.provider.session_reported())
        fn = getattr(self.provider, "credits_used", None)
        if fn is not None:
            try:
                c = self._run(fn(), 20)
                if c is not None:
                    out["Credits used (LemonSlice reported)"] = f"{c:g}"
            except ProviderError:
                pass
        return out


def run_in_thread(fn: Callable, done: Callable) -> threading.Thread:
    """Run fn() off the UI thread; done(result, error_text) is called with the outcome (on that thread)."""
    def go():
        try:
            r = fn()
        except Exception as e:
            done(None, str(e))
            return
        done(r, None)
    t = threading.Thread(target=go, daemon=True)
    t.start()
    return t
