"""Microphone in (16 kHz PCM16 chunks for the avatar) and the avatar's voice out (speakers)."""
from __future__ import annotations

import collections
import logging
import threading
from typing import Callable, Optional

import numpy as np

log = logging.getLogger(__name__)

MIC_RATE = 16000
CHUNK = 1600                     # 100 ms (LemonSlice recommends 80-100 ms chunks)


def _sd():
    try:
        import sounddevice as sd
        return sd
    except Exception as e:
        log.warning("Audio unavailable: %s", e)
        return None


class Mic:
    """Calls on_chunk(int16 bytes) every 100 ms while open."""

    def __init__(self, on_chunk: Callable[[bytes], None], device: Optional[str] = None):
        self.on_chunk, self.device = on_chunk, device
        self._stream = None
        self.error: Optional[str] = None

    def start(self) -> bool:
        sd = _sd()
        if sd is None:
            self.error = "No sound system found on this computer."
            return False
        try:
            def cb(indata, frames, t, status):
                self.on_chunk(bytes(indata))
            self._stream = sd.RawInputStream(samplerate=MIC_RATE, channels=1, dtype="int16", blocksize=CHUNK,
                                             device=self.device or None, callback=cb)
            self._stream.start()
            return True
        except Exception as e:
            self.error = f"Could not open the microphone: {e}"
            self._stream = None
            return False

    def stop(self) -> None:
        s, self._stream = self._stream, None
        if s is not None:
            try:
                s.stop()
                s.close()
            except Exception:
                pass


class Speaker:
    """Plays int16 mono audio. Opens (or re-opens) at the sample rate the avatar sends."""

    def __init__(self, device: Optional[str] = None, max_s: float = 3.0):
        self.device = device
        self._rate = 0
        self._stream = None
        self._buf = collections.deque()
        self._lock = threading.Lock()
        self._max = max_s
        self.muted = False
        self.error: Optional[str] = None

    def play(self, pcm: np.ndarray, rate: int) -> None:
        if self.muted or pcm.size == 0:
            return
        if rate != self._rate:
            self._open(rate)
        with self._lock:
            self._buf.append(pcm.astype(np.int16))
            while sum(len(b) for b in self._buf) > self._max * max(1, self._rate):
                self._buf.popleft()                         # never let the voice fall far behind the face

    def _open(self, rate: int) -> None:
        self.close()
        sd = _sd()
        if sd is None:
            self.error = "No sound system found on this computer."
            return
        self._rate = rate
        pending = np.zeros(0, np.int16)

        def cb(outdata, frames, t, status):
            nonlocal pending
            with self._lock:
                while len(pending) < frames and self._buf:
                    pending = np.concatenate([pending, self._buf.popleft()])
            n = min(frames, len(pending))
            out = np.zeros(frames, np.int16)
            out[:n] = pending[:n]
            pending = pending[n:]
            outdata[:] = out.tobytes()
        try:
            self._stream = sd.RawOutputStream(samplerate=rate, channels=1, dtype="int16", blocksize=0,
                                              device=self.device or None, callback=cb)
            self._stream.start()
        except Exception as e:
            self.error = f"Could not play the avatar's voice: {e}"
            self._stream = None

    def close(self) -> None:
        s, self._stream = self._stream, None
        with self._lock:
            self._buf.clear()
        if s is not None:
            try:
                s.stop()
                s.close()
            except Exception:
                pass


class VoiceGate:
    """Sends voice only while you speak: a short lead-in, the speech, then an end-of-turn after a pause.
    feed(chunk) returns a list of actions: ("audio", bytes) / ("end", None)."""

    def __init__(self, threshold: float = 500.0, lead_chunks: int = 3, quiet_chunks: int = 7):
        self.threshold, self.lead, self.quiet_n = threshold, lead_chunks, quiet_chunks
        self._pre = collections.deque(maxlen=lead_chunks)
        self._talking = False
        self._quiet = 0

    def feed(self, chunk: bytes):
        a = np.frombuffer(chunk, np.int16).astype(np.float32)
        loud = a.size > 0 and float(np.sqrt(np.mean(a * a))) >= self.threshold
        out = []
        if not self._talking:
            if loud:
                self._talking, self._quiet = True, 0
                out += [("audio", c) for c in self._pre]
                self._pre.clear()
                out.append(("audio", chunk))
            else:
                self._pre.append(chunk)
            return out
        out.append(("audio", chunk))
        self._quiet = 0 if loud else self._quiet + 1
        if self._quiet >= self.quiet_n:
            self._talking = False
            out.append(("end", None))
        return out

    @property
    def talking(self) -> bool:
        return self._talking
