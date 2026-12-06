"""Live microphone -> (optional processing) -> output device (e.g. a free virtual audio cable).

Your own voice is used by default (no conversion = lowest delay). A voice-converter plug-in
slot exists; if a converter ever fails, the code falls back to your original voice instantly.
"""
from __future__ import annotations

import logging
import threading
from typing import Callable, List, Optional

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 48000
BLOCK = 480  # 10 ms blocks: low delay


def _sd():
    try:
        import sounddevice as sd
        return sd
    except Exception as e:  # PortAudio missing etc.
        log.warning("Audio unavailable: %s", e)
        return None


def list_devices(kind: str) -> List[str]:
    """kind = 'input' or 'output'. Names of devices on the default host API (WASAPI/MME on Windows)."""
    sd = _sd()
    if sd is None:
        return []
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    names, seen = [], set()
    try:
        for d in sd.query_devices():
            if d[key] > 0 and d["name"] not in seen:
                seen.add(d["name"])
                names.append(d["name"])
    except Exception as e:
        log.warning("Could not list audio devices: %s", e)
    return names


def find_virtual_cable() -> Optional[str]:
    for n in list_devices("output"):
        u = n.upper()
        if "CABLE INPUT" in u or "VB-AUDIO" in u or "VOICEMEETER INPUT" in u:
            return n
    return None


class VoiceConverter:
    """Plug-in interface. process() gets float32 mono blocks and must return the same length."""
    name = "none"

    def process(self, block: np.ndarray) -> np.ndarray:
        return block


class VoiceProcessor:
    """High-pass filter (removes rumble), noise gate (silences background hiss), soft limiter (no clipping)."""

    def __init__(self, gate_db: float = -45.0, sr: int = SAMPLE_RATE):
        self.gate = 10 ** (gate_db / 20)
        self.sr = sr
        self._env = 0.0
        self._gain = 0.0
        from scipy.signal import butter, lfilter_zi
        self._b, self._a = butter(2, 80.0 / (sr / 2), btype="highpass")
        self._zi = lfilter_zi(self._b, self._a) * 0.0
        self.level_db = -120.0

    def process(self, x: np.ndarray) -> np.ndarray:
        from scipy.signal import lfilter
        # 80 Hz high-pass (C speed, keeps filter state between blocks)
        y, self._zi = lfilter(self._b, self._a, x, zi=self._zi)
        y = y.astype(np.float32)
        rms = float(np.sqrt(np.mean(y * y)) + 1e-9)
        self.level_db = 20 * np.log10(rms)
        # envelope + smooth gate (fast open, slow close)
        self._env = max(rms, self._env * 0.9)
        target = 1.0 if self._env > self.gate else 0.0
        step = 0.5 if target > self._gain else 0.05
        g0 = self._gain
        self._gain += (target - self._gain) * step
        ramp = np.linspace(g0, self._gain, len(y), dtype=np.float32)
        y = y * ramp
        # soft limiter: gentle above ~0.7, hard ceiling below full scale so it never clips
        return np.clip(np.tanh(y * 1.2) / np.tanh(1.2), -0.98, 0.98).astype(np.float32)


class AudioRouter:
    def __init__(self, input_name: Optional[str], output_name: Optional[str],
                 processing: bool = True, gate_db: float = -45.0,
                 converter: Optional[VoiceConverter] = None):
        self.input_name = input_name
        self.output_name = output_name
        self.processing = processing
        self.proc = VoiceProcessor(gate_db)
        self.converter = converter or VoiceConverter()
        self.converter_failed = False
        self._stream = None
        self._lock = threading.Lock()
        self.latency_s = 0.0
        self.error: Optional[str] = None
        self.on_level: Optional[Callable[[float], None]] = None
        self.muted = False
        # voice delay line (to wait for a Cloud Face picture that arrives late)
        self._delay_buf = np.zeros(int(SAMPLE_RATE * 0.6) + BLOCK, np.float32)
        self._delay_pos = 0
        self._delay = 0                                 # samples

    def set_delay(self, seconds: float) -> None:
        """Hold the voice back by this long (0..0.5 s) so it matches a late picture."""
        self._delay = int(np.clip(seconds, 0.0, 0.5) * SAMPLE_RATE)

    def _delayed(self, y: np.ndarray) -> np.ndarray:
        n, buf = len(y), self._delay_buf
        size = len(buf)
        idx = (self._delay_pos + np.arange(n)) % size
        buf[idx] = y
        out = buf[(idx - self._delay) % size].copy()
        self._delay_pos = (self._delay_pos + n) % size
        return out

    def _callback(self, indata, outdata, frames, time_info, status):
        x = indata[:, 0].astype(np.float32, copy=True)
        if self.muted:
            outdata[:] = 0
            return
        y = x
        if self.processing:
            y = self.proc.process(y)
        if self.converter.name != "none" and not self.converter_failed:
            try:
                z = self.converter.process(y)
                if z.shape == y.shape and np.isfinite(z).all():
                    y = z
                else:
                    raise ValueError("bad converter output")
            except Exception as e:  # fall back to the real voice, never go silent
                self.converter_failed = True
                log.error("Voice converter failed, using original voice: %s", e)
        if self._delay:
            y = self._delayed(y)
        else:
            self._delayed(y)                          # keep the line filled, so switching on is smooth
        outdata[:] = np.repeat(y[:, None], outdata.shape[1], axis=1)

    def start(self) -> bool:
        sd = _sd()
        if sd is None:
            self.error = "Audio library not available"
            return False
        try:
            self._stream = sd.Stream(
                samplerate=SAMPLE_RATE, blocksize=BLOCK, dtype="float32",
                channels=(1, 2), device=(self.input_name, self.output_name),
                latency="low", callback=self._callback,
            )
            self._stream.start()
            lat = self._stream.latency
            self.latency_s = float(sum(lat)) if isinstance(lat, (tuple, list)) else float(lat)
            self.error = None
            return True
        except Exception as e:
            self.error = f"Could not open audio devices: {e}"
            log.error(self.error)
            self._stream = None
            return False

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    @property
    def running(self) -> bool:
        return self._stream is not None and self._stream.active
