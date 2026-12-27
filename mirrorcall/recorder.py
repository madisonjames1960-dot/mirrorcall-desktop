"""Record a video with your look (like "Record a video" on mirrorcall.site), saved as an MP4 file.

- Records exactly what others see in a call: your look with the small tag, at the session's size.
- Wide (16:9) like the camera, or Tall (9:16) for phones (cut from the middle of the wide picture).
- Your voice (optional) is recorded from your microphone and moved later by the look's own delay, so
  your lips and voice match. The delay can also be set by hand.
- Up to 10 minutes a video. Minutes count while Full Look is on, the same as in a call.
- The file goes to Videos\\MirrorCall. Nothing is uploaded.

The video is made by FFmpeg (a separate program that comes with MirrorCall, from imageio-ffmpeg), as
H.264 + AAC in an MP4 that plays on phones, WhatsApp, Windows and Mac.
"""
from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np

log = logging.getLogger(__name__)

MAX_S = 10 * 60
RATE = 48000


def videos_dir() -> Path:
    """Videos\\MirrorCall (made if missing); MIRRORCALL_VIDEOS changes it (tests)."""
    env = os.environ.get("MIRRORCALL_VIDEOS")
    if env:
        p = Path(env)
    else:
        base = Path.home() / "Videos"
        if os.name == "nt":
            try:
                import ctypes
                from ctypes import wintypes
                buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
                if ctypes.windll.shell32.SHGetFolderPathW(None, 0x000E, None, 0, buf) == 0:   # CSIDL_MYVIDEO
                    base = Path(buf.value)
            except Exception:
                pass
        p = base / "MirrorCall"
    p.mkdir(parents=True, exist_ok=True)
    return p


def ffmpeg_exe() -> Optional[str]:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:
        log.warning("FFmpeg not found: %s", e)
        return None


def _quiet():
    if os.name == "nt":
        return {"creationflags": 0x08000000}      # CREATE_NO_WINDOW: no black box pops up
    return {}


def tall_crop(frame: np.ndarray) -> np.ndarray:
    """The middle 9:16 of a wide picture (even sizes, as H.264 needs)."""
    h, w = frame.shape[:2]
    tw = min(w, int(h * 9 / 16)) // 2 * 2
    x = (w - tw) // 2
    return frame[:h // 2 * 2, x:x + tw]


class RecordError(Exception):
    pass


class Recorder:
    """push(frame) from the video loop; start() / stop() from the app."""

    def __init__(self, size: tuple, fps: int, shape: str = "wide", voice: bool = True,
                 mic_device: Optional[str] = None, delay_ms: int = -1,
                 look_delay_ms: Callable[[], float] = lambda: 0.0, out_dir: Optional[Path] = None,
                 ffmpeg: Optional[str] = None, on_limit: Optional[Callable[[], None]] = None,
                 max_s: float = MAX_S, mic_factory=None):
        self.fps = max(10, min(30, int(fps)))
        self.shape = "tall" if shape == "tall" else "wide"
        w, h = size
        if self.shape == "tall":
            w = min(w, int(h * 9 / 16)) // 2 * 2
        self.w, self.h = w // 2 * 2, h // 2 * 2
        self.voice = voice
        self.mic_device = mic_device
        self.delay_ms = delay_ms
        self.look_delay_ms = look_delay_ms
        self.out_dir = out_dir or videos_dir()
        self.ffmpeg = ffmpeg or ffmpeg_exe()
        self.on_limit = on_limit
        self.max_s = max_s
        self._mic_factory = mic_factory
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._audio = []
        self._mic = None
        self._delays = []
        self.started_at = 0.0
        self.frames = 0
        self.path: Optional[Path] = None
        self.voice_error: Optional[str] = None
        self.error: Optional[str] = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def seconds(self) -> float:
        return time.monotonic() - self.started_at if self.started_at else 0.0

    def push(self, frame: np.ndarray) -> None:
        """The newest picture others see (RGB). Cheap: only keeps a reference."""
        if self.running:
            with self._lock:
                self._frame = frame

    def start(self) -> None:
        if not self.ffmpeg:
            raise RecordError("The part that saves videos is missing. Install MirrorCall again.")
        stamp = datetime.now().strftime("%Y-%m-%d %H-%M-%S")
        self.path = self.out_dir / f"MirrorCall {stamp}.mp4"
        self._raw = self.out_dir / f".recording-{stamp}.mp4"
        cmd = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.w}x{self.h}", "-r", str(self.fps), "-i", "-",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
               "-g", str(self.fps * 2), str(self._raw)]
        try:
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                          stderr=subprocess.PIPE, **_quiet())
        except OSError as e:
            raise RecordError(f"Could not start recording: {e}") from e
        if self.voice:
            self._start_mic()
        self.started_at = time.monotonic()
        self._stop.clear()
        self._thread = threading.Thread(target=self._write, name="mirrorcall-record", daemon=True)
        self._thread.start()

    def _start_mic(self) -> None:
        try:
            if self._mic_factory:
                self._mic = self._mic_factory(self._got_audio)
            else:
                import sounddevice as sd
                dev = self.mic_device
                self._mic = sd.InputStream(samplerate=RATE, channels=1, dtype="int16", device=dev,
                                           callback=lambda data, n, t, s: self._got_audio(data.copy()))
            self._mic.start()
        except Exception as e:
            self._mic = None
            self.voice_error = f"Your voice isn't recorded: {e}"
            log.warning(self.voice_error)

    def _got_audio(self, chunk: np.ndarray) -> None:
        if not self._stop.is_set():
            self._audio.append(chunk.reshape(-1).astype(np.int16))

    def _write(self) -> None:
        """Writes one picture every 1/fps seconds (the newest one), so the video keeps real time."""
        import cv2
        step = 1.0 / self.fps
        t0 = time.monotonic()
        n = 0
        last = None
        try:
            while not self._stop.is_set():
                due = t0 + n * step
                wait = due - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                with self._lock:
                    f = self._frame
                if f is not None and f is not last:
                    last = f
                    if self.shape == "tall":
                        f = tall_crop(f)
                    if f.shape[1] != self.w or f.shape[0] != self.h:
                        f = cv2.resize(f, (self.w, self.h), interpolation=cv2.INTER_AREA)
                    buf = np.ascontiguousarray(f, dtype=np.uint8).tobytes()
                elif last is None:
                    buf = bytes(self.w * self.h * 3)          # black until the first picture
                self._proc.stdin.write(buf)
                n += 1
                self.frames = n
                if n % self.fps == 0:
                    try:
                        self._delays.append(float(self.look_delay_ms()))
                    except Exception:
                        pass
                if time.monotonic() - t0 >= self.max_s:
                    log.info("recording reached %d minutes", self.max_s // 60)
                    if self.on_limit:
                        threading.Thread(target=self.on_limit, daemon=True).start()
                    break
        except (BrokenPipeError, OSError, ValueError) as e:
            self.error = f"Recording stopped: {e}"
            log.warning(self.error)

    def voice_delay_s(self) -> float:
        if self.delay_ms >= 0:
            return self.delay_ms / 1000.0
        d = sorted(x for x in self._delays if 0 <= x < 3000)
        return (d[len(d) // 2] / 1000.0) if d else 0.4

    def stop(self) -> Optional[Path]:
        """Finishes the file. Returns its path, or None when nothing could be saved (error says why)."""
        if self._proc is None:
            return None
        self._stop.set()
        if self._thread:
            self._thread.join(5)
        if self._mic is not None:
            try:
                self._mic.stop()
                self._mic.close()
            except Exception:
                pass
        err = b""
        try:
            self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait(5)
        try:
            err = self._proc.stderr.read() or b""
        except (OSError, ValueError):
            err = b""
        proc, self._proc = self._proc, None
        if proc.returncode != 0 or not self._raw.exists() or self.frames == 0:
            self.error = self.error or ("The video couldn't be saved. " + err.decode("utf-8", "replace")[-200:]).strip()
            self._cleanup()
            return None
        audio = np.concatenate(self._audio) if self._audio else None
        wav = None
        cmd = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(self._raw)]
        if audio is not None and audio.size > RATE // 4:
            wav = self._raw.with_suffix(".wav")
            with wave.open(str(wav), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(RATE)
                w.writeframes(audio.tobytes())
            # the look shows your movements a little late: move your voice by the same time
            cmd += ["-itsoffset", f"{self.voice_delay_s():.3f}", "-i", str(wav), "-map", "0:v:0", "-map", "1:a:0",
                    "-c:a", "aac", "-b:a", "128k", "-af", "apad", "-shortest"]
        cmd += ["-c:v", "copy", "-movflags", "+faststart", str(self.path)]
        try:
            r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=300, **_quiet())
            ok = r.returncode == 0 and self.path.exists()
            if not ok:
                self.error = ("The video couldn't be finished. " + r.stderr.decode("utf-8", "replace")[-200:]).strip()
        except (OSError, subprocess.TimeoutExpired) as e:
            ok = False
            self.error = f"The video couldn't be finished: {e}"
        self._cleanup(wav)
        return self.path if ok else None

    def _cleanup(self, wav: Optional[Path] = None) -> None:
        for p in (self._raw, wav):
            if p is not None:
                try:
                    p.unlink()
                except OSError:
                    pass
