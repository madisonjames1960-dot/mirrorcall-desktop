"""Provider comparison: the same photo on every set-up provider, measured the same way.

Measured on this computer: avatar set-up time, time to first picture, pictures per second, picture size,
reply delay (text or voice sent -> first avatar voice back), stalls and errors.
Provider-reported: only what a provider's API returns about the session (e.g. LemonSlice credits used).
Your ratings (1-5): face likeness, lip-sync, head movement, expressions - things only a person can judge.
Nothing is estimated or made up: a value that could not be measured is saved as "not measured".
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from ..paths import data_dir
from .base import ProviderError, photo_id

log = logging.getLogger(__name__)

RESULTS_FILE = "avatar_tests.json"
TEST_LINE = "Hello! This is a MirrorCall test of my live digital human. How does my voice look?"
RATINGS = ("Face likeness", "Lip-sync", "Head movement", "Expressions")


@dataclass
class TestResult:
    provider: str
    title: str
    when: float = field(default_factory=time.time)
    photo: str = ""
    ok: bool = False
    measured: Dict[str, Optional[float]] = field(default_factory=dict)
    provider_reported: Dict[str, str] = field(default_factory=dict)
    ratings: Dict[str, int] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def results_path(root: Optional[Path] = None) -> Path:
    p = (root or data_dir()) / "avatar_engines"
    p.mkdir(parents=True, exist_ok=True)
    return p / RESULTS_FILE


def load_results(root: Optional[Path] = None) -> List[dict]:
    try:
        d = json.loads(results_path(root).read_text(encoding="utf-8"))
        return d if isinstance(d, list) else []
    except (OSError, ValueError):
        return []


def save_result(r: TestResult, root: Optional[Path] = None) -> None:
    rows = load_results(root)
    rows.append(asdict(r))
    results_path(root).write_text(json.dumps(rows[-200:], indent=1), encoding="utf-8")


def set_ratings(index: int, ratings: Dict[str, int], root: Optional[Path] = None) -> None:
    rows = load_results(root)
    if 0 <= index < len(rows):
        rows[index]["ratings"] = {k: int(v) for k, v in ratings.items() if k in RATINGS and 1 <= int(v) <= 5}
        results_path(root).write_text(json.dumps(rows, indent=1), encoding="utf-8")


def speech_sample(text: str = TEST_LINE) -> Optional[bytes]:
    """16 kHz mono PCM16 of a spoken test line, made with Windows' built-in voice (System.Speech).
    Only on Windows; returns None anywhere else or if Windows has no voice installed."""
    if sys.platform != "win32":
        return None
    fd, path = tempfile.mkstemp(suffix=".wav", prefix="mc_voice_")
    os.close(fd)
    safe = text.replace("'", "''")
    ps = ("Add-Type -AssemblyName System.Speech;"
          "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
          "$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,"
          "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono);"
          f"$s.SetOutputToWaveFile('{path}', $f); $s.Speak('{safe}'); $s.Dispose()")
    try:
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], timeout=40,
                       capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        with wave.open(path, "rb") as w:
            if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
                return None
            return w.readframes(w.getnframes())
    except Exception as e:
        log.info("No Windows test voice: %s", e)
        return None
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def run_test(runner, jpeg: bytes, seconds: float = 20.0, progress: Callable[[str], None] = lambda s: None,
             voice: Optional[bytes] = None, sleep=time.sleep) -> TestResult:
    """One provider, one photo. runner is an AvatarRunner. Always stops the session (billing) at the end."""
    caps = runner.cls.capabilities
    r = TestResult(runner.pid, runner.cls.title, photo=photo_id(jpeg))
    try:
        progress("Checking keys...")
        runner.check()
        progress("Making the avatar from the photo...")
        r.notes.append(runner.prepare(jpeg))
        progress("Starting the live session...")
        runner.start()
        t0 = time.monotonic()
        while runner.latest is None and time.monotonic() - t0 < 45 and not runner.stats.errors:
            sleep(0.1)
        if runner.latest is None:
            raise ProviderError(runner.stats.errors[-1] if runner.stats.errors else "No pictures came back.")
        if caps.text_input and (caps.voice_input is False or getattr(runner.provider, "mode", "text") == "text"):
            progress("Sending a test sentence...")
            runner.say(TEST_LINE)
        elif caps.voice_input:
            if voice:
                progress("Sending a spoken test sentence...")
                for i in range(0, len(voice), 3200):           # 100 ms chunks
                    runner.send_voice(voice[i:i + 3200])
                runner.end_turn()
            else:
                r.notes.append("Reply delay not measured: no Windows test voice was available.")
        t1 = time.monotonic()
        while time.monotonic() - t1 < seconds:
            if runner.status == "Error":
                break
            sleep(0.25)
        r.ok = not runner.stats.errors
    except ProviderError as e:
        r.errors.append(str(e))
    finally:
        try:
            r.provider_reported = runner.provider_numbers() if runner.live else {}
        except Exception:
            pass
        runner.stop()
    s = runner.stats
    r.measured = {"avatar_setup_s": s.prepare_s, "connect_s": s.connect_s, "first_picture_s": s.first_frame_s,
                  "pictures_per_s": s.fps or None, "width": s.width or None, "height": s.height or None,
                  "reply_delay_s": s.reply_delay_s, "stalls": s.stalls}
    for e in s.errors:
        if e not in r.errors:
            r.errors.append(e)
    r.ok = r.ok and not r.errors
    return r


LABELS = {"avatar_setup_s": ("Avatar set-up", "s"), "connect_s": ("Session open", "s"),
          "first_picture_s": ("First picture", "s"), "pictures_per_s": ("Pictures per second", ""),
          "width": ("Width", "px"), "height": ("Height", "px"), "reply_delay_s": ("Reply delay", "s"),
          "stalls": ("Stalls over 2 s", "")}


def describe(row: dict) -> List[str]:
    out = []
    for k, (name, unit) in LABELS.items():
        v = row.get("measured", {}).get(k)
        out.append(f"{name}: " + ("not measured" if v is None else f"{v:g}{(' ' + unit) if unit else ''}"))
    return out
