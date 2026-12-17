"""Setting up Face Swap and Full Look: real connection tests and which one a call uses.

Rules that keep MirrorCall a finished product, never a half one:
- An engine is only used in calls after a REAL test passed (same code path as a call).
- Requests for a cloud access code go to the seller (WhatsApp) - a real, working action, not a dead button.
"""
from __future__ import annotations

import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from . import hardware


# ---------- a real test of an engine ----------
@dataclass
class EngineTest:
    engine: str
    ok: bool
    fps: float = 0.0
    message: str = ""
    switched_to_fast: bool = False          # Face Swap: High quality was too slow, Fast is used
    when: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {"engine": self.engine, "ok": self.ok, "fps": round(self.fps, 1),
                "message": self.message, "when": self.when}


def saved_tests(settings) -> Dict[str, dict]:
    return dict((settings.extra or {}).get("engine_tests", {}))


FULL_PASS_FPS = 12


def test_full_look(key: Optional[str] = None, seconds: float = 6.0, backend_factory=None,
                   reference=None) -> tuple:
    """Connect to the chosen Full Look platform with the photo, send a few seconds of sample video, measure it.
    Returns (EngineTest, last picture or None) - the picture shows the person what Full Look made."""
    from .samples import driver_frames, sample_face
    from . import tracking
    from .engines import EngineParams, EngineUnavailable
    from .engines.full_look import FullLookEngine
    name = FullLookEngine.name
    try:
        if reference is None:
            img = sample_face()
            reference = (img, tracking.detect_once(img))
        cam = sample_face()
        frames = list(driver_frames(cam, 40))
        eng = FullLookEngine(key=key, backend_factory=backend_factory)
        eng.load_reference(*reference)
    except EngineUnavailable as e:
        return EngineTest(name, False, 0.0, str(e)), None
    except Exception as e:
        return EngineTest(name, False, 0.0, f"Could not start: {e}"), None
    last = None
    try:
        p = EngineParams()
        t0 = time.perf_counter()
        first = None
        i = 0
        while time.perf_counter() - t0 < seconds + 10:
            eng.feed_camera(frames[i % len(frames)], None)
            out = eng.render(None, p)
            if eng.stats["frames"] > 0:
                last = out
                if first is None:
                    first = time.perf_counter()
                elif time.perf_counter() - first >= seconds:
                    break
            i += 1
            time.sleep(1 / 30)
        st = eng.stats
        span = (time.perf_counter() - first) if first else 0
        got = st["frames"] / span if span > 0.5 else 0.0
        wait = (first - t0) if first else None
    except EngineUnavailable as e:
        eng.close()
        return EngineTest(name, False, 0.0, str(e)), last
    except Exception as e:
        eng.close()
        return EngineTest(name, False, 0.0, f"Failed during the test: {e}"), last
    eng.close()
    if first is None:
        return EngineTest(name, False, 0.0, "Connected, but no pictures came back."), None
    if got < FULL_PASS_FPS:
        return EngineTest(name, False, got, f"Too slow from here: {got:.0f} pictures/s (needs {FULL_PASS_FPS}). "
                                            "Try a stronger internet connection."), last
    return EngineTest(name, True, got, f"Works: {got:.0f} pictures/s; first picture after {wait:.1f} s."), last


def save_test(settings, result: EngineTest, gpu_name: str = "") -> None:
    tests = saved_tests(settings)
    d = result.to_dict()
    d["gpu"] = gpu_name
    tests[result.engine] = d
    settings.extra = dict(settings.extra or {})
    settings.extra["engine_tests"] = tests


def usable_engines(settings) -> List[str]:
    """Engines that can be used here: installed, and (cloud / Full Look) passed their test."""
    from .engines import ENGINES
    out = []
    for name, cls in ENGINES.items():
        if cls.availability():
            continue                                  # not installed / no key / no code
        if getattr(cls, "needs_test", False):
            t = saved_tests(settings).get(name)
            if not t or not t.get("ok"):
                continue                              # only after the connection test passed
        out.append(name)
    return out


def swap_engine(settings) -> Optional[str]:
    """Full Look when chosen and tested, else the cloud Face Swap when it passed its test, else the
    laptop Face Swap, else None (not set up yet). The laptop wins when its tick box is on."""
    usable = usable_engines(settings)
    if getattr(settings, "look_mode", "swap") == "full" and "full_look" in usable:
        return "full_look"
    if "local_swap" in usable and getattr(settings, "local_swap_test", False):
        return "local_swap"
    if "cloud_swap" in usable:
        return "cloud_swap"
    if "local_swap" in usable:
        return "local_swap"
    return None


# ---------- cloud access code request (a real, working action) ----------
def request_link(contact: str, hw: hardware.HardwareInfo) -> str:
    digits = "".join(ch for ch in (contact or "") if ch.isdigit())
    if digits.startswith("0"):
        digits = "234" + digits[1:]          # Nigerian local format -> international
    text = (f"Hello, I'd like a MirrorCall cloud Face Swap access code.\n"
            f"My computer: {hw.cpu}, {hw.ram_gb:g} GB RAM.")
    return f"https://wa.me/{digits}?text={urllib.parse.quote(text)}"


# ---------- cloud Face Swap: real connection test (same code path as a call) ----------
SWAP_PASS_FPS = 12.0           # face swap sends whole pictures: a little lower is still smooth
SWAP_MAX_DELAY_MS = 900.0


def test_cloud_swap(code=None, seconds: float = 4.0, fps: int = 15, client_factory=None) -> EngineTest:
    """Cloud Face Swap connection test with whole pictures. If High quality is too
    slow on this server, it tries Fast quality and reports the switch (switched_to_fast)."""
    from . import faceswap
    from .engines.cloud_swap import CloudSwapEngine
    opts = faceswap.user_options()

    def run(o):
        return _test_cloud(code, seconds, fps, client_factory, engine_cls=CloudSwapEngine,
                           pass_fps=SWAP_PASS_FPS, max_delay=SWAP_MAX_DELAY_MS, engine_kwargs={"options": o})
    r = run(opts)
    if not r.ok and opts.get("high") and r.fps > 0:          # connected, but too slow at High quality
        r2 = run({**opts, "high": False})
        if r2.ok:
            r2.switched_to_fast = True
            r2.message = "High quality was too slow on this server, so Fast quality is used. " + r2.message
            return r2
    return r


def test_cloud(code=None, seconds: float = 4.0) -> EngineTest:
    return test_cloud_swap(code, seconds)


def _test_cloud(code, seconds: float, fps: int, client_factory, engine_cls, pass_fps: float,
                max_delay: float, engine_kwargs: Optional[dict] = None) -> EngineTest:
    """Connect with the access code, animate the sample face for a few seconds, measure it."""
    from .samples import driver_frames, sample_face
    from . import tracking
    from .engines import EngineParams, EngineUnavailable
    name = engine_cls.name
    try:
        eng = engine_cls(code=code, client_factory=client_factory, **(engine_kwargs or {}))
        img = sample_face()
        ref = tracking.detect_once(img)
        tracker = tracking.FaceTracker()
        frames = list(driver_frames(img, 40))
        lms = [tracker.process(f) for f in frames]
        tracker.close()
        pairs = [(f, l) for f, l in zip(frames, lms) if l is not None]
        eng.load_reference(img, ref)             # connects and uploads the photo
    except EngineUnavailable as e:
        return EngineTest(name, False, 0.0, str(e))
    except Exception as e:
        return EngineTest(name, False, 0.0, f"Could not start: {e}")
    try:
        eng.set_neutral(pairs[0][1])
        p = EngineParams()
        t0 = time.perf_counter()
        i = 0
        while time.perf_counter() - t0 < seconds:
            f, lm = pairs[i % len(pairs)]
            eng.feed_camera(f, lm)
            eng.render(lm, p)
            i += 1
            time.sleep(max(0.0, t0 + i / fps - time.perf_counter()))
        time.sleep(0.5)
        st = eng.stats
        got = st.get("frames", 0) / seconds
        delay = st.get("delay_ms", 0)
        left = st.get("left_h")
    except Exception as e:
        eng.close()
        return EngineTest(name, False, 0.0, f"Failed during the test: {e}")
    eng.close()
    hours = f" {left:g} hours left on your code." if isinstance(left, (int, float)) else ""
    if got < pass_fps:
        return EngineTest(name, False, got, f"Too slow from here: {got:.0f} frames/s (needs {pass_fps:.0f}). "
                                            "Try a stronger internet connection.")
    if delay > max_delay:
        return EngineTest(name, False, got, f"Delay too high: {delay:.0f} ms. Try a stronger internet connection.")
    return EngineTest(name, True, got, f"Works: {got:.0f} frames/s, {delay:.0f} ms delay.{hours}")
