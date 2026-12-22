"""Setting up Full Look: the real connection test, and whether a call can use it.

Full Look is only used in calls after a REAL test passed (same code path as a call).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional


# ---------- a real test of an engine ----------
@dataclass
class EngineTest:
    engine: str
    ok: bool
    fps: float = 0.0
    message: str = ""
    when: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {"engine": self.engine, "ok": self.ok, "fps": round(self.fps, 1),
                "message": self.message, "when": self.when}


def saved_tests(settings) -> Dict[str, dict]:
    return dict((settings.extra or {}).get("engine_tests", {}))


FULL_PASS_FPS = 12
FIRST_PICTURE_WAIT_S = 45      # a platform may take up to 30 s to start (Xmax: "30 seconds to confirm")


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
        while time.perf_counter() - t0 < (seconds + 10 if first else FIRST_PICTURE_WAIT_S):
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


def full_look_problem(settings) -> Optional[str]:
    """Why Full Look can't be used right now (plain words), or None when it is ready."""
    from .engines.full_look import FullLookEngine
    why = FullLookEngine.availability()
    if why:
        return why
    t = saved_tests(settings).get(FullLookEngine.name)
    if not t:
        return "Not tested yet. On the Full Look page, press Save and test."
    if not t.get("ok"):
        return f"The last test did not pass: {t.get('message', '')}"
    return None


def swap_engine(settings) -> Optional[str]:
    """The look a call uses: Full Look once it passed its test, else None (not set up yet)."""
    return "full_look" if "full_look" in usable_engines(settings) else None
