"""Engine upgrades: Standard (any laptop), Pro (this computer's NVIDIA GPU), Cloud (rented GPU).

Rules that keep MirrorCall a finished product, never a half one:
- Customers only see engines that are installed AND work here.
- "Can this laptop run Pro?" is decided in two steps: a hardware check (NVIDIA card and
  enough graphics memory), then a REAL speed test of the engine on this computer.
  Pro is only used after that test passes.
- If this laptop can't run Pro smoothly, the Cloud option is offered instead.
- Requests go to the seller (WhatsApp) - a real, working action, not a dead button.
"""
from __future__ import annotations

import subprocess
import sys
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from . import hardware

PRO_MIN_VRAM_GB = 6.0          # below this a photo-real GPU engine can't run smoothly
PRO_GOOD_VRAM_GB = 8.0
PRO_MIN_RAM_GB = 12.0
PASS_FPS = 24.0                # an engine must sustain this on THIS computer to be used
TEST_FRAMES = 60


# ---------- what graphics card is in this computer ----------
@dataclass
class Gpu:
    name: str
    vram_gb: float
    driver: str = ""


def nvidia_gpus(run: Callable = subprocess.run) -> List[Gpu]:
    """Ask the NVIDIA driver directly (works on Windows and Linux when the driver is installed)."""
    try:
        out = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                  capture_output=True, text=True, timeout=8,
                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0)
    except Exception:
        return []
    if getattr(out, "returncode", 1) != 0:
        return []
    gpus = []
    for line in (out.stdout or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0]:
            try:
                gpus.append(Gpu(parts[0], round(float(parts[1]) / 1024, 1), parts[2] if len(parts) > 2 else ""))
            except ValueError:
                continue
    return gpus


# ---------- can this computer run Pro? ----------
@dataclass
class ProCheck:
    level: str                    # "ready" (hardware fine), "no" (can't run it smoothly)
    summary: str                  # one plain sentence for customers
    reasons: List[str] = field(default_factory=list)
    gpu: Optional[Gpu] = None

    @property
    def hardware_ok(self) -> bool:
        return self.level == "ready"


def check_pro(hw: hardware.HardwareInfo, gpus: List[Gpu]) -> ProCheck:
    if not gpus:
        named = [g for g in hw.gpus if "NVIDIA" in g.upper()]
        if named:
            return ProCheck("no", "An NVIDIA card was found, but its driver is not working.",
                            ["Install the latest NVIDIA driver, then click Check again."])
        return ProCheck("no", "This computer has no NVIDIA graphics card, so Pro can't run on it.")
    best = max(gpus, key=lambda g: g.vram_gb)
    reasons = []
    if best.vram_gb < PRO_MIN_VRAM_GB:
        reasons.append(f"Graphics memory is {best.vram_gb:g} GB; Pro needs at least {PRO_MIN_VRAM_GB:g} GB.")
    if hw.ram_gb < PRO_MIN_RAM_GB:
        reasons.append(f"Computer memory (RAM) is {hw.ram_gb:g} GB; Pro needs at least {PRO_MIN_RAM_GB:g} GB.")
    if reasons:
        return ProCheck("no", "This computer can't run Pro smoothly.", reasons, best)
    note = [] if best.vram_gb >= PRO_GOOD_VRAM_GB else [f"{best.vram_gb:g} GB graphics memory is enough, 8 GB+ is best."]
    return ProCheck("ready", f"This computer looks able to run Pro ({best.name}, {best.vram_gb:g} GB).", note, best)


# ---------- real speed test of an engine on this computer ----------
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


def test_engine(name: str, quality: str = "medium", frames: int = TEST_FRAMES,
                make: Optional[Callable] = None) -> EngineTest:
    """Run the engine on the bundled sample face with head motion and measure real speed."""
    from .benchmark import driver_frames, sample_face
    from . import tracking
    from .engines import EngineParams, EngineUnavailable, create
    try:
        eng = (make or create)(name, quality)
    except EngineUnavailable as e:
        return EngineTest(name, False, 0.0, str(e))
    except Exception as e:
        return EngineTest(name, False, 0.0, f"Could not start: {e}")
    try:
        img = sample_face()
        ref = tracking.detect_once(img)
        tracker = tracking.FaceTracker()
        lms = [tracker.process(f) for f in driver_frames(img, frames)]
        tracker.close()
        lms = [l for l in lms if l is not None]
        eng.load_reference(img, ref)
        eng.set_neutral(lms[0])
        p = EngineParams()
        for lm in lms[:5]:                 # warm-up (GPU engines compile on first frames)
            eng.render(lm, p)
        t = time.perf_counter()
        bad = 0
        for lm in lms:
            out = eng.render(lm, p)
            if out is None or not isinstance(out, np.ndarray) or out.ndim != 3 or not np.isfinite(out).all():
                bad += 1
        fps = len(lms) / max(time.perf_counter() - t, 1e-6)
    except Exception as e:
        return EngineTest(name, False, 0.0, f"Failed during the test: {e}")
    if bad:
        return EngineTest(name, False, fps, f"{bad} broken frames.")
    if fps < PASS_FPS:
        return EngineTest(name, False, fps, f"Too slow here: {fps:.0f} frames/s (needs {PASS_FPS:.0f}).")
    return EngineTest(name, True, fps, f"Works smoothly: {fps:.0f} frames/s.")


# ---------- which engine to use ----------
def saved_tests(settings) -> Dict[str, dict]:
    return dict((settings.extra or {}).get("engine_tests", {}))


FULL_PASS_FPS = 12


def test_full_look(key: Optional[str] = None, seconds: float = 6.0, backend_factory=None,
                   reference=None) -> tuple:
    """Connect to Decart with the photo, send a few seconds of the sample video, measure it.
    Returns (EngineTest, last picture or None) - the picture shows the person what Full Look made."""
    from .benchmark import driver_frames, sample_face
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
        return EngineTest(name, False, 0.0, "Decart connected but sent no pictures back."), None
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


def usable_engines(settings, current_gpu: str = "") -> List[str]:
    """Engines a customer may use on this computer: installed + passed the test on this GPU."""
    from .engines import ENGINES
    out = []
    for name, cls in ENGINES.items():
        if cls.availability():
            continue                                  # not installed / not built
        t = saved_tests(settings).get(name)
        if getattr(cls, "needs_gpu", False):
            if not t or not t.get("ok") or t.get("gpu", "") != current_gpu:
                continue                              # never used until a real test passes here
        elif getattr(cls, "needs_test", False):
            if not t or not t.get("ok"):
                continue                              # cloud: only after the connection test passed
        out.append(name)
    return out


def swap_engine(settings, current_gpu: str = "") -> Optional[str]:
    """Face Swap only: the cloud Face Swap when it passed its test, else the laptop Face Swap,
    else None (not set up yet). The laptop wins when its tick box is on."""
    usable = usable_engines(settings, current_gpu)
    if getattr(settings, "look_mode", "swap") == "full" and "full_look" in usable:
        return "full_look"
    if "local_swap" in usable and getattr(settings, "local_swap_test", False):
        return "local_swap"
    if "cloud_swap" in usable:
        return "cloud_swap"
    if "local_swap" in usable:
        return "local_swap"
    return None


def best_engine(settings, current_gpu: str = "") -> str:
    """Auto mode: the best engine that is proven to work here, else Standard."""
    from .engines import ENGINES
    usable = usable_engines(settings, current_gpu)
    # the customer picks the cloud mode; the other cloud engine is not used
    skip = {"face": "cloud_swap", "swap": "cloud_face"}.get(getattr(settings, "cloud_mode", "face"), "cloud_swap")
    usable = [n for n in usable if n != skip]
    # the free laptop test is only used when switched on (it is slow), and then it wins
    if "local_swap" in usable:
        if getattr(settings, "local_swap_test", False):
            return "local_swap"
        usable.remove("local_swap")
    if getattr(settings, "engine_mode", "auto") == "manual" and settings.engine in usable:
        return settings.engine
    ranked = sorted(usable, key=lambda n: getattr(ENGINES[n], "rank", 0), reverse=True)
    return ranked[0] if ranked else "lite"


# ---------- upgrade requests (a real, working action) ----------
def request_link(contact: str, kind: str, hw: hardware.HardwareInfo, pro: ProCheck) -> str:
    digits = "".join(ch for ch in (contact or "") if ch.isdigit())
    if digits.startswith("0"):
        digits = "234" + digits[1:]          # Nigerian local format -> international
    what = {"pro": "Pro (my computer)", "cloud_face": "Cloud Face", "cloud_body": "Cloud Full Body"}.get(kind, "Cloud")
    gpu = f"{pro.gpu.name} {pro.gpu.vram_gb:g} GB" if pro.gpu else hw.gpu_text
    text = (f"Hello, I'd like the MirrorCall {what} upgrade.\n"
            f"My computer: {hw.cpu}, {hw.ram_gb:g} GB RAM, graphics: {gpu}.\n"
            f"Check result: {pro.summary}")
    return f"https://wa.me/{digits}?text={urllib.parse.quote(text)}"


# ---------- Cloud Face: real connection test (same code path as a call) ----------
CLOUD_PASS_FPS = 15.0          # frames/s that must come back from the cloud
CLOUD_MAX_DELAY_MS = 700.0     # above this, talking feels out of sync


SWAP_PASS_FPS = 12.0           # face swap sends whole pictures: a little lower is still smooth
SWAP_MAX_DELAY_MS = 900.0


def test_cloud_swap(code=None, seconds: float = 4.0, fps: int = 15, client_factory=None) -> EngineTest:
    """Face Swap connection test: same as Cloud Face, with whole pictures. If High quality is too
    slow on this server, it tries Fast quality and reports the switch (switched_to_fast)."""
    from . import faceswap
    from .engines.cloud_swap import CloudSwapEngine
    opts = faceswap.user_options()

    def run(o):
        return test_cloud_face(code, seconds, fps, client_factory, engine_cls=CloudSwapEngine,
                               pass_fps=SWAP_PASS_FPS, max_delay=SWAP_MAX_DELAY_MS, engine_kwargs={"options": o})
    r = run(opts)
    if not r.ok and opts.get("high") and r.fps > 0:          # connected, but too slow at High quality
        r2 = run({**opts, "high": False})
        if r2.ok:
            r2.switched_to_fast = True
            r2.message = "High quality was too slow on this server, so Fast quality is used. " + r2.message
            return r2
    return r


def test_cloud(mode: str, code=None, seconds: float = 4.0) -> EngineTest:
    return test_cloud_swap(code, seconds) if mode == "swap" else test_cloud_face(code, seconds)


def test_cloud_face(code=None, seconds: float = 4.0, fps: int = 20, client_factory=None,
                    engine_cls=None, pass_fps: float = None, max_delay: float = None,
                    engine_kwargs: Optional[dict] = None) -> EngineTest:
    """Connect with the access code, animate the sample face for a few seconds, measure it."""
    from .benchmark import driver_frames, sample_face
    from . import tracking
    from .engines import EngineParams, EngineUnavailable
    from .engines.cloud_face import CloudFaceEngine
    engine_cls = engine_cls or CloudFaceEngine
    pass_fps = CLOUD_PASS_FPS if pass_fps is None else pass_fps
    max_delay = CLOUD_MAX_DELAY_MS if max_delay is None else max_delay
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
