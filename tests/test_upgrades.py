"""Upgrades: which look is used, the request link, and the safety net during a call."""
import time
import urllib.parse

import pytest

from mirrorcall import hardware, upgrades
from mirrorcall.config import Settings
from mirrorcall.engines import ENGINES
from mirrorcall.engines.cloud_swap import CloudSwapEngine
from mirrorcall.engines.full_look import FullLookEngine
from mirrorcall.engines.local_swap import LocalSwapEngine
from test_pipeline_ui import FakeCamera, TintSwap


def hw(ram=16.0, gpus=()):
    return hardware.HardwareInfo(os="Windows 11", cpu="Test CPU", cores=4, threads=8, ram_gb=ram, gpus=list(gpus))


@pytest.fixture
def all_installed(monkeypatch):
    """Pretend the laptop files, a cloud code and a Full Look key are all present."""
    for cls in (CloudSwapEngine, LocalSwapEngine, FullLookEngine):
        monkeypatch.setattr(cls, "availability", classmethod(lambda c: None))


def test_only_face_swap_and_full_look_exist():
    assert set(ENGINES) == {"cloud_swap", "local_swap", "full_look"}


def test_nothing_set_up_means_no_look(monkeypatch):
    for k in ("FAL_API_KEY", "DECART_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    s = Settings()
    assert upgrades.usable_engines(s) == []
    assert upgrades.swap_engine(s) is None


def test_look_choice(all_installed):
    s = Settings()
    assert upgrades.usable_engines(s) == ["local_swap"]           # cloud and Full Look need a passed test
    assert upgrades.swap_engine(s) == "local_swap"
    upgrades.save_test(s, upgrades.EngineTest("cloud_swap", True, 20, "ok"))
    assert upgrades.swap_engine(s) == "cloud_swap"                 # smooth cloud wins over the slow laptop
    s.local_swap_test = True
    assert upgrades.swap_engine(s) == "local_swap"                 # unless the laptop test is ticked
    s.local_swap_test = False
    s.look_mode = "full"
    assert upgrades.swap_engine(s) == "cloud_swap"                 # Full Look not tested yet
    upgrades.save_test(s, upgrades.EngineTest("full_look", False, 3, "Too slow"))
    assert upgrades.swap_engine(s) == "cloud_swap"                 # failed test
    upgrades.save_test(s, upgrades.EngineTest("full_look", True, 25, "ok"))
    assert upgrades.swap_engine(s) == "full_look"
    s.look_mode = "swap"
    assert upgrades.swap_engine(s) == "cloud_swap"


def test_request_link():
    url = upgrades.request_link("0814 468 8722", hw(16, ["Intel UHD"]))
    assert url.startswith("https://wa.me/2348144688722?text=")
    text = urllib.parse.unquote(url)
    assert "cloud Face Swap access code" in text and "Test CPU" in text


# ---------- safety net during a call: the real face is never shown ----------
def _pipe(face, engine):
    from mirrorcall.pipeline import Pipeline, PipelineConfig
    img, lm = face
    cfg = PipelineConfig(fps=20, virtual_camera=False)
    return Pipeline(cfg, img, lm, engine_name=engine, source_factory=lambda: FakeCamera(img))


class Crashy(TintSwap):
    """Works, then fails after some frames (like a dropped connection). A new one works again."""
    name = "crashy"
    made = 0

    def __init__(self):
        super().__init__()
        Crashy.made += 1
        self.n = 0
        self.fail_after = 25 if Crashy.made == 1 else None

    def load_reference(self, rgb, lm):
        if Crashy.made > 1:
            time.sleep(1.5)              # reconnecting takes a moment (a real server takes seconds)
    def render(self, lm, params):
        self.n += 1
        if self.fail_after is not None and self.n > self.fail_after:
            raise RuntimeError("connection lost")
        return super().render(lm, params)


def test_look_drops_mid_call_then_comes_back(face, monkeypatch):
    Crashy.made = 0
    monkeypatch.setitem(ENGINES, "crashy", Crashy)
    p = _pipe(face, "crashy")
    p.start()
    seen_hold = False
    dimmed = False
    for _ in range(200):
        time.sleep(0.05)
        if p.stats.engine == "hold":
            seen_hold = True
            out, cam, _ = p.latest()
            assert out is not None and cam is not None
            # the first held pictures can still be the last swapped ones on their way out (sync delay);
            # what matters is that the dimmed hold picture shows while the look reconnects
            dimmed = dimmed or out.mean() < cam.mean()
        if seen_hold and p.stats.engine == "crashy":
            break
    s = p.stats
    p.stop()
    assert seen_hold, "the failure must be caught"
    assert dimmed, "hold shows the dimmed last picture, not the camera"
    assert s.error is None, s.error
    assert s.engine == "crashy" and "is back" in (s.notice or ""), s.notice
    assert Crashy.made == 2


def test_look_that_cannot_start_holds(face, monkeypatch):
    class Broken(TintSwap):
        name = "broken"

        def load_reference(self, rgb, lm):
            raise RuntimeError("server not reachable")
    monkeypatch.setitem(ENGINES, "broken", Broken)
    p = _pipe(face, "broken")
    p.start()
    time.sleep(2.0)
    s = p.stats
    out, cam, _ = p.latest()
    p.stop()
    assert s.error is None and s.engine == "hold" and "could not connect" in (s.notice or "")
    assert out is not None and out.mean() < 60
