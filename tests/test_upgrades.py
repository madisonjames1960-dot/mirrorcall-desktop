"""Upgrades: which look is used, the request link, and the safety net during a call."""
import time

import pytest

from mirrorcall import upgrades
from mirrorcall.config import Settings
from mirrorcall.engines import ENGINES
from mirrorcall.engines.full_look import FullLookEngine
from test_pipeline_ui import FakeCamera, TintSwap


@pytest.fixture
def key_present(monkeypatch):
    """Pretend a Full Look key (and a browser) are present."""
    monkeypatch.setattr(FullLookEngine, "availability", classmethod(lambda c: None))


def test_only_full_look_exists():
    assert set(ENGINES) == {"full_look"}


def test_nothing_set_up_means_no_look(monkeypatch):
    monkeypatch.setattr(FullLookEngine, "availability", classmethod(lambda c: "Add your API key."))
    s = Settings()
    s.extra = {}
    assert upgrades.usable_engines(s) == [] and upgrades.swap_engine(s) is None


def test_full_look_only_after_a_passed_test(key_present):
    s = Settings()
    s.extra = {}
    assert upgrades.swap_engine(s) is None                         # key, but not tested yet
    upgrades.save_test(s, upgrades.EngineTest("full_look", False, 3, "too slow"))
    assert upgrades.swap_engine(s) is None                         # failed test
    upgrades.save_test(s, upgrades.EngineTest("full_look", True, 25, "ok"))
    assert upgrades.swap_engine(s) == "full_look"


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
