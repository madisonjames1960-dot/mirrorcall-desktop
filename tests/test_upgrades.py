"""Upgrades: hardware detection, Pro readiness, real engine test, engine choice, safety net, page."""
import time
import types

import numpy as np
import pytest

from mirrorcall import hardware, upgrades
from mirrorcall.config import Settings
from mirrorcall.engines import ENGINES
from mirrorcall.engines.lite_warp import LiteWarpEngine


def hw(ram=16.0, gpus=()):
    return hardware.HardwareInfo(os="Windows 11", cpu="Test CPU", cores=4, threads=8, ram_gb=ram, gpus=list(gpus))


def fake_run(stdout="", code=0, boom=False):
    def run(*a, **k):
        if boom:
            raise FileNotFoundError("nvidia-smi")
        return types.SimpleNamespace(returncode=code, stdout=stdout)
    return run


# ---------- detection ----------
def test_nvidia_detection_parsing():
    g = upgrades.nvidia_gpus(fake_run("NVIDIA GeForce RTX 3060 Laptop GPU, 6144, 560.94\n"))
    assert g[0].name == "NVIDIA GeForce RTX 3060 Laptop GPU" and g[0].vram_gb == 6.0 and g[0].driver == "560.94"
    assert upgrades.nvidia_gpus(fake_run(boom=True)) == []          # no NVIDIA driver at all
    assert upgrades.nvidia_gpus(fake_run("junk", code=9)) == []
    assert upgrades.nvidia_gpus(fake_run("bad line\nX, notanumber\n")) == []


@pytest.mark.parametrize("ram,gpus,named,level,phrase", [
    (16, [], ["Intel(R) Iris(R) Xe Graphics"], "no", "no NVIDIA"),
    (16, [], ["NVIDIA GeForce GTX 1650"], "no", "driver"),
    (16, [upgrades.Gpu("GTX 1650", 4.0)], [], "no", "can't run Pro smoothly"),
    (8, [upgrades.Gpu("RTX 3060", 12.0)], [], "no", "can't run Pro smoothly"),
    (16, [upgrades.Gpu("RTX 3050", 6.0)], [], "ready", "able to run Pro"),
    (32, [upgrades.Gpu("RTX 4070", 8.0)], [], "ready", "able to run Pro"),
])
def test_pro_readiness(ram, gpus, named, level, phrase):
    c = upgrades.check_pro(hw(ram, named), gpus)
    assert c.level == level and phrase in c.summary
    if level == "no":
        assert c.reasons or "NVIDIA" in c.summary, "customers must be told why"


# ---------- real speed test ----------
def test_engine_test_runs_for_real():
    r = upgrades.test_engine("lite", frames=20)
    assert r.fps > 0 and r.message
    bad = upgrades.test_engine("liveportrait", frames=5)     # not installed in this version
    assert not bad.ok and bad.fps == 0


class FakePro(LiteWarpEngine):
    """Stands in for a GPU engine in tests (uses the Lite engine underneath)."""
    name = "liveportrait"
    title = "Pro (test)"
    needs_gpu = True
    rank = 10
    fail_after = None
    frames = 0

    def __init__(self, quality="medium"):
        super().__init__(quality)

    @classmethod
    def availability(cls):
        return None

    def render(self, lm, params):
        FakePro.frames += 1
        if FakePro.fail_after is not None and FakePro.frames > FakePro.fail_after:
            raise RuntimeError("GPU out of memory")
        return super().render(lm, params)


@pytest.fixture
def pro_installed(monkeypatch):
    monkeypatch.setitem(ENGINES, "liveportrait", FakePro)
    FakePro.fail_after, FakePro.frames = None, 0
    yield FakePro


def test_pro_only_used_after_passing_test_on_this_gpu(pro_installed):
    s = Settings()
    assert upgrades.usable_engines(s, "RTX 3060") == ["lite"]          # installed but not tested
    assert upgrades.best_engine(s, "RTX 3060") == "lite"
    upgrades.save_test(s, upgrades.EngineTest("liveportrait", False, 12, "Too slow"), "RTX 3060")
    assert upgrades.best_engine(s, "RTX 3060") == "lite"                # failed test
    upgrades.save_test(s, upgrades.EngineTest("liveportrait", True, 30, "ok"), "RTX 3060")
    assert upgrades.best_engine(s, "RTX 3060") == "liveportrait"        # passed here -> used
    assert upgrades.best_engine(s, "RTX 2050") == "lite"                # different card -> test again
    s.engine_mode, s.engine = "manual", "lite"
    assert upgrades.best_engine(s, "RTX 3060") == "lite"                # customer's own choice wins


def test_unfinished_engine_hidden():
    s = Settings()
    assert "liveportrait" not in upgrades.usable_engines(s, "")         # real Pro not in this version


def test_request_link():
    pro = upgrades.check_pro(hw(16, ["Intel UHD"]), [])
    url = upgrades.request_link("0814 468 8722", "cloud", hw(16, ["Intel UHD"]), pro)
    assert url.startswith("https://wa.me/2348144688722?text=")
    assert "Cloud" in url and "Intel" in url


# ---------- safety net during a call ----------
def _pipe(face, engine):
    from mirrorcall.pipeline import Pipeline, PipelineConfig
    from test_pipeline_ui import FakeCamera
    img, lm = face
    cfg = PipelineConfig(fps=20, virtual_camera=False, quality="medium")
    return Pipeline(cfg, img, lm, engine_name=engine, source_factory=lambda: FakeCamera(img))


def test_engine_crash_mid_call_switches_to_standard(face, pro_installed):
    FakePro.fail_after = 25
    p = _pipe(face, "liveportrait")
    p.start()
    time.sleep(1.2)
    assert p.stats.engine == "liveportrait"
    time.sleep(2.5)
    s = p.stats
    out, _, _ = p.latest()
    p.stop()
    assert s.error is None, s.error
    assert s.engine == "lite" and "switched to Standard" in (s.notice or "")
    assert out is not None and s.fps > 10, "the call keeps running"


def test_engine_that_cannot_start_uses_standard(face, monkeypatch):
    class Broken(FakePro):
        def load_reference(self, rgb, lm):
            raise RuntimeError("CUDA driver too old")
    monkeypatch.setitem(ENGINES, "liveportrait", Broken)
    p = _pipe(face, "liveportrait")
    p.start()
    time.sleep(2.0)
    s = p.stats
    p.stop()
    assert s.error is None and s.engine == "lite" and "could not start" in s.notice
    assert s.fps > 10


# ---------- the Upgrades page ----------
def _page(monkeypatch, gpus, ram=16.0, named=(), show_pro=True):
    from PySide6.QtWidgets import QApplication
    from mirrorcall.ui.state import AppState
    from mirrorcall.ui.upgradespage import UpgradesPage
    QApplication.instance() or QApplication([])
    st = AppState()
    st.hw = hw(ram, named)
    monkeypatch.setattr(upgrades, "nvidia_gpus", lambda *a, **k: list(gpus))
    st._gpus = list(gpus)
    st.settings.show_pro_upgrade = show_pro
    page = UpgradesPage(st, lambda: None)
    opened = []
    page.open_url = opened.append
    return st, page, opened


def test_page_default_only_cloud_face_and_full_body(monkeypatch):
    """Customers only choose between Cloud Face and Cloud Full Body."""
    import urllib.parse
    for gpus in ([], [upgrades.Gpu("NVIDIA GeForce RTX 4060", 8.0)]):
        st, page, opened = _page(monkeypatch, gpus, named=["Intel(R) UHD Graphics"], show_pro=False)
        page.show()
        assert not page.groups["pro"].isVisible() and not page.groups["hw"].isVisible()
        face_btn, body_btn = page.cloud["cloud_face"][1], page.cloud["cloud_body"][1]
        assert face_btn.isVisible() and body_btn.isVisible()
        face_btn.click(); body_btn.click()
        assert all(u.startswith("https://wa.me/2348144688722?text=") for u in opened)
        texts = [urllib.parse.unquote(u) for u in opened]
        assert "Cloud Face upgrade" in texts[0] and "Cloud Full Body upgrade" in texts[1]
        assert "never starts or charges" in page.cloud["cloud_body"][0].text()
        page.close()


def test_page_simple_laptop_pro_hidden_when_switched_on(monkeypatch):
    st, page, opened = _page(monkeypatch, [], named=["Intel(R) UHD Graphics"])
    assert not page.pro_btn.isEnabled() and page.pro_btn.isHidden() and "can't run Pro" in page.pro_lbl.text()


def test_page_gpu_laptop_offers_pro_install(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRRORCALL_PRO_PACK", str(tmp_path / "pack"))
    st, page, opened = _page(monkeypatch, [upgrades.Gpu("NVIDIA GeForce RTX 4060", 8.0)])
    assert page.pro_btn.isEnabled() and page.pro_btn.text() == "Install Pro Pack"
    assert "can run Pro" in page.pro_lbl.text() and "3 GB" in page.pro_lbl.text()

    class Proc:                                   # the install window, finishing with an error
        returncode = None
        def poll(self): return self.returncode
    started = []
    proc = Proc()
    page.run_process = lambda cmd: started.append(cmd) or proc
    page.pro_btn.click()
    assert "install_pro_pack.ps1" in " ".join(started[0]) and str(tmp_path / "pack") in started[0]
    assert page.pro_btn.text() == "Installing…" and not page.pro_btn.isEnabled()
    page._poll_install()                          # still running: nothing changes
    assert page.pro_btn.text() == "Installing…"
    proc.returncode = 1
    page._poll_install()
    assert page.pro_btn.text() == "Install Pro Pack" and "did not finish" in page.pro_lbl.text()


def test_page_tests_installed_pro_then_switches_it_on(monkeypatch, pro_installed):
    from PySide6.QtWidgets import QApplication
    monkeypatch.setattr(upgrades, "PASS_FPS", 1.0)      # the fake engine is CPU-only in tests
    st, page, _ = _page(monkeypatch, [upgrades.Gpu("NVIDIA GeForce RTX 4060", 8.0)])
    assert page.pro_btn.text() == "Test Pro on this computer"
    assert st.chosen_engine() == "lite"
    page.pro_btn.click()
    app = QApplication.instance()
    for _ in range(300):
        app.processEvents()
        if page._testing is None:
            break
        time.sleep(0.05)
    assert "runs smoothly here" in page.pro_lbl.text(), page.pro_lbl.text()
    assert st.chosen_engine() == "liveportrait"


def test_page_failed_pro_test_points_to_cloud(monkeypatch, pro_installed):
    from PySide6.QtWidgets import QApplication
    monkeypatch.setattr(upgrades, "PASS_FPS", 10_000.0)  # impossible -> fails like a weak GPU
    st, page, _ = _page(monkeypatch, [upgrades.Gpu("NVIDIA GeForce MX550", 6.0)])
    page.pro_btn.click()
    app = QApplication.instance()
    for _ in range(300):
        app.processEvents()
        if page._testing is None:
            break
        time.sleep(0.05)
    assert "did not pass" in page.pro_lbl.text() and "Cloud" in page.pro_lbl.text()
    assert st.chosen_engine() == "lite"


def test_page_pro_install_success_runs_the_test(monkeypatch, pro_installed):
    monkeypatch.setattr(upgrades, "PASS_FPS", 1.0)
    st, page, opened = _page(monkeypatch, [upgrades.Gpu("NVIDIA GeForce RTX 4060", 8.0)])

    class Done:
        returncode = 0
        def poll(self): return 0
    page._installer = Done()
    page._poll_install()
    assert page._testing == "liveportrait"         # installed -> proven here before it is used


def test_show_pro_switch(monkeypatch):
    st, page, opened = _page(monkeypatch, [], show_pro=False)
    page.show()
    assert not page.groups["pro"].isVisible()
    page.show_pro_chk.setChecked(True)
    assert st.settings.show_pro_upgrade and page.groups["pro"].isVisible()
    page.close()
