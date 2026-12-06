"""Pro (local GPU) engine: the private face server is a real separate process here.

These tests use the stub renderer (no GPU, no model files). The same path with real LivePortrait
runs in the Windows build (Pro Pack installed in CPU mode) - see build-windows.yml.
"""
import json
import sys
import time
from pathlib import Path

import pytest

from mirrorcall import pro_pack, upgrades
from mirrorcall.engines import ENGINES, EngineParams, EngineUnavailable, create

ROOT = Path(__file__).resolve().parents[1]


def _make_pack(root: Path, **extra) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    m = {"version": pro_pack.PACK_VERSION, "python": sys.executable, "app_dir": str(ROOT),
         "env": {"CLOUDFACE_RENDERER": "stub"}}
    m.update(extra)
    (root / "pack.json").write_text(json.dumps(m))
    return root


@pytest.fixture
def pack(tmp_path, monkeypatch):
    root = _make_pack(tmp_path / "pro_pack")
    monkeypatch.setenv("MIRRORCALL_PRO_PACK", str(root))
    monkeypatch.setenv("MIRRORCALL_PRO_ALLOW_CPU", "1")
    srv = pro_pack.ProServer(root)
    monkeypatch.setattr(pro_pack, "_server", srv)
    yield root
    srv.stop()


def test_missing_or_damaged_pack_is_explained(tmp_path, monkeypatch):
    monkeypatch.setenv("MIRRORCALL_PRO_PACK", str(tmp_path / "none"))
    assert "not installed" in pro_pack.problem()
    assert "not installed" in ENGINES["liveportrait"].availability()
    with pytest.raises(EngineUnavailable):
        create("liveportrait")
    root = _make_pack(tmp_path / "p1", python=str(tmp_path / "nope.exe"))
    assert "Python is missing" in pro_pack.problem(root)
    root = _make_pack(tmp_path / "p2", app_dir=str(tmp_path))
    assert "face server is missing" in pro_pack.problem(root)
    root = _make_pack(tmp_path / "p3", liveportrait_dir=str(tmp_path))
    assert "model files are missing" in pro_pack.problem(root)
    root = _make_pack(tmp_path / "p4", version=99)
    assert "another MirrorCall version" in pro_pack.problem(root)


def test_no_nvidia_card_means_no_pro(pack, monkeypatch):
    monkeypatch.delenv("MIRRORCALL_PRO_ALLOW_CPU")
    monkeypatch.setattr(upgrades, "nvidia_gpus", lambda *a, **k: [])
    assert "NVIDIA" in ENGINES["liveportrait"].availability()
    monkeypatch.setattr(upgrades, "nvidia_gpus", lambda *a, **k: [upgrades.Gpu("RTX 3060", 12.0)])
    assert ENGINES["liveportrait"].availability() is None


def test_pro_engine_runs_through_private_server(pack, face):
    img, lm = face
    eng = create("liveportrait")
    srv = pro_pack.server()
    assert srv.running and srv.url.startswith("http://127.0.0.1:")
    eng.load_reference(img, lm)
    eng.set_neutral(lm)
    for _ in range(30):
        eng.feed_camera(img, lm)
        out = eng.render(lm, EngineParams())
        time.sleep(0.03)
    st = eng.stats
    eng.close()
    assert st["frames"] > 10, st
    assert "left_h" not in st                     # no hours on your own computer
    assert out.shape == eng._ref.shape


def test_server_that_crashes_while_starting_gives_clear_error(tmp_path, monkeypatch):
    root = _make_pack(tmp_path / "bad", env={"CLOUDFACE_RENDERER": "stub", "CLOUDFACE_SECRET": ""})
    (root / "app").mkdir()
    # point the server at a module that doesn't exist -> it exits at once
    m = json.loads((root / "pack.json").read_text())
    m["app_dir"] = str(root / "app")
    (root / "app" / "cloudface").mkdir()
    (root / "app" / "cloudface" / "server.py").write_text("raise SystemExit('ImportError: torch is broken')\n")
    (root / "app" / "cloudface" / "__init__.py").write_text("")
    (root / "pack.json").write_text(json.dumps(m))
    srv = pro_pack.ProServer(root)
    with pytest.raises(RuntimeError, match="stopped while starting"):
        srv.ensure(wait_s=20)


def test_speed_test_and_switch_on(pack, monkeypatch):
    r = upgrades.test_engine("liveportrait", frames=20)
    assert r.ok or "Too slow" in r.message, r.message      # the stub is fast; real GPUs are measured here


def test_pro_fails_mid_call_switches_to_standard(pack, face):
    from mirrorcall.pipeline import Pipeline, PipelineConfig
    from test_pipeline_ui import FakeCamera
    img, lm = face
    p = Pipeline(PipelineConfig(fps=20, virtual_camera=False, quality="medium"), img, lm,
                 engine_name="liveportrait", source_factory=lambda: FakeCamera(img))
    p.start()
    for _ in range(100):
        if p.stats.status.startswith("Running") and p.stats.engine == "liveportrait":
            break
        time.sleep(0.1)
    time.sleep(2.0)
    assert p.stats.engine == "liveportrait", p.stats.notice
    pro_pack.server().stop()                       # the GPU engine crashes
    time.sleep(6)
    st = p.stats
    out, _, _ = p.latest()
    p.stop()
    assert st.engine == "lite" and "switched to Standard" in st.notice
    assert out is not None and st.fps > 10         # the call kept going
