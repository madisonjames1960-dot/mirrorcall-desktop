"""Tests for sync, compositor/disclosure, storage, profiles, settings, audio processing, live check."""
import json
import time
import zipfile

import numpy as np
import pytest

from mirrorcall.audio import VoiceConverter, VoiceProcessor, AudioRouter
from mirrorcall.compositor import Compositor
from mirrorcall.config import Settings
from mirrorcall.liveness import LiveCheck
from mirrorcall.profiles import ConsentRecord, ProfileManager, check_photo
from mirrorcall.secure_store import SecureStore
from mirrorcall.sync import DelayBuffer, SyncClock
from mirrorcall.tracking import FaceMetrics


# ---- sync ----
def test_delay_buffer_returns_frame_matching_audio_time():
    b = DelayBuffer()
    for i in range(10):
        b.push(i * 0.1, i)
    assert b.pop(now=1.0, delay_s=0.35) == 6     # newest captured at or before 0.65 s
    assert b.pop(now=1.0, delay_s=0.35) == 6     # holds last frame when nothing new


def test_delay_buffer_is_bounded():
    b = DelayBuffer(max_items=5)
    for i in range(100):
        b.push(i, i)
    assert len(b) == 5


def test_sync_clock_holds_video_only_when_audio_is_slower():
    c = SyncClock()
    c.observe_video(0.0, 0.05)          # video 50 ms
    c.set_audio_latency(0.12)           # audio 120 ms
    assert abs(c.pop_delay_s - 0.12) < 1e-9
    assert abs(c.video_hold_s - 0.07) < 1e-6
    c.set_audio_latency(0.02)
    assert c.video_hold_s == 0.0
    assert abs(c.end_to_end_ms - 50) < 1e-6


# ---- disclosure ----
def test_compositor_size_and_label(face):
    img = face[0]
    c = Compositor((1280, 720))
    with_label = c.compose(img, label=True)
    without = c.compose(img, label=False)
    assert with_label.shape == (720, 1280, 3)
    assert np.abs(with_label.astype(int) - without.astype(int)).sum() > 1000  # label really drawn


# ---- secure storage + profiles ----
def test_secure_store_encrypts(tmp_path):
    s = SecureStore()
    f = tmp_path / "x.enc"
    s.write(f, b"secret face data")
    assert b"secret" not in f.read_bytes()
    assert s.read(f) == b"secret face data"


def _consent(ok=True):
    return ConsentRecord("Test Person", "I agree", time.time(), ok, "test")


def test_profile_needs_consent(tmp_path, face):
    pm = ProfileManager(root=tmp_path)
    with pytest.raises(PermissionError):
        pm.create("x", face[0], face[1], _consent(False))


def test_profile_roundtrip_export_delete(tmp_path, face):
    pm = ProfileManager(root=tmp_path)
    pid = pm.create("Me", face[0], face[1], _consent())
    assert [p.id for p in pm.list()] == [pid]
    rgb, lm, meta = pm.load(pid)
    assert rgb.shape == face[0].shape and np.allclose(lm, face[1], atol=1e-3)
    assert meta["consent"]["live_check_passed"] is True
    z = pm.export(pid, tmp_path / "out.zip")
    assert set(zipfile.ZipFile(z).namelist()) == {"photo.png", "profile.json", "landmarks.npy"}
    pm.delete(pid)
    assert pm.list() == [] and not (tmp_path / pid).exists()


def test_profile_rejects_bad_id(tmp_path):
    with pytest.raises(ValueError):
        ProfileManager(root=tmp_path).load("../../etc")


def test_photo_check(face):
    assert check_photo(face[0]).ok
    blank = np.full((600, 600, 3), 128, np.uint8)
    r = check_photo(blank)
    assert not r.ok and "No face" in r.problems[0]


# ---- settings ----
def test_settings_save_load_and_keep_unknown_keys(tmp_path):
    p = tmp_path / "s.json"
    s = Settings(fps=25)
    s.save(p)
    raw = json.loads(p.read_text())
    raw["future_option"] = 1
    p.write_text(json.dumps(raw))
    s2 = Settings.load(p)
    assert s2.fps == 25 and s2.extra["future_option"] == 1
    s2.save(p)
    assert json.loads(p.read_text())["future_option"] == 1


def test_settings_bad_values_are_fixed(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"fps": 999, "output_width": 3, "smoothing": -4}))
    s = Settings.load(p)
    assert s.fps == 30 and s.output_width == 1280 and s.smoothing == 0.0


def test_broken_settings_file_is_kept_not_lost(tmp_path):
    p = tmp_path / "s.json"
    p.write_text("{broken")
    assert Settings.load(p).fps == 20
    assert (tmp_path / "s.broken.json").exists()


# ---- audio ----
def test_voice_processor_gate_and_no_clipping():
    vp = VoiceProcessor(gate_db=-45)
    sr = 48000
    t = np.arange(480) / sr
    quiet = (0.001 * np.random.randn(480)).astype(np.float32)
    for _ in range(50):
        out = vp.process(quiet)
    assert np.abs(out).max() < 0.002          # hiss silenced
    loud = (1.5 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    for _ in range(20):
        out = vp.process(loud)
    assert np.abs(out).max() <= 1.0 and np.abs(out).max() > 0.3   # voice passes, never clips


def test_broken_voice_converter_falls_back_to_real_voice():
    class Broken(VoiceConverter):
        name = "broken"
        def process(self, block):
            raise RuntimeError("model crashed")
    r = AudioRouter(None, None, processing=False, converter=Broken())
    x = np.random.randn(480, 1).astype(np.float32) * 0.1
    out = np.zeros((480, 2), np.float32)
    r._callback(x, out, 480, None, None)
    assert r.converter_failed
    assert np.allclose(out[:, 0], x[:, 0])


# ---- live check ----
def test_live_check_needs_blink_and_smile():
    c = LiveCheck()
    for _ in range(10):
        c.update(FaceMetrics(0.3, 0.0, 0.4, 0.0))
    assert not c.passed
    c.update(FaceMetrics(0.1, 0.0, 0.4, 0.0))   # blink
    assert c.blinked and not c.passed
    c.update(FaceMetrics(0.3, 0.0, 0.5, 0.0))   # smile
    assert c.passed


def test_disclosure_tag_custom_and_never_blank(face):
    from mirrorcall.compositor import clean_tag, DEFAULT_TAG
    assert clean_tag("") == DEFAULT_TAG
    assert clean_tag("   ") == DEFAULT_TAG
    assert clean_tag("ab") == DEFAULT_TAG
    assert clean_tag("Digital presenter") == "Digital presenter"
    assert len(clean_tag("x" * 100)) == 32
    c = Compositor((1280, 720))
    img = face if isinstance(face, np.ndarray) else face[0]
    a = c.compose(img, label=True, tag="")
    b = c.compose(img, label=False)
    diff = np.abs(a.astype(int) - b.astype(int)).sum(axis=2)
    ys, xs = np.nonzero(diff)
    assert len(ys) > 200                                  # tag still drawn when text is blank
    assert xs.min() > 1280 * 0.6 and ys.max() < 720 * 0.15  # small, top-right corner only


def test_old_settings_from_earlier_versions_are_cleaned(tmp_path):
    """Settings saved by versions with the Standard/Pro/Cloud Face twins load cleanly: their
    old options are dropped, their old engine tests are forgotten, the Face Swap ones stay."""
    p = tmp_path / "s.json"
    p.write_text(json.dumps({
        "fps": 24, "quality": "high", "face_swap_only": True, "cloud_mode": "face", "expression_gain": 1.2,
        "match_room_light": True, "look_mode": "weird",
        "engine_tests": {"liveportrait": {"ok": True}, "cloud_face": {"ok": True}, "cloud_swap": {"ok": True}}}))
    s = Settings.load(p)
    assert s.fps == 24 and s.look_mode == "swap"
    for old in ("quality", "face_swap_only", "cloud_mode", "expression_gain", "match_room_light"):
        assert not hasattr(s, old) and old not in s.extra, old
    from mirrorcall import upgrades
    assert set(upgrades.saved_tests(s)) == {"cloud_swap"}
    s.save(p)
    assert "face_swap_only" not in json.loads(p.read_text())


def test_export_keeps_side_photos_saved_by_older_versions(tmp_path, face):
    img, lm = face
    pm = ProfileManager(root=tmp_path)
    pid = pm.create("Me", img, lm, ConsentRecord("Me", "ok", time.time(), True, "t"))
    pm.store.write(tmp_path / pid / "side_1.png.enc", b"\x89PNG old side photo")
    names = zipfile.ZipFile(pm.export(pid, tmp_path / "x.zip")).namelist()
    assert "photo.png" in names and "side_photo_1.png" in names
    pm.delete(pid)
    assert not (tmp_path / pid).exists()
