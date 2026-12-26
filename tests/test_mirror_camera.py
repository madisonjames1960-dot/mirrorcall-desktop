"""MirrorCall Camera (mirrorcall/mirror_camera.py): the parts that run on any computer.
The real camera is tested on Windows 10 and 11 by the build (tools/camera_test.py)."""
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from mirrorcall import mirror_camera as mc
from mirrorcall.mirror_camera import rgb_to_nv12
from mirrorcall.video_out import VirtualCamera

ROOT = Path(__file__).resolve().parent.parent


def solid(w, h, rgb):
    f = np.zeros((h, w, 3), np.uint8)
    f[:] = rgb
    return f


def test_python_matches_the_camera_drivers_layout():
    """The Python writer and the C++ camera part must agree on every number."""
    hdr = (ROOT / "camera" / "common" / "mccam_shm.h").read_text()
    defs = dict(re.findall(r"#define (MCCAM_\w+) (\S+)", hdr))
    assert defs["MCCAM_SHM_NAME"] == 'L"Global\\\\MirrorCallCamera1"'
    assert mc.SHM_NAME == "Global\\MirrorCallCamera1"
    assert int(defs["MCCAM_MAGIC"].rstrip("u"), 16) == mc.MAGIC
    assert int(defs["MCCAM_VERSION"].rstrip("u")) == mc.VERSION
    assert int(defs["MCCAM_HEADER_SIZE"].rstrip("u")) == mc.HEADER_SIZE
    assert int(defs["MCCAM_MAX_WIDTH"].rstrip("u")) == mc.MAX_W
    assert int(defs["MCCAM_MAX_HEIGHT"].rstrip("u")) == mc.MAX_H
    for field, off in [("seq", mc.OFF_SEQ), ("frame_counter", mc.OFF_COUNTER),
                       ("writer_tick", mc.OFF_WRITER_TICK), ("reader_tick", mc.OFF_READER_TICK)]:
        m = re.search(r"//\s+(\d+)\s+uint\d+\s+" + field, hdr)
        assert m and int(m.group(1)) == off, field


def test_shared_picture_writes_complete_nv12_frames():
    buf = bytearray(mc.SHM_SIZE)
    pic = mc.SharedPicture(buf)
    frame = solid(mc.WIDTH, mc.HEIGHT, (40, 200, 120))
    pic.write(frame, tick_ms=12345)
    magic, ver, w, h, seq = struct.unpack_from("<IIIII", buf, 0)
    assert (magic, ver, w, h) == (mc.MAGIC, mc.VERSION, mc.WIDTH, mc.HEIGHT)
    assert seq % 2 == 0 and seq > 0                      # complete, not "writing"
    assert struct.unpack_from("<Q", buf, mc.OFF_COUNTER)[0] == 1
    assert struct.unpack_from("<Q", buf, mc.OFF_WRITER_TICK)[0] == 12345
    nv12 = rgb_to_nv12(frame)
    assert bytes(buf[mc.HEADER_SIZE:mc.HEADER_SIZE + nv12.size]) == nv12.tobytes()
    pic.write(frame, tick_ms=12400)
    seq2 = struct.unpack_from("<I", buf, mc.OFF_SEQ)[0]
    assert seq2 % 2 == 0 and seq2 > seq
    assert struct.unpack_from("<Q", buf, mc.OFF_COUNTER)[0] == 2


def test_shared_picture_refuses_wrong_size():
    pic = mc.SharedPicture(bytearray(mc.SHM_SIZE))
    with pytest.raises(mc.CameraError):
        pic.write(solid(640, 360, (0, 0, 0)))
    with pytest.raises(mc.CameraError):
        mc.SharedPicture(bytearray(100))


def _nv12_to_rgb_bt601(nv12, w, h):
    y = nv12[: w * h].reshape(h, w).astype(np.float32) - 16
    uv = nv12[w * h:].reshape(h // 2, w // 2, 2).astype(np.float32) - 128
    uv = uv.repeat(2, axis=0).repeat(2, axis=1)
    u, v = uv[..., 0], uv[..., 1]
    r = 1.164 * y + 1.596 * v
    g = 1.164 * y - 0.392 * u - 0.813 * v
    b = 1.164 * y + 2.017 * u
    return np.clip(np.dstack([r, g, b]), 0, 255)


@pytest.mark.parametrize("colour", [(40, 200, 120), (230, 180, 150), (16, 24, 48), (255, 255, 255), (0, 0, 0)])
def test_nv12_colour_survives(colour):
    """What a call app gets back (BT.601 NV12 -> RGB, like webcams) is the colour MirrorCall sent."""
    frame = solid(mc.WIDTH, mc.HEIGHT, colour)
    back = _nv12_to_rgb_bt601(rgb_to_nv12(frame), mc.WIDTH, mc.HEIGHT)
    assert np.abs(back.reshape(-1, 3).mean(axis=0) - colour).max() <= 3


def test_matches_opencv_bt601():
    """Same colours as OpenCV's own BT.601 conversion (what the Windows 10 / OBS route uses)."""
    import cv2

    rng = np.random.default_rng(2)
    frame = rng.integers(0, 256, (mc.HEIGHT, mc.WIDTH, 3), dtype=np.uint8)
    ours = rgb_to_nv12(frame)[: mc.WIDTH * mc.HEIGHT].astype(int)
    cv = cv2.cvtColor(frame, cv2.COLOR_RGB2YUV_I420).reshape(-1)[: mc.WIDTH * mc.HEIGHT].astype(int)
    assert np.abs(ours - cv).max() <= 2


def test_nv12_layout_and_size():
    rng = np.random.default_rng(1)
    frame = rng.integers(0, 256, (mc.HEIGHT, mc.WIDTH, 3), dtype=np.uint8)
    out = rgb_to_nv12(frame)
    assert out.dtype == np.uint8 and out.size == mc.WIDTH * mc.HEIGHT * 3 // 2
    assert 16 <= out[: mc.WIDTH * mc.HEIGHT].min() and out[: mc.WIDTH * mc.HEIGHT].max() <= 235


def test_waiting_picture_is_camera_sized():
    img = mc.waiting_picture()
    assert img.shape == (mc.HEIGHT, mc.WIDTH, 3) and img.dtype == np.uint8


def test_backend_choice(monkeypatch):
    monkeypatch.setattr(mc, "windows_build", lambda: 19045)
    assert mc.backend_for_this_pc() == "ds"      # Windows 10
    monkeypatch.setattr(mc, "windows_build", lambda: 22631)
    assert mc.backend_for_this_pc() == "mf"      # Windows 11
    monkeypatch.setattr(mc, "windows_build", lambda: 0)
    assert mc.backend_for_this_pc() == ""


def test_camera_off_windows_or_without_parts_fails_clearly(tmp_path):
    if sys.platform == "win32":
        cam = mc.MirrorCamera(backend="ds", folder=tmp_path)    # empty folder: parts missing
        assert cam.start() is False and "Reinstall MirrorCall" in cam.error
    else:
        cam = mc.MirrorCamera()
        assert cam.start() is False and "Windows 10 and 11" in cam.error
    cam.send(solid(640, 360, (0, 0, 0)))   # must not crash when not running
    assert cam.in_use() is False
    cam.stop()


def test_app_camera_without_any_camera_reports_error(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRRORCALL_CAMERA_DIR", str(tmp_path))
    monkeypatch.setattr(mc, "_camera", None)
    if sys.platform == "win32":
        import mirrorcall.obs_camera as oc
        monkeypatch.setattr(oc, "obs_installed", lambda: False)
    cam = VirtualCamera(1280, 720, 20)
    assert cam.start() is False
    assert cam.error
    cam.send(solid(1280, 720, (0, 0, 0)))
    cam.stop()
    mc.shutdown_camera()


def test_hr_messages_are_plain():
    assert "Privacy" in mc._explain_hr(0x80070005)
    assert "Reinstall" in mc._explain_hr(0x80040154)
    assert "0x80004005" in mc._explain_hr(0x80004005)


def test_shared_picture_on_a_ctypes_block():
    """On Windows the block is a ctypes array over shared memory (its memoryview format is '<B')."""
    import ctypes

    block = (ctypes.c_ubyte * mc.SHM_SIZE)()
    pic = mc.SharedPicture(block)
    pic.write(solid(mc.WIDTH, mc.HEIGHT, (10, 20, 30)), tick_ms=5)
    assert struct.unpack_from("<I", bytes(block[:4]))[0] == mc.MAGIC
    assert bytes(block[mc.HEADER_SIZE:mc.HEADER_SIZE + 8]) == rgb_to_nv12(solid(mc.WIDTH, mc.HEIGHT, (10, 20, 30)))[:8].tobytes()
    pic.buf.release()
