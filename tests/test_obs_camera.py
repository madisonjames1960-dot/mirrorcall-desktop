"""MirrorCall's own OBS Virtual Camera writer (replaces the GPL pyvirtualcam library)."""
import struct

import cv2
import numpy as np
import pytest

from mirrorcall import obs_camera as oc
from mirrorcall.video_out import VirtualCamera


def solid(w, h, rgb):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = rgb
    return img


def test_layout_is_aligned_and_sized():
    lay = oc.Layout(1280, 720, 30)
    assert lay.frame_bytes == 1280 * 720 * 3 // 2
    assert lay.offsets[0] == 96  # 80-byte header padded to 32
    for off in lay.offsets:
        assert off % 32 == 0
    assert lay.offsets[1] - lay.offsets[0] >= 32 + lay.frame_bytes
    assert lay.total_bytes % 32 == 0
    assert lay.interval == 333333  # 1/30 s in 100-ns units


def test_header_written_on_start():
    lay = oc.Layout(640, 480, 25)
    buf = bytearray(lay.total_bytes)
    oc.FrameWriter(buf, lay).start()
    h = oc.read_header(buf)
    assert h["state"] == oc.STATE_STARTING
    assert (h["width"], h["height"], h["interval"], h["type"]) == (640, 480, 400000, 0)
    assert h["offsets"] == lay.offsets


def test_frame_colours_survive_conversion():
    """Write a picture, decode the NV12 slot back to RGB: colours must match closely."""
    lay = oc.Layout(64, 48, 30)
    buf = bytearray(lay.total_bytes)
    w = oc.FrameWriter(buf, lay)
    w.start()
    img = np.zeros((48, 64, 3), dtype=np.uint8)
    img[:, :32] = (200, 40, 160)
    img[:, 32:] = (20, 180, 60)
    w.write(img, timestamp_100ns=12345)

    h = oc.read_header(buf)
    assert (h["write_idx"], h["read_idx"], h["state"]) == (1, 1, oc.STATE_READY)
    slot = lay.offsets[1 % 3]
    assert struct.unpack_from("<Q", buf, slot)[0] == 12345
    nv12 = np.frombuffer(buf, dtype=np.uint8, count=lay.frame_bytes, offset=slot + 32)
    back = cv2.cvtColor(nv12.reshape(48 * 3 // 2, 64), cv2.COLOR_YUV2RGB_NV12)
    assert np.abs(back[:, 4:28].astype(int) - (200, 40, 160)).max() <= 6
    assert np.abs(back[:, 36:60].astype(int) - (20, 180, 60)).max() <= 6


def test_slots_rotate_and_only_finished_frames_are_published():
    lay = oc.Layout(32, 32, 30)
    buf = bytearray(lay.total_bytes)
    w = oc.FrameWriter(buf, lay)
    w.start()
    for n in range(1, 7):
        w.write(solid(32, 32, (n * 30, 0, 0)), timestamp_100ns=n)
        h = oc.read_header(buf)
        assert h["read_idx"] == h["write_idx"] == n
        # The published slot holds the frame just written.
        assert struct.unpack_from("<Q", buf, lay.offsets[n % 3])[0] == n


def test_stop_marks_stopping():
    lay = oc.Layout(32, 32, 30)
    buf = bytearray(lay.total_bytes)
    w = oc.FrameWriter(buf, lay)
    w.start()
    w.write(solid(32, 32, (1, 2, 3)))
    w.stop()
    assert oc.read_header(buf)["state"] == oc.STATE_STOPPING


@pytest.mark.parametrize(("w", "h", "fps"), [(641, 480, 30), (640, 479, 30), (0, 480, 30), (640, 480, 0)])
def test_rejects_bad_sizes(w, h, fps):
    with pytest.raises(oc.ObsCameraError):
        oc.ObsVirtualCamera(w, h, fps)


def test_rejects_wrong_frame_size():
    lay = oc.Layout(32, 32, 30)
    w = oc.FrameWriter(bytearray(lay.total_bytes), lay)
    w.start()
    with pytest.raises(oc.ObsCameraError):
        w.write(solid(16, 16, (0, 0, 0)))


def test_buffer_too_small_is_refused():
    lay = oc.Layout(32, 32, 30)
    with pytest.raises(oc.ObsCameraError):
        oc.FrameWriter(bytearray(100), lay)


def test_app_camera_reports_clear_error_when_unavailable(monkeypatch):
    """Off Windows: 'Windows only'. On Windows without OBS: tells the user how to fix it."""
    import sys

    if sys.platform == "win32":
        monkeypatch.setattr(oc, "obs_installed", lambda: False)
    cam = VirtualCamera(640, 480, 30, use_own=False)   # the OBS camera on its own
    assert cam.start() is False
    if sys.platform == "win32":
        assert "OBS Studio is not installed" in cam.error and "Reinstall MirrorCall" in cam.error
    else:
        assert "Windows only" in cam.error
    cam.send(solid(640, 480, (0, 0, 0)))  # must not crash when not running
    cam.stop()
