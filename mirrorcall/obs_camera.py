"""Send video frames to the "OBS Virtual Camera" on Windows.

Written for MirrorCall (no third-party camera library). How it works:

OBS Studio installs a Windows camera driver called "OBS Virtual Camera". Apps such as Zoom,
Teams, Meet and web browsers see it as a normal webcam. The driver reads frames from a named
block of shared memory, "OBSVirtualCamVideo". This module creates that block and writes frames
into it, in the layout the driver expects (an interoperability interface, documented below).

Shared memory layout (all little-endian):

    header (80 bytes, padded to 96):
        0   uint32  write_idx    incremented by the writer for every frame
        4   uint32  read_idx     set to the newest finished frame number
        8   uint32  state        0 invalid, 1 starting, 2 ready, 3 stopping
        12  uint32  offsets[3]   where each of the three frame slots starts
        24  uint32  type         0 = video
        28  uint32  width
        32  uint32  height
        40  uint64  interval     time per frame, in 100-nanosecond units
        48  uint32  reserved[8]
    three frame slots, each: 32-byte slot header (first 8 bytes = uint64 timestamp in
    100-ns units), then one NV12 image (Y plane, then interleaved U/V plane).
    Every block start is aligned to 32 bytes.

The driver always shows the slot named by read_idx % 3, so the writer fills the next slot
first and only then publishes it. That way a half-written frame is never shown.
"""
from __future__ import annotations

import struct
import sys
import time
from dataclasses import dataclass

import numpy as np

SHARED_MEMORY_NAME = "OBSVirtualCamVideo"
DEVICE_NAME = "OBS Virtual Camera"

STATE_INVALID, STATE_STARTING, STATE_READY, STATE_STOPPING = 0, 1, 2, 3
TYPE_VIDEO = 0
HEADER_SIZE = 80
SLOT_HEADER_SIZE = 32
SLOTS = 3
ALIGN = 32

_HEADER = struct.Struct("<III3IIIIxxxxQ8I")
assert _HEADER.size == HEADER_SIZE


class ObsCameraError(RuntimeError):
    pass


def _align(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


@dataclass(frozen=True)
class Layout:
    width: int
    height: int
    fps: int

    @property
    def frame_bytes(self) -> int:
        return self.width * self.height * 3 // 2  # NV12: full-size Y + half-size UV

    @property
    def offsets(self) -> tuple[int, int, int]:
        pos = _align(HEADER_SIZE)
        out = []
        for _ in range(SLOTS):
            out.append(pos)
            pos = _align(pos + SLOT_HEADER_SIZE + self.frame_bytes)
        return tuple(out)  # type: ignore[return-value]

    @property
    def total_bytes(self) -> int:
        return _align(self.offsets[-1] + SLOT_HEADER_SIZE + self.frame_bytes)

    @property
    def interval(self) -> int:
        return round(10_000_000 / self.fps)


def validate_size(width: int, height: int, fps: int) -> None:
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise ObsCameraError(f"Camera size must be even numbers, got {width}x{height}")
    if not 1 <= fps <= 120:
        raise ObsCameraError(f"Frame rate must be 1-120, got {fps}")


def rgb_to_nv12(rgb: np.ndarray) -> np.ndarray:
    """RGB (h, w, 3) uint8 -> NV12 bytes as a flat uint8 array of length w*h*3/2."""
    import cv2

    h, w = rgb.shape[:2]
    i420 = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2YUV_I420).reshape(-1)
    y_size, q = w * h, (w * h) // 4
    out = np.empty(y_size + 2 * q, dtype=np.uint8)
    out[:y_size] = i420[:y_size]
    out[y_size::2] = i420[y_size : y_size + q]  # U
    out[y_size + 1 :: 2] = i420[y_size + q :]  # V
    return out


class FrameWriter:
    """Writes frames into any writable buffer that follows the layout (shared memory on
    Windows; a plain bytearray in tests)."""

    def __init__(self, buf, layout: Layout):
        self.buf = memoryview(buf)
        self.layout = layout
        if len(self.buf) < layout.total_bytes:
            raise ObsCameraError("Shared memory block is too small")
        self.count = 0

    def start(self) -> None:
        lay = self.layout
        _HEADER.pack_into(
            self.buf, 0, 0, 0, STATE_STARTING, *lay.offsets, TYPE_VIDEO,
            lay.width, lay.height, lay.interval, *([0] * 8),
        )

    def write(self, rgb: np.ndarray, timestamp_100ns: int | None = None) -> None:
        lay = self.layout
        if rgb.shape[:2] != (lay.height, lay.width) or rgb.dtype != np.uint8:
            raise ObsCameraError("Frame size does not match the camera size")
        self.count += 1
        slot = lay.offsets[self.count % SLOTS]
        struct.pack_into("<I", self.buf, 0, self.count & 0xFFFFFFFF)  # write_idx
        data = rgb_to_nv12(rgb)
        start = slot + SLOT_HEADER_SIZE
        self.buf[start : start + data.size] = data.tobytes()
        ts = timestamp_100ns if timestamp_100ns is not None else time.perf_counter_ns() // 100
        struct.pack_into("<Q", self.buf, slot, ts)
        # Publish only after the slot is complete.
        struct.pack_into("<I", self.buf, 4, self.count & 0xFFFFFFFF)  # read_idx
        struct.pack_into("<I", self.buf, 8, STATE_READY)

    def stop(self) -> None:
        struct.pack_into("<I", self.buf, 8, STATE_STOPPING)


def read_header(buf) -> dict:
    """Decode the header (used by tests and the Windows self-check)."""
    v = _HEADER.unpack_from(memoryview(buf), 0)
    return {
        "write_idx": v[0], "read_idx": v[1], "state": v[2], "offsets": tuple(v[3:6]),
        "type": v[6], "width": v[7], "height": v[8], "interval": v[9],
    }


def obs_installed() -> bool:
    """True if OBS Studio (which provides the camera driver) is installed."""
    if sys.platform != "win32":
        return False
    import os
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\OBS Studio", 0,
                            winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
            folder = winreg.QueryValueEx(key, "")[0]
    except OSError:
        folder = os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "obs-studio")
    return os.path.exists(os.path.join(folder, "data", "obs-plugins", "win-dshow"))


def _name_in_use(name: str) -> bool:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    kernel32.OpenFileMappingW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    FILE_MAP_READ = 0x0004
    handle = kernel32.OpenFileMappingW(FILE_MAP_READ, False, name)
    if handle:
        kernel32.CloseHandle(handle)
        return True
    return False


class ObsVirtualCamera:
    """Owns the shared memory block on Windows and feeds the OBS Virtual Camera."""

    def __init__(self, width: int, height: int, fps: int):
        validate_size(width, height, fps)
        self.layout = Layout(width, height, fps)
        self._mm = None
        self._writer: FrameWriter | None = None

    def open(self) -> None:
        if sys.platform != "win32":
            raise ObsCameraError("The virtual camera works on Windows only")
        if not obs_installed():
            raise ObsCameraError("OBS Studio is not installed")
        if _name_in_use(SHARED_MEMORY_NAME):
            raise ObsCameraError("The OBS Virtual Camera is already in use "
                                 "(close OBS's own virtual camera or another app using it)")
        import mmap

        self._mm = mmap.mmap(-1, self.layout.total_bytes, tagname=SHARED_MEMORY_NAME)
        self._writer = FrameWriter(self._mm, self.layout)
        self._writer.start()

    def send(self, rgb: np.ndarray) -> None:
        if self._writer is None:
            raise ObsCameraError("Camera is not open")
        self._writer.write(rgb)

    def close(self) -> None:
        if self._writer is not None:
            try:
                self._writer.stop()
            finally:
                self._writer.buf.release()
                self._writer = None
        if self._mm is not None:
            self._mm.close()
            self._mm = None

    @property
    def device(self) -> str:
        return DEVICE_NAME
