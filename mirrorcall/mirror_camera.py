"""MirrorCall's own camera, "MirrorCall Camera", for Zoom, Teams, Meet, WhatsApp and other call apps.

No OBS needed. MirrorCall-Setup puts two small camera drivers in the install folder (camera\\):

* Windows 11 (build 22000 or newer): MirrorCallCameraMF.dll, a Windows 11 virtual camera (Media
  Foundation). MirrorCall asks Windows to add the camera while MirrorCall is open; Windows' own camera
  service then shows it to every app, including Store apps such as WhatsApp and the Camera app. The
  picture goes through a shared block that the camera service creates (camera/common/mccam_shm.h).
* Windows 10: MirrorCallCamera64.dll / MirrorCallCamera32.dll, a DirectShow camera (based on the MIT
  "softcam" library). Desktop call apps (Zoom, Teams, Chrome/Edge for Meet, Discord, Telegram) see it.
  Store apps such as WhatsApp do not use DirectShow cameras, so they do not see it on Windows 10.

The camera exists while MirrorCall is open and shows a waiting picture until a session sends the
live look, so call apps can be opened before or after pressing Start.
"""
from __future__ import annotations

import logging
import os
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

DEVICE_NAME = "MirrorCall Camera"
WIDTH, HEIGHT = 1280, 720

# Shared block layout, kept in step with camera/common/mccam_shm.h
SHM_NAME = "Global\\MirrorCallCamera1"
MAGIC, VERSION = 0x4D43434D, 1
HEADER_SIZE = 64
MAX_W, MAX_H = 1920, 1080
SHM_SIZE = HEADER_SIZE + MAX_W * MAX_H * 3 // 2
OFF_MAGIC, OFF_VERSION, OFF_W, OFF_H, OFF_SEQ = 0, 4, 8, 12, 16
OFF_COUNTER, OFF_WRITER_TICK, OFF_READER_TICK = 24, 32, 40

WIN11_BUILD = 22000
IDLE_SECONDS = 1.0      # no live picture for this long -> the waiting picture is shown
IDLE_INTERVAL = 0.4     # how often the waiting picture is re-sent


class CameraError(RuntimeError):
    pass


def windows_build() -> int:
    if sys.platform != "win32":
        return 0
    try:
        return int(sys.getwindowsversion().build)
    except Exception:
        return 0


def backend_for_this_pc() -> str:
    """'mf' on Windows 11, 'ds' on Windows 10, '' elsewhere."""
    b = windows_build()
    if not b:
        return ""
    return "mf" if b >= WIN11_BUILD else "ds"


def camera_dir() -> Path:
    """Folder with the camera drivers: <install folder>\\camera (or MIRRORCALL_CAMERA_DIR for tests)."""
    override = os.environ.get("MIRRORCALL_CAMERA_DIR")
    if override:
        return Path(override)
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "camera"
    return Path(__file__).resolve().parent.parent / "camera" / "bin"


# BT.601, limited range (16-235), like real webcams (USB cameras use BT.601 colours at every size).
# The Windows 11 camera declares it (camera/mf/MediaStream.cpp), so Media Foundation apps decode it
# right, and DirectShow apps (which assume BT.601) do too. Rows: Y, U, V from R, G, B.
_BT601 = np.array([[0.2568, 0.5041, 0.0979],
                   [-0.1482, -0.2910, 0.4392],
                   [0.4392, -0.3678, -0.0714]], dtype=np.float32)
_OFFSET = np.array([16.0, 128.0, 128.0], dtype=np.float32)


def rgb_to_nv12(rgb: np.ndarray) -> np.ndarray:
    """RGB (h, w, 3) uint8 -> NV12 (BT.601 limited range) as a flat uint8 array of w*h*3/2 bytes."""
    import cv2

    h, w = rgb.shape[:2]
    m = np.hstack([_BT601, _OFFSET[:, None]])
    yuv = cv2.transform(np.ascontiguousarray(rgb), m)          # rounds and clips to uint8
    out = np.empty(w * h * 3 // 2, dtype=np.uint8)
    out[: w * h] = yuv[..., 0].reshape(-1)
    uv = cv2.resize(yuv[..., 1:], (w // 2, h // 2), interpolation=cv2.INTER_AREA)  # average 2x2
    out[w * h:] = uv.reshape(-1)                              # interleaved U, V
    return out


def waiting_picture(width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    """MirrorCall navy with a short line, shown while no session is running."""
    import cv2

    img = np.zeros((height, width, 3), np.uint8)
    img[:] = (16, 24, 48)  # RGB navy
    # a soft red glow at the bottom, like the app's colours
    glow = np.linspace(0, 1, height, dtype=np.float32) ** 3
    img[..., 0] = np.clip(img[..., 0] + (60 * glow)[:, None], 0, 255).astype(np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for text, scale, y, colour in (("MirrorCall Camera", 1.6, height // 2 - 10, (235, 238, 245)),
                                   ("Press Start in MirrorCall to go live", 0.8, height // 2 + 45, (160, 170, 190))):
        (tw, _), _ = cv2.getTextSize(text, font, scale, 2)
        cv2.putText(img, text, ((width - tw) // 2, y), font, scale, colour, 2, cv2.LINE_AA)
    return img


class SharedPicture:
    """Writes NV12 pictures into the block the Windows 11 camera reads (any writable buffer in tests)."""

    def __init__(self, buf, width: int = WIDTH, height: int = HEIGHT):
        self.buf = memoryview(buf).cast("B")   # plain bytes (a ctypes array reports its own format)
        if len(self.buf) < HEADER_SIZE + width * height * 3 // 2:
            raise CameraError("Shared picture block is too small")
        self.width, self.height = width, height
        self.count = 0
        struct.pack_into("<IIII", self.buf, 0, MAGIC, VERSION, width, height)

    def write(self, rgb: np.ndarray, tick_ms: Optional[int] = None) -> None:
        if rgb.shape[:2] != (self.height, self.width) or rgb.dtype != np.uint8:
            raise CameraError("Picture size does not match the camera size")
        data = rgb_to_nv12(rgb)
        seq = struct.unpack_from("<I", self.buf, OFF_SEQ)[0]
        seq = (seq + 1) | 1                              # odd: writing
        struct.pack_into("<I", self.buf, OFF_SEQ, seq & 0xFFFFFFFF)
        self.buf[HEADER_SIZE:HEADER_SIZE + data.size] = data.tobytes()
        self.count += 1
        struct.pack_into("<Q", self.buf, OFF_COUNTER, self.count)
        struct.pack_into("<I", self.buf, OFF_SEQ, (seq + 1) & 0xFFFFFFFF)   # even: complete
        struct.pack_into("<Q", self.buf, OFF_WRITER_TICK, tick_ms if tick_ms is not None else _tick_ms())

    def reader_tick(self) -> int:
        return struct.unpack_from("<Q", self.buf, OFF_READER_TICK)[0]


def _tick_ms() -> int:
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        k.GetTickCount64.restype = ctypes.c_uint64
        return int(k.GetTickCount64())
    return int(time.monotonic() * 1000)


class _GlobalBlock:
    """Opens (never creates) the Windows 11 camera's shared block. Windows' camera service creates it
    the first time a call app opens MirrorCall Camera."""

    def __init__(self):
        import ctypes
        from ctypes import wintypes

        self._ct = ctypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
        k.OpenFileMappingW.restype = wintypes.HANDLE
        k.MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
        k.MapViewOfFile.restype = ctypes.c_void_p
        k.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        self._k = k
        self.handle = None
        self.addr = None
        self.picture: Optional[SharedPicture] = None

    def try_open(self) -> bool:
        if self.picture is not None:
            return True
        FILE_MAP_WRITE, FILE_MAP_READ = 0x0002, 0x0004
        h = self._k.OpenFileMappingW(FILE_MAP_READ | FILE_MAP_WRITE, False, SHM_NAME)
        if not h:
            return False
        addr = self._k.MapViewOfFile(h, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, SHM_SIZE)
        if not addr:
            self._k.CloseHandle(h)
            return False
        self.handle, self.addr = h, addr
        buf = (self._ct.c_ubyte * SHM_SIZE).from_address(addr)
        self.picture = SharedPicture(buf)
        log.info("MirrorCall Camera: a call app opened the camera")
        return True

    def close(self) -> None:
        if self.picture is not None:
            try:
                self.picture.buf.release()
            except Exception:
                pass
            self.picture = None
        if self.addr:
            self._k.UnmapViewOfFile(self.addr)
            self.addr = None
        if self.handle:
            self._k.CloseHandle(self.handle)
            self.handle = None


class MirrorCamera:
    """The one MirrorCall Camera of this app. Use get_camera()."""

    def __init__(self, backend: Optional[str] = None, folder: Optional[Path] = None):
        self.backend = backend if backend is not None else backend_for_this_pc()
        self.folder = folder or camera_dir()
        self.error: Optional[str] = None
        self._lock = threading.RLock()
        self._started = False
        self._dll = None
        self._ds_cam = None
        self._block: Optional[_GlobalBlock] = None
        self._last_open_try = 0.0
        self._last_live = 0.0
        self._idle_stop = threading.Event()
        self._idle_thread: Optional[threading.Thread] = None
        self._waiting: Optional[np.ndarray] = None

    # ---- start / stop -------------------------------------------------------------------
    def start(self) -> bool:
        with self._lock:
            if self._started:
                return True
            try:
                if self.backend == "mf":
                    self._start_mf()
                elif self.backend == "ds":
                    self._start_ds()
                else:
                    raise CameraError("MirrorCall Camera works on Windows 10 and 11 only")
            except CameraError as e:
                self.error = str(e)
                log.error("MirrorCall Camera: %s", e)
                return False
            except Exception as e:  # never crash the app
                self.error = f"MirrorCall Camera could not start: {e}"
                log.exception("MirrorCall Camera failed")
                return False
            self._started = True
            self.error = None
            self._idle_stop.clear()
            self._idle_thread = threading.Thread(target=self._idle_loop, name="mirrorcall-camera", daemon=True)
            self._idle_thread.start()
            log.info("MirrorCall Camera on (%s)", "Windows 11 camera" if self.backend == "mf" else "DirectShow")
            return True

    def _load(self, name: str):
        import ctypes

        path = self.folder / name
        if not path.exists():
            raise CameraError(f"the camera part is missing ({name}). Reinstall MirrorCall")
        return ctypes.WinDLL(str(path))

    def _start_mf(self) -> None:
        import ctypes

        dll = self._load("MirrorCallCameraMF.dll")
        dll.MCCam_IsSupported.restype = ctypes.c_int
        dll.MCCam_Start.argtypes = [ctypes.c_wchar_p]
        dll.MCCam_Start.restype = ctypes.c_long
        dll.MCCam_Stop.restype = None
        if not dll.MCCam_IsSupported():
            raise CameraError("this Windows has no virtual camera feature (Windows 11 needed)")
        hr = dll.MCCam_Start(DEVICE_NAME) & 0xFFFFFFFF
        if hr != 0:
            raise CameraError(_explain_hr(hr))
        self._dll = dll
        self._block = _GlobalBlock()

    def _start_ds(self) -> None:
        import ctypes

        dll = self._load("MirrorCallCamera64.dll" if struct.calcsize("P") == 8 else "MirrorCallCamera32.dll")
        dll.scCreateCamera.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float]
        dll.scCreateCamera.restype = ctypes.c_void_p
        dll.scDeleteCamera.argtypes = [ctypes.c_void_p]
        dll.scSendFrame.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        dll.scIsConnected.argtypes = [ctypes.c_void_p]
        dll.scIsConnected.restype = ctypes.c_bool
        cam = dll.scCreateCamera(WIDTH, HEIGHT, 0.0)   # 0: send each picture at once (we keep time)
        if not cam:
            raise CameraError("the camera is already in use by another MirrorCall")
        self._dll, self._ds_cam = dll, cam

    def stop(self) -> None:
        with self._lock:
            if not self._started:
                return
            self._started = False
        self._idle_stop.set()
        if self._idle_thread is not None:
            self._idle_thread.join(timeout=3)
            self._idle_thread = None
        with self._lock:
            try:
                if self.backend == "mf":
                    if self._block is not None:
                        self._block.close()
                        self._block = None
                    if self._dll is not None:
                        self._dll.MCCam_Stop()
                elif self._dll is not None and self._ds_cam:
                    self._dll.scDeleteCamera(self._ds_cam)
            except Exception:
                log.exception("MirrorCall Camera stop failed")
            self._dll = None
            self._ds_cam = None

    @property
    def running(self) -> bool:
        return self._started

    # ---- pictures -----------------------------------------------------------------------
    def send(self, rgb: np.ndarray) -> None:
        """Send one live picture (RGB, any size; it is fitted to 1280x720)."""
        self._last_live = time.monotonic()
        self._send(rgb)

    def _send(self, rgb: np.ndarray) -> None:
        if not self._started:
            return
        if rgb.shape[1] != WIDTH or rgb.shape[0] != HEIGHT:
            import cv2
            rgb = cv2.resize(rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        with self._lock:
            if not self._started:
                return
            if self.backend == "mf":
                blk = self._block
                if blk is None:
                    return
                if blk.picture is None:
                    now = time.monotonic()
                    if now - self._last_open_try < 0.5:
                        return
                    self._last_open_try = now
                    if not blk.try_open():
                        return              # no call app has opened the camera yet
                blk.picture.write(rgb)
            else:
                import cv2
                bgr = np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                self._dll.scSendFrame(self._ds_cam, bgr.ctypes.data)

    def _idle_loop(self) -> None:
        while not self._idle_stop.wait(IDLE_INTERVAL):
            if time.monotonic() - self._last_live < IDLE_SECONDS:
                continue
            try:
                if self._waiting is None:
                    self._waiting = waiting_picture()
                self._send(self._waiting)
            except Exception:
                log.exception("MirrorCall Camera waiting picture failed")
                time.sleep(2)

    def in_use(self) -> bool:
        """True when a call app is taking pictures from the camera right now."""
        try:
            if self.backend == "mf":
                blk = self._block
                return bool(blk and blk.picture and _tick_ms() - blk.picture.reader_tick() < 2000)
            if self._dll is not None and self._ds_cam:
                return bool(self._dll.scIsConnected(self._ds_cam))
        except Exception:
            pass
        return False


def _explain_hr(hr: int) -> str:
    if hr == 0x80070005:
        return ("Windows refused the camera (E_ACCESSDENIED). Turn on Settings > Privacy & security > "
                "Camera > 'Let desktop apps access your camera', then start MirrorCall again")
    if hr == 0x80040154:
        return "the camera part is not registered (REGDB_E_CLASSNOTREG). Reinstall MirrorCall"
    if hr == 0x800705B4:
        return "Windows' camera service did not answer in time. Restart the PC and try again"
    return f"Windows could not add the camera (error 0x{hr:08X})"


_camera: Optional[MirrorCamera] = None
_camera_lock = threading.Lock()


def get_camera() -> MirrorCamera:
    global _camera
    with _camera_lock:
        if _camera is None:
            _camera = MirrorCamera()
        return _camera


def shutdown_camera() -> None:
    global _camera
    with _camera_lock:
        cam, _camera = _camera, None
    if cam is not None:
        cam.stop()
