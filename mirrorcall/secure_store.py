"""Encrypted storage for face photos and profile data (treated as sensitive biometric data).

Files are encrypted with Fernet (AES-128-CBC + HMAC). The key itself is protected by
Windows DPAPI, so it only works for your Windows user account on this computer.
On other systems the key file is readable only by your user.
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Optional

from cryptography.fernet import Fernet, InvalidToken

from .paths import data_dir


# ---------- Windows DPAPI ----------
class _Blob(ctypes.Structure):
    _fields_ = [("cbData", ctypes.c_uint32), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _dpapi(data: bytes, protect: bool) -> bytes:
    crypt32 = ctypes.windll.crypt32  # type: ignore[attr-defined]
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    buf = ctypes.create_string_buffer(data, len(data))
    blob_in = _Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    blob_out = _Blob()
    fn = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    ok = fn(ctypes.byref(blob_in), None, None, None, None, 0x01, ctypes.byref(blob_out))  # UI_FORBIDDEN
    if not ok:
        raise OSError("Windows DPAPI failed")
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        kernel32.LocalFree(blob_out.pbData)


def _key_path() -> Path:
    return data_dir() / "key.bin"


def _load_or_create_key() -> bytes:
    p = _key_path()
    if p.exists():
        raw = p.read_bytes()
        return _dpapi(raw, protect=False) if sys.platform == "win32" else raw
    key = Fernet.generate_key()
    stored = _dpapi(key, protect=True) if sys.platform == "win32" else key
    tmp = p.with_suffix(".tmp")
    tmp.write_bytes(stored)
    if sys.platform != "win32":
        os.chmod(tmp, 0o600)
    tmp.replace(p)
    return key


class SecureStore:
    def __init__(self, key: Optional[bytes] = None):
        self._f = Fernet(key or _load_or_create_key())

    def write(self, path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(self._f.encrypt(data))
        tmp.replace(path)

    def read(self, path: Path) -> bytes:
        try:
            return self._f.decrypt(path.read_bytes())
        except InvalidToken as e:
            raise ValueError(f"Cannot decrypt {path.name} (wrong key or damaged file)") from e


def secure_delete(path: Path) -> None:
    """Overwrite then delete. (On SSDs this is best-effort; the data was encrypted anyway.)"""
    try:
        if path.is_file():
            n = path.stat().st_size
            with open(path, "r+b") as f:
                f.write(os.urandom(n))
                f.flush()
                os.fsync(f.fileno())
            path.unlink()
    except OSError:
        try:
            path.unlink()
        except OSError:
            pass
