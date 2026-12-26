"""Build-machine test of the MirrorCall Camera helper (the small app for mirrorcall.site).

    python tools/helper_test.py result.json

The helper must already be installed and running. Checks, like a browser would do it:
1. a page from another site is refused, and so is a request that names another host;
2. the MirrorCall website is accepted and gets a hello answer;
3. JPEG pictures it sends come out of "MirrorCall Camera" with the right colours (DirectShow like Zoom;
   on Windows 11 also Media Foundation like Store apps);
4. when the page goes away, the camera shows its waiting picture again.
"""
from __future__ import annotations

import base64
import json
import os
import socket
import struct
import sys
import threading
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from mirrorcall import mirror_camera as mc  # noqa: E402
from mirrorcall import selfcheck  # noqa: E402

PORT = 47823
SITE = "https://mirrorcall.site"


def handshake(origin: str, host: str = f"127.0.0.1:{PORT}") -> tuple[int, socket.socket]:
    s = socket.create_connection(("127.0.0.1", PORT), timeout=10)
    key = base64.b64encode(os.urandom(16)).decode()
    req = (f"GET /mirrorcall HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
           f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\nOrigin: {origin}\r\n\r\n")
    s.sendall(req.encode())
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = s.recv(4096)
        if not chunk:
            break
        data += chunk
    status = int(data.split(b" ", 2)[1]) if data.startswith(b"HTTP/1.1") else 0
    return status, s


def send_frame(s: socket.socket, op: int, payload: bytes) -> None:
    head = bytearray([0x80 | op])
    n = len(payload)
    if n < 126:
        head.append(0x80 | n)
    elif n <= 0xFFFF:
        head.append(0x80 | 126)
        head += struct.pack(">H", n)
    else:
        head.append(0x80 | 127)
        head += struct.pack(">Q", n)
    mask = os.urandom(4)
    head += mask
    body = bytes(b ^ mask[i & 3] for i, b in enumerate(payload)) if n < 4096 else _mask_fast(payload, mask)
    s.sendall(bytes(head) + body)


def _mask_fast(payload: bytes, mask: bytes) -> bytes:
    a = np.frombuffer(payload, np.uint8)
    m = np.resize(np.frombuffer(mask, np.uint8), a.size)
    return (a ^ m).tobytes()


def read_text(s: socket.socket, timeout: float = 10) -> str:
    s.settimeout(timeout)
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        h = _recv(s, 2)
        op, n = h[0] & 0x0F, h[1] & 0x7F
        if n == 126:
            n = struct.unpack(">H", _recv(s, 2))[0]
        elif n == 127:
            n = struct.unpack(">Q", _recv(s, 8))[0]
        body = _recv(s, n)
        if op == 1:
            return body.decode()
    raise TimeoutError("no text message")


def _recv(s: socket.socket, n: int) -> bytes:
    b = b""
    while len(b) < n:
        c = s.recv(n - len(b))
        if not c:
            raise ConnectionError("closed")
        b += c
    return b


def check_refusals() -> str:
    out = []
    for origin, host, why in [("https://evil.example", f"127.0.0.1:{PORT}", "another site"),
                              ("null", f"127.0.0.1:{PORT}", "a file or sandboxed page"),
                              ("https://mirrorcall.site.evil.example", f"127.0.0.1:{PORT}", "a look-alike address"),
                              ("http://mirrorcall.site", f"127.0.0.1:{PORT}", "the site without https"),
                              (SITE, f"evil.example:{PORT}", "a DNS trick (other host name)")]:
        status, s = handshake(origin, host)
        s.close()
        if status != 403:
            raise RuntimeError(f"{why}: expected 403, got {status}")
        out.append(f"{why}: refused")
    return "; ".join(out)


def check_live_picture() -> str:
    status, s = handshake(SITE)
    if status != 101:
        raise RuntimeError(f"the MirrorCall website was not accepted (HTTP {status})")
    send_frame(s, 1, json.dumps({"type": "hello"}).encode())
    hello = json.loads(read_text(s))
    if hello.get("type") != "hello" or hello.get("camera") != "MirrorCall Camera" or not hello.get("cameraOn"):
        raise RuntimeError(f"unexpected hello: {hello}")

    colour = (40, 200, 120)
    img = np.zeros((720, 1280, 3), np.uint8)
    img[:] = colour[::-1]          # OpenCV is BGR
    ok, jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    stop = threading.Event()

    def feed():
        while not stop.is_set():
            try:
                send_frame(s, 2, jpeg.tobytes())
            except OSError:
                return
            time.sleep(1 / 24)

    t = threading.Thread(target=feed, daemon=True)
    t.start()
    try:
        time.sleep(1.5)
        apis = [("DirectShow", cv2.CAP_DSHOW)]
        if hello.get("backend") == "mf":
            apis.append(("Media Foundation", cv2.CAP_MSMF))
        seen: list = []
        found = selfcheck._find_colour(colour, apis, seen=seen)
        if not found:
            raise RuntimeError(f"No camera showed the website's picture. Seen: {seen}")
        missing = [a for a, _ in apis if a not in {f[0] for f in found}]
        if missing:   # one more, slower try
            time.sleep(2)
            found += selfcheck._find_colour(colour, [x for x in apis if x[0] in missing], seconds_each=12.0, seen=seen)
            missing = [a for a, _ in apis if a not in {f[0] for f in found}]
        if missing:
            raise RuntimeError(f"Picture did not show through {missing}. Found {found}, seen {seen}")
        for a, i, c, size in found:
            if a == "DirectShow" and max(abs(x - y) for x, y in zip(c, colour)) > 10:
                raise RuntimeError(f"Colours off through DirectShow: sent {colour}, got {c}")
        status_msg = json.loads(read_text(s, 5))
        return (f"helper {hello.get('version')} ({hello.get('backend')}): "
                + "; ".join(f"{a} camera {i} {size} colour {c}" for a, i, c, size in found)
                + f"; in use: {status_msg.get('inUse')}")
    finally:
        stop.set()
        t.join(timeout=2)
        try:
            send_frame(s, 8, struct.pack(">H", 1000))
        except OSError:
            pass
        s.close()


def check_waiting_after() -> str:
    time.sleep(2)
    want = mc.waiting_picture().reshape(-1, 3).mean(axis=0)  # close enough: navy with light text
    apis = [("DirectShow", cv2.CAP_DSHOW)]
    if mc.backend_for_this_pc() == "mf":
        apis.append(("Media Foundation", cv2.CAP_MSMF))
    seen: list = []
    found = selfcheck._find_colour(tuple(float(c) for c in want), apis, seconds_each=8.0, tolerance=30, seen=seen)
    if not found:
        raise RuntimeError(f"waiting picture not shown after the page left. Seen: {seen}")
    return "; ".join(f"{a} camera {i} colour {c}" for a, i, c, _ in found)


def main() -> int:
    out = sys.argv[1] if len(sys.argv) > 1 else "helper-test.json"
    report = {"windows_build": mc.windows_build(), "checks": {}}
    ok = True
    for name, fn in [("refuses_other_sites", check_refusals), ("live_picture", check_live_picture),
                     ("waiting_picture_after", check_waiting_after)]:
        t = time.perf_counter()
        try:
            report["checks"][name] = {"ok": True, "detail": fn()}
        except Exception as e:
            ok = False
            report["checks"][name] = {"ok": False, "detail": f"{type(e).__name__}: {e}",
                                      "trace": traceback.format_exc(limit=6)}
        report["checks"][name]["seconds"] = round(time.perf_counter() - t, 1)
    report["ok"] = ok
    Path(out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
