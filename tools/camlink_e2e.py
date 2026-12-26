"""End-to-end test: the website's MirrorCall Camera link in a real Edge, into the real helper.

    python tools/camlink_e2e.py result.json

Serves tools/camlink-web over HTTPS on this machine and makes Edge believe it is the test copy of the
website (https://mirrorcall-camtest.vercel.app), one of the addresses the helper accepts. The page
runs the website's own camlink.js, which sends a coloured picture; the test then opens
"MirrorCall Camera" like a call app and checks that colour comes out. The helper must be running.
Edge's question "allow this site to reach apps on this device" can't be answered on a build machine,
so that check is switched off here (the person sees it once on their own PC).
"""
from __future__ import annotations

import hashlib
import http.server
import json
import ssl
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

import cv2  # noqa: E402

from mirrorcall import mirror_camera as mc  # noqa: E402
from mirrorcall import selfcheck  # noqa: E402

WEB = ROOT / "camlink-web"
HOST = "mirrorcall-camtest.vercel.app"
PORT = 8443
CSP = ("default-src 'self'; script-src 'self' blob:; connect-src 'self' ws://127.0.0.1:47823; "
       "worker-src 'self' blob:; media-src 'self' blob: mediastream:; img-src 'self' data: blob:")


def make_cert(folder: Path) -> tuple[Path, Path]:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    import datetime

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, HOST)])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName(HOST)]), critical=False)
            .sign(key, hashes.SHA256()))
    c, k = folder / "cert.pem", folder / "key.pem"
    c.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    k.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                    serialization.NoEncryption()))
    return c, k


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(WEB), **kw)

    def end_headers(self):
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def guess_type(self, path):
        return "text/javascript" if str(path).endswith(".js") else super().guess_type(path)

    def log_message(self, *a):
        pass


def main() -> int:
    out = sys.argv[1] if len(sys.argv) > 1 else "camlink-e2e.json"
    report: dict = {"files": {p.name: hashlib.sha1(p.read_bytes()).hexdigest() for p in WEB.rglob("*.*")
                              if p.suffix in (".js", ".html")}, "checks": {}}
    tmp = Path("camlink-tmp")
    tmp.mkdir(exist_ok=True)
    cert, key = make_cert(tmp)
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    from playwright.sync_api import sync_playwright

    ok = True
    t0 = time.perf_counter()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True, args=[
                f"--host-resolver-rules=MAP {HOST} 127.0.0.1:{PORT}",
                "--ignore-certificate-errors",
                "--disable-features=LocalNetworkAccessChecks,PrivateNetworkAccessSendPreflights,"
                "PrivateNetworkAccessRespectPreflightResults,BlockInsecurePrivateNetworkRequests",
            ])
            page = browser.new_page()
            logs: list[str] = []
            page.on("console", lambda m: logs.append(f"{m.type}: {m.text}"))
            page.goto(f"https://{HOST}/camtest.html")
            # Polled from here: the page's own CSP (no eval) is kept, so wait_for_function can't be used.
            deadline = time.time() + 30
            while (page.evaluate("() => (window.camState || {}).state") or "") != "live":
                if time.time() > deadline:
                    raise RuntimeError(f"page never went live: {page.evaluate('() => window.camState || null')}; logs {logs[-10:]}")
                time.sleep(0.5)
            time.sleep(2)
            apis = [("DirectShow", cv2.CAP_DSHOW)] + ([("Media Foundation", cv2.CAP_MSMF)] if mc.backend_for_this_pc() == "mf" else [])
            seen: list = []
            found = selfcheck._find_colour((40, 200, 120), apis, seen=seen)
            missing = [a for a, _ in apis if a not in {f[0] for f in found}]
            if missing:
                time.sleep(2)
                found += selfcheck._find_colour((40, 200, 120), [x for x in apis if x[0] in missing], seconds_each=12.0, seen=seen)
                missing = [a for a, _ in apis if a not in {f[0] for f in found}]
            state = page.evaluate("() => window.camState")
            sent = page.evaluate("() => window.camSent || 0")
            if missing or not found:
                raise RuntimeError(f"website picture not seen through {missing or 'any camera'}; found {found}; seen {seen}; page {state}; logs {logs[-10:]}")
            dshow = [f for f in found if f[0] == "DirectShow"]
            if dshow and max(abs(x - y) for x, y in zip(dshow[0][2], (40, 200, 120))) > 12:
                raise RuntimeError(f"colours off through DirectShow: {dshow}")
            report["checks"]["website_to_camera"] = {
                "ok": True,
                "detail": f"Edge page (camlink.js) state {state.get('state')}, in use {state.get('inUse')}, "
                          f"{sent} pictures sent; " + "; ".join(f"{a} camera {i} {s} colour {c}" for a, i, c, s in found)}
            browser.close()
    except Exception as e:
        ok = False
        report["checks"]["website_to_camera"] = {"ok": False, "detail": f"{type(e).__name__}: {e}",
                                                 "trace": traceback.format_exc(limit=6)}
    report["checks"]["website_to_camera"]["seconds"] = round(time.perf_counter() - t0, 1)
    httpd.shutdown()
    report["ok"] = ok
    Path(out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
