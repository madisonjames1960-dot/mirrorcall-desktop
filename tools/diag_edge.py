"""Diagnostic only (not shipped): starts Edge/Chrome the way MirrorCall 0.6.0 does and reports what happens."""
import http.server, json, os, subprocess, sys, tempfile, threading, time

pinged = []
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/ping"):
            pinged.append(time.time())
        body = b"<script>fetch('/ping')</script>ok"
        self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass

srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_address[1]}/page.html"
exe, mode = sys.argv[1], sys.argv[2:]
prof = tempfile.mkdtemp(prefix="mirrorcall-xmax-")
flags = mode + [f"--user-data-dir={prof}", "--no-first-run", "--no-default-browser-check", "--disable-extensions",
                "--disable-sync", "--disable-default-apps", "--mute-audio", "--disable-background-networking",
                "--disable-component-update", "--no-pings", "--autoplay-policy=no-user-gesture-required",
                "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
                "--disable-backgrounding-occluded-windows", "--enable-logging=stderr", "--v=0",
                "--window-size=1280,720", url]
err = open(os.path.join(tempfile.gettempdir(), "diag-err.txt"), "wb")
t0 = time.time()
p = subprocess.Popen([exe] + flags, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err,
                     creationflags=0x08000000 if sys.platform == "win32" else 0)
exit_at = None
while time.time() - t0 < 20 and not pinged:
    if exit_at is None and p.poll() is not None:
        exit_at = time.time() - t0
    time.sleep(0.1)
import psutil
others = [q.pid for q in psutil.process_iter(["cmdline"]) if any(os.path.basename(prof) in (a or "") for a in (q.info["cmdline"] or []))]
print(json.dumps({"mode": mode, "first_process_exited_after_s": exit_at, "exit_code": p.poll(),
                  "page_opened_after_s": round(pinged[0] - t0, 1) if pinged else None,
                  "other_browser_processes_with_our_profile": len(others)}))
err.close()
txt = open(err.name, encoding="utf-8", errors="replace").read().splitlines()
for ln in [l for l in txt if "ERROR" in l or "FATAL" in l or "olicy" in l][-8:]:
    print("   ", ln[:300])
for q in psutil.process_iter(["cmdline"]):
    try:
        if any(os.path.basename(prof) in (a or "") for a in (q.info["cmdline"] or [])): q.kill()
    except Exception: pass
p.kill() if p.poll() is None else None
