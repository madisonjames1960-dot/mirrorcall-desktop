"""Signing in with a mirrorcall.site account, and Full Look on the account's minutes.

A small stand-in for the website's API runs on this machine (same answers as api/auth.js and
api/studio.js). tools/account_e2e is the same flow against the real website code.
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from mirrorcall import account
from mirrorcall.engines import full_look
from mirrorcall.engines.base import EngineUnavailable
from mirrorcall.engines.minutes import MinutesBackend

PW = "Correct-horse-9"


class FakeSite:
    def __init__(self):
        self.users = {"ada@test.dev": {"status": "approved", "balance": 300},
                      "pen@test.dev": {"status": "pending", "balance": 0}}
        self.tokens = {}
        self.live = {}
        self.used = 0
        self.seen_headers = []
        self.busy_once = False
        self.elsewhere = False
        self.starts = []
        self.prices = {"ok": True, "prices": {"currency": "NGN", "packs": [
            {"name": "Starter", "minutes": 30, "bonus": 0, "price": 45000},
            {"name": "Standard", "minutes": 50, "bonus": 10, "price": 90000}], "customRate": 2000, "note": ""},
            "contact": {"whatsapp": "2348144688722", "telegram": "Brainjr2020"}}
        site = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, body):
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _user(self):
                if self.headers.get("X-MirrorCall-App") != "1" or self.headers.get("Origin") or self.headers.get("Cookie"):
                    return None
                a = self.headers.get("Authorization", "")
                return site.tokens.get(a[7:]) if a.startswith("Bearer ") else None

            def _pub(self, email):
                u = site.users[email]
                return {"email": email, "name": email.split("@")[0], "status": u["status"],
                        "balanceSeconds": u["balance"], "role": "customer"}

            def do_GET(self):
                site.seen_headers.append(dict(self.headers))
                if self.path.startswith("/api/prices"):
                    return self._send(200, site.prices) if site.prices else self._send(503, {"ok": False})
                email = self._user()
                self._send(200, {"ok": True, "user": self._pub(email) if email else None})

            def do_POST(self):
                site.seen_headers.append(dict(self.headers))
                b = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                a = b.get("action")
                if self.path == "/api/auth" and a == "appLogin":
                    if b.get("email") not in site.users or b.get("password") != PW:
                        return self._send(401, {"ok": False, "error": "Email or password is not correct."})
                    t = "mca_" + "t" * 30 + str(len(site.tokens))
                    site.tokens[t] = b["email"]
                    return self._send(200, {"ok": True, "token": t, "user": self._pub(b["email"])})
                email = self._user()
                if self.path == "/api/auth" and a == "appLogout":
                    site.tokens = {k: v for k, v in site.tokens.items() if k != self.headers["Authorization"][7:]}
                    return self._send(200, {"ok": True})
                if not email:
                    return self._send(401, {"ok": False, "error": "Please sign in."})
                u = site.users[email]
                if u["status"] != "approved":
                    return self._send(403, {"ok": False, "error": "Your account is paused. Please message the owner."})
                if a == "state":
                    return self._send(200, {"ok": True, "ready": True, "balanceSeconds": u["balance"],
                                            "liveElsewhere": site.elsewhere})
                if a == "start":
                    site.starts.append(b)
                    if site.busy_once and not b.get("takeover"):
                        site.busy_once = False
                        return self._send(409, {"ok": False, "busy": True, "error": "Full Look is already on."})
                    site.live = {"id": "s1", "email": email}
                    return self._send(200, {"ok": True, "sessionId": "s1", "temporaryApiKey": "tk-fake123456",
                                            "model": "x2.2-flash" if b.get("quality") == "smooth" else "x2.2",
                                            "balanceSeconds": u["balance"], "warnAtSeconds": [120, 30]})
                if a == "beat":
                    u["balance"] = max(0, 300 - site.used)
                    return self._send(200, {"ok": True, "stop": u["balance"] <= 0,
                                            "reason": "minutes" if u["balance"] <= 0 else "",
                                            "balanceSeconds": u["balance"]})
                if a == "stop":
                    site.live = {}
                    return self._send(200, {"ok": True, "balanceSeconds": u["balance"], "usedSeconds": site.used})
                self._send(400, {"ok": False, "error": "Unknown request."})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


@pytest.fixture
def site(tmp_path, monkeypatch):
    s = FakeSite()
    monkeypatch.setenv("MIRRORCALL_SITE", s.url)
    monkeypatch.setenv("MIRRORCALL_HOME", str(tmp_path))
    yield s
    s.httpd.shutdown()


def test_sign_in_wrong_password(site, tmp_path):
    with pytest.raises(account.AccountError) as e:
        account.sign_in("ada@test.dev", "nope", root=tmp_path)
    assert "not correct" in str(e.value)
    assert not account.signed_in(tmp_path)


def test_sign_in_and_access(site, tmp_path):
    u = account.sign_in("ada@test.dev", PW, root=tmp_path)
    assert u.approved and u.balance_seconds == 300
    assert account.signed_in(tmp_path)
    raw = (tmp_path / account.TOKEN_FILE).read_bytes()
    assert b"mca_" not in raw                                   # the token is kept encrypted
    assert account.check_access(tmp_path).email == "ada@test.dev"
    h = {k.lower(): v for k, v in site.seen_headers[-1].items()}
    assert h.get("x-mirrorcall-app") == "1" and "origin" not in h and "cookie" not in h


def test_pending_and_paused(site, tmp_path):
    u = account.sign_in("pen@test.dev", PW, root=tmp_path)
    assert not u.approved and "waiting" in u.why_not()
    with pytest.raises(account.AccountError) as e:
        account.check_access(tmp_path)
    assert "waiting" in str(e.value)
    site.users["pen@test.dev"]["status"] = "blocked"
    with pytest.raises(account.AccountError) as e:
        account.check_access(tmp_path)
    assert "paused" in str(e.value)


def test_signed_out_by_site(site, tmp_path):
    account.sign_in("ada@test.dev", PW, root=tmp_path)
    site.tokens.clear()                                         # e.g. the owner reset the password
    with pytest.raises(account.AccountError) as e:
        account.check_access(tmp_path)
    assert e.value.signed_out and not account.signed_in(tmp_path)


def test_offline_grace(site, tmp_path, monkeypatch):
    account.sign_in("ada@test.dev", PW, root=tmp_path)
    monkeypatch.setenv("MIRRORCALL_SITE", "http://127.0.0.1:9")    # nothing listens there
    assert account.check_access(tmp_path, timeout=2).email == "ada@test.dev"
    later = time.time() + (account.OFFLINE_DAYS + 1) * 86400
    with pytest.raises(account.NoAnswer):
        account.check_access(tmp_path, timeout=2, now=later)


def test_sign_out(site, tmp_path):
    account.sign_in("ada@test.dev", PW, root=tmp_path)
    account.sign_out(tmp_path)
    assert not account.signed_in(tmp_path) and not site.tokens


def test_watcher_stops_when_paused(site, tmp_path):
    account.sign_in("ada@test.dev", PW, root=tmp_path)
    got = []
    site.users["ada@test.dev"]["status"] = "blocked"
    t = account.watch_in_background(got.append, every_s=0.05, check=lambda: account.check_access(tmp_path))
    t.join(5)
    assert got and "paused" in got[0]


class FakeXmax:
    made = []

    def __init__(self, key, ref, on_frame, on_tick, on_state, on_error, model=""):
        self.key, self.model, self.on_frame = key, model, on_frame
        self.closed = False
        FakeXmax.made.append(self)

    def start(self, timeout):
        self.on_frame(np.zeros((720, 1280, 3), np.uint8))

    def send(self, rgb):
        pass

    def close(self):
        self.closed = True


def test_minutes_backend(site, tmp_path):
    account.sign_in("ada@test.dev", PW, root=tmp_path)
    errors = []
    b = MinutesBackend(account.load_token(tmp_path), b"jpeg", lambda f: None, lambda s: None, lambda s: None,
                       errors.append, xmax_factory=FakeXmax, beat_s=0.05)
    b.start(5)
    x = FakeXmax.made[-1]
    assert x.key == "tk-fake123456" and x.model == "x2.2"      # Xmax gets the website's short-lived key only
    site.used = 40
    time.sleep(0.3)
    assert b.balance_seconds == 260 and not errors
    site.used = 300                                             # minutes used up
    time.sleep(0.3)
    assert errors and "run out" in errors[0]
    b.close()
    assert x.closed and site.live == {} and b.used_seconds == 300


def test_minutes_takes_over_a_busy_account(site, tmp_path):
    account.sign_in("ada@test.dev", PW, root=tmp_path)
    site.busy_once = True
    b = MinutesBackend(account.load_token(tmp_path), b"jpeg", lambda f: None, lambda s: None, lambda s: None,
                       lambda e: None, xmax_factory=FakeXmax, beat_s=5)
    b.start(5)
    assert site.live.get("id") == "s1"
    b.close()


def test_minutes_refused_when_paused(site, tmp_path):
    account.sign_in("ada@test.dev", PW, root=tmp_path)
    site.users["ada@test.dev"]["status"] = "blocked"
    b = MinutesBackend(account.load_token(tmp_path), b"jpeg", lambda f: None, lambda s: None, lambda s: None,
                       lambda e: None, xmax_factory=FakeXmax)
    with pytest.raises(EngineUnavailable) as e:
        b.start(5)
    assert "paused" in str(e.value)


def test_full_look_platform(site, tmp_path):
    assert "minutes" in full_look.PLATFORMS
    full_look.set_platform("minutes", tmp_path)
    assert full_look.load_key(tmp_path) is None
    with pytest.raises(ValueError):
        full_look.save_key("some-key-1234567", tmp_path)
    account.sign_in("ada@test.dev", PW, root=tmp_path)
    assert full_look.load_key(tmp_path, platform="minutes", ).startswith("mca_")
    full_look.set_platform("xmax", tmp_path)                    # your own Xmax key still works as before
    full_look.save_key("xmax-own-key-123456", tmp_path)
    assert full_look.load_key(tmp_path) == "xmax-own-key-123456"


def test_activate_screen_sign_in(site, monkeypatch):
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from mirrorcall.ui.activate import ActivateDialog, current_access
    from mirrorcall import licence
    licence.forget()
    account.sign_out(tell_site=False)
    acc, why = current_access(timeout=3)
    assert acc is None
    dlg = ActivateDialog("")
    dlg.signin.email_edit.setText("pen@test.dev")
    dlg.signin.pw_edit.setText(PW)
    dlg.signin.try_sign_in()
    assert "waiting" in dlg.signin.msg_lbl.text() and dlg.access is None
    dlg.signin.email_edit.setText("ada@test.dev")
    dlg.signin.pw_edit.setText(PW)
    dlg.signin.try_sign_in()
    assert dlg.access is not None and dlg.access.kind == "account" and dlg.result() == dlg.DialogCode.Accepted
    assert full_look.current_platform() == "minutes"
    acc, why = current_access(timeout=3)
    assert acc is not None and acc.kind == "account"
    from mirrorcall.ui.pages import SettingsPage
    assert "ada" in SettingsPage.account_text() and "approved" in SettingsPage.account_text()
    account.sign_out()
    full_look.set_platform("xmax")
