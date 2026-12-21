"""fal.ai balance and usage: talks to a stand-in fal.ai server that answers like the documented
Platform API (GET /v1/account/billing?expand=credits and GET /v1/models/usage)."""
import datetime as dt
import json
import logging
import socket
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from mirrorcall import fal_account as fa

BILLING_KEY = "billing-key-id:billing-secret-0123456789"      # "Billing" preset: can read, can't run models
FULL_LOOK_KEY = "api-key-id:api-secret-0123456789"           # "API" preset: runs models, can't read billing
READONLY_KEY = "ro-key-id:ro-secret-0123456789"              # can read the balance but not usage


class FakeFal(BaseHTTPRequestHandler):
    balance = 24.5
    mode = "ok"              # ok | 500 | 429 | garbage
    seen = []

    def log_message(self, *a):
        pass

    def _send(self, code, body):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _err(self, code, kind, msg):
        self._send(code, {"error": {"type": kind, "message": msg}})

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        auth = self.headers.get("Authorization", "")
        FakeFal.seen.append((u.path, q, auth))
        if self.mode == "500":
            return self._err(500, "server_error", "boom")
        if self.mode == "429":
            return self._err(429, "rate_limited", "slow down")
        if self.mode == "garbage":
            return self._send(200, b"<html>not json</html>")
        key = auth[4:] if auth.startswith("Key ") else ""
        if key not in (BILLING_KEY, FULL_LOOK_KEY, READONLY_KEY):
            return self._err(401, "authorization_error", f"bad key {key}")
        if u.path == "/v1/account/billing":
            if key == FULL_LOOK_KEY:
                return self._err(403, "authorization_error", "missing billing:usage:read")
            body = {"username": "my-team"}
            if "credits" in q.get("expand", []):
                body["credits"] = {"current_balance": self.balance, "currency": "USD"}
            return self._send(200, body)
        if u.path == "/v1/models/usage":
            if key != BILLING_KEY:
                return self._err(403, "authorization_error", "needs BILLING preset")
            assert q["timeframe"] == ["day"] and set(q["expand"]) == {"time_series", "summary"}
            page = q.get("cursor", ["1"])[0]
            if page == "1":
                return self._send(200, {
                    "time_series": [
                        {"bucket": "2026-12-20T00:00:00+00:00", "results": [
                            {"endpoint_id": "decart/lucy-2-6/realtime", "unit": "seconds", "quantity": 155,
                             "unit_price": 0.02, "cost_total": 3.1, "cost": 3.1, "currency": "USD"}]},
                        {"bucket": "2026-12-19T00:00:00+00:00", "results": [
                            {"endpoint_id": "decart/lucy-2-6/realtime", "unit": "seconds", "quantity": 60,
                             "unit_price": 0.02, "cost_total": 1.2, "cost": 1.2, "currency": "USD"}]}],
                    "summary": [
                        {"endpoint_id": "decart/lucy-2-6/realtime", "unit": "seconds", "quantity": 215,
                         "unit_price": 0.02, "cost_total": 4.3, "cost": 4.3, "currency": "USD"}],
                    "next_cursor": "2", "has_more": True})
            return self._send(200, {
                "time_series": [{"bucket": "2026-12-18T00:00:00+00:00", "results": [
                    {"endpoint_id": "fal-ai/flux/dev", "unit": "image", "quantity": 4, "unit_price": 0.1,
                     "cost_total": 0.32, "currency": "USD"}]},
                                {"bucket": "2026-12-17T00:00:00+00:00", "results": []}],
                "summary": [{"endpoint_id": "fal-ai/flux/dev", "unit": "image", "quantity": 4, "unit_price": 0.1,
                             "cost_total": 0.32, "currency": "USD"}],
                "next_cursor": None, "has_more": False})
        return self._err(404, "not_found", "no such path")


@pytest.fixture
def fal(monkeypatch):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeFal)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(fa, "API_BASE", f"http://127.0.0.1:{srv.server_address[1]}/v1")
    FakeFal.balance, FakeFal.mode, FakeFal.seen = 24.5, "ok", []
    fa.forget_report()
    yield FakeFal
    srv.shutdown()
    fa.forget_report()


def test_balance_and_usage_with_a_billing_key(fal):
    rep = fa.check_account(FULL_LOOK_KEY, BILLING_KEY)
    assert rep.balance.amount == 24.5 and rep.balance.currency == "USD"
    assert not rep.low and not rep.empty and not rep.used_full_look_key
    u = rep.usage
    assert u.total == pytest.approx(4.62)                       # both pages added up
    assert u.per_day == [("2026-12-20", 3.1), ("2026-12-19", 1.2), ("2026-12-18", 0.32)]   # empty days dropped
    assert [(x.model, x.quantity, x.cost) for x in u.per_model] == [
        ("decart/lucy-2-6/realtime", 215, 4.3), ("fal-ai/flux/dev", 4, 0.32)]
    assert all(a == f"Key {BILLING_KEY}" for _, _, a in fal.seen)   # the billing key is used, not the Full Look one
    assert fa.last_report is rep
    assert fa.full_look_minutes_left(24.5) == 20                # $0.02 a second


def test_usage_asks_for_the_last_30_days_including_today(fal):
    fa.get_usage(BILLING_KEY, now=dt.datetime(2026, 12, 21, 20, 0, tzinfo=dt.timezone.utc))
    q = [q for p, q, _ in fal.seen if p == "/v1/models/usage"][0]
    assert q["start"] == ["2026-11-22"] and q["end"] == ["2026-12-22"] and q["timezone"] == ["UTC"]


def test_a_normal_full_look_key_cant_read_billing(fal):
    rep = fa.check_account(FULL_LOOK_KEY, None)
    assert rep.used_full_look_key
    assert rep.balance is None and rep.balance_error.kind == "no_permission"
    assert rep.usage is None and rep.usage_error.kind == "no_permission"
    assert "Billing" in str(rep.balance_error)


def test_a_balance_only_key_still_shows_the_balance(fal):
    rep = fa.check_account(None, READONLY_KEY)
    assert rep.balance.amount == 24.5
    assert rep.usage is None and rep.usage_error.kind == "no_permission"


def test_wrong_key_is_reported_simply_and_asked_only_once(fal):
    rep = fa.check_account(None, "wrong-key-that-fal-does-not-know")
    assert rep.balance_error.kind == "wrong_key" and rep.usage_error.kind == "wrong_key"
    assert "did not accept" in str(rep.balance_error)
    assert len(fal.seen) == 1                                  # no second call with a key fal refused


def test_no_key_at_all(fal):
    rep = fa.check_account(None, None)
    assert rep.balance_error.kind == "no_key" and fal.seen == []


@pytest.mark.parametrize("mode,kind", [("500", "server"), ("429", "rate_limited"), ("garbage", "bad_reply")])
def test_fal_problems_become_plain_messages(fal, mode, kind):
    fal.mode = mode
    rep = fa.check_account(None, BILLING_KEY)
    assert rep.balance_error.kind == kind and rep.usage_error.kind == kind
    assert str(rep.balance_error) == fa.MESSAGES[kind]


def test_no_internet(monkeypatch):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()                                                    # nothing listens here
    monkeypatch.setattr(fa, "API_BASE", f"http://127.0.0.1:{port}/v1")
    rep = fa.check_account(None, BILLING_KEY)
    assert rep.balance_error.kind == "network" and "internet" in str(rep.balance_error)


def test_only_https_leaves_this_computer(monkeypatch):
    monkeypatch.setattr(fa, "API_BASE", "http://api.fal.ai/v1")
    with pytest.raises(fa.FalAccountError):
        fa.get_balance(BILLING_KEY)


def test_low_and_empty_balance(fal):
    fal.balance = 3.0
    rep = fa.check_account(None, BILLING_KEY, with_usage=False)
    assert rep.low and not rep.empty and fa.full_look_minutes_left(3.0) == 2
    fal.balance = 0
    rep = fa.check_account(None, BILLING_KEY, with_usage=False)
    assert rep.low and rep.empty


def test_balance_only_check_keeps_the_spend_already_read(fal):
    fa.check_account(None, BILLING_KEY)
    fal.balance = 10.0
    rep = fa.check_account(None, BILLING_KEY, with_usage=False)
    assert rep.balance.amount == 10.0 and rep.usage is not None and rep.usage.total == pytest.approx(4.62)


def test_keys_never_reach_the_log_or_messages(fal, caplog):
    caplog.set_level(logging.DEBUG)
    reps = [fa.check_account(FULL_LOOK_KEY, None), fa.check_account(None, BILLING_KEY),
            fa.check_account(None, "wrong-key-secret-xyz123")]
    fal.mode = "500"
    reps.append(fa.check_account(None, BILLING_KEY))
    texts = caplog.text + " ".join(str(r.balance_error) + str(r.usage_error) for r in reps)
    for secret in ("api-secret", "billing-secret", "wrong-key-secret"):
        assert secret not in texts


def test_background_check(fal):
    job = fa.BackgroundCheck(None, BILLING_KEY)
    t0 = time.time()
    while not job.done and time.time() - t0 < 10:
        time.sleep(0.02)
    assert job.done and job.result.balance.amount == 24.5


class MemStore:
    def __init__(self):
        self.files = {}

    def write(self, path, data):
        self.files[path] = b"enc:" + data[::-1]

    def read(self, path):
        return self.files[path][4:][::-1]


def test_billing_key_storage(tmp_path):
    store = MemStore()
    with pytest.raises(ValueError):
        fa.save_billing_key("short", store, tmp_path)
    with pytest.raises(ValueError):
        fa.save_billing_key("has spaces in it 123", store, tmp_path)
    fa.save_billing_key("  " + BILLING_KEY + "\n", store, tmp_path)
    p = tmp_path / fa.BILLING_KEY_FILE
    p.write_bytes(store.files[p])
    assert BILLING_KEY.encode() not in p.read_bytes()
    assert fa.load_billing_key(store, tmp_path) == BILLING_KEY


def test_billing_key_is_encrypted_on_disk(tmp_path):
    pytest.importorskip("cryptography")
    from mirrorcall.secure_store import SecureStore
    from cryptography.fernet import Fernet
    store = SecureStore(Fernet.generate_key())
    fa.save_billing_key(BILLING_KEY, store, tmp_path)
    raw = (tmp_path / fa.BILLING_KEY_FILE).read_bytes()
    assert BILLING_KEY.encode() not in raw
    assert fa.load_billing_key(store, tmp_path) == BILLING_KEY
    assert fa.load_billing_key(SecureStore(Fernet.generate_key()), tmp_path) is None   # other account: unreadable
    fa.forget_billing_key(tmp_path)
    assert not (tmp_path / fa.BILLING_KEY_FILE).exists() and fa.load_billing_key(store, tmp_path) is None


# ---------- what people see ----------
def test_page_text(fal):
    pytest.importorskip("PySide6")
    from mirrorcall.ui.falaccount import describe
    assert "Save your fal.ai key" in describe(None, False, False, False)[0]
    assert "Checking" in describe(None, True, True, False)[0]

    top, usage, help_needed = describe(fa.check_account(FULL_LOOK_KEY, None), False, True, False)
    assert help_needed and "can't be shown" in top and usage == ""

    top, usage, help_needed = describe(fa.check_account(FULL_LOOK_KEY, BILLING_KEY), False, True, True)
    assert "$24.50" in top and "about 20 minutes of Full Look" in top and not help_needed
    assert "Running low" not in top
    assert "Last 30 days: <b>$4.62</b> spent" in usage and "20 Dec $3.10" in usage
    assert "Full Look (Lucy 2.6): 3 min 35 s - $4.30" in usage and "fal-ai/flux/dev: 4 image - $0.32" in usage

    fal.balance = 2.0
    top, _, _ = describe(fa.check_account(None, BILLING_KEY), False, True, True)
    assert "Running low" in top
    fal.balance = 0.0
    top, _, _ = describe(fa.check_account(None, BILLING_KEY), False, True, True)
    assert "empty" in top

    top, _, _ = describe(fa.check_account(None, "not-a-real-key-123456"), False, True, True)
    assert "did not accept your billing key" in top

    fal.balance = 24.5
    top, usage, _ = describe(fa.check_account(None, READONLY_KEY), False, True, True)
    assert "$24.50" in top and "needs a key with the <b>Billing</b> preset" in usage

    fal.mode = "500"
    top, _, _ = describe(fa.check_account(None, BILLING_KEY), False, True, True)
    assert "had a problem" in top


def _wait(app, cond, s=10):
    t0 = time.time()
    while not cond() and time.time() - t0 < s:
        app.processEvents()
        time.sleep(0.02)
    app.processEvents()


def test_upgrades_page_box(fal, monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from mirrorcall.engines import full_look
    from mirrorcall.ui.state import AppState
    from mirrorcall.ui.upgradespage import UpgradesPage
    app = QApplication.instance() or QApplication([])
    monkeypatch.delenv("FAL_API_KEY", raising=False)
    monkeypatch.delenv("MIRRORCALL_FULLLOOK_PLATFORM", raising=False)
    monkeypatch.setattr(full_look, "store_path", lambda root=None: tmp_path / "full_look.json")
    monkeypatch.setattr(full_look, "key_path", lambda root=None: tmp_path / "decart_key.txt")
    monkeypatch.setattr(fa, "_billing_path", lambda root=None: tmp_path / fa.BILLING_KEY_FILE)
    full_look.set_platform("fal")
    full_look.save_key(FULL_LOOK_KEY)
    st = AppState()
    st._gpus = []
    page = UpgradesPage(st, lambda: None)
    opened = []
    page.open_url = opened.append
    box = page.fal_box
    page.show()                                                  # opening the page reads the account
    try:
        assert box.isVisible()
        _wait(app, lambda: box._job is None and fa.last_report is not None)
        assert box.help_lbl.isVisible() and "Billing" in box.help_lbl.text()
        assert not box.key_forget.isVisible()

        box.key_edit.setText("too short")
        box.key_save.click()
        assert "does not look like" in box.key_msg.text()

        box.key_edit.setText(BILLING_KEY)
        box.key_save.click()
        assert box.key_edit.text() == ""                         # the key is not left on screen
        _wait(app, lambda: box._job is None)
        assert "$24.50" in box.balance_lbl.text() and "$4.62" in box.usage_lbl.text()
        assert not box.help_lbl.isVisible() and box.key_forget.isVisible()
        assert BILLING_KEY not in box.balance_lbl.text() + box.usage_lbl.text()
        assert (tmp_path / fa.BILLING_KEY_FILE).exists()
        assert BILLING_KEY.encode() not in (tmp_path / fa.BILLING_KEY_FILE).read_bytes()

        fal.balance = 1.0
        box.refresh_btn.click()
        _wait(app, lambda: box._job is None)
        assert "Running low" in box.balance_lbl.text()

        box.credit_btn.click()
        assert opened == [fa.BILLING_PAGE]

        box.key_forget.click()
        _wait(app, lambda: box._job is None)
        assert fa.load_billing_key() is None and box.help_lbl.isVisible()

        page.platform_box.setCurrentIndex(page._platform_ids.index("decart"))
        assert not box.isVisible()                               # only for fal.ai
    finally:
        page.close()
        (st.settings.extra or {}).pop("engine_tests", None)
        st.settings.look_mode = "swap"
        st.settings.save()


def test_live_session_shows_the_balance(fal, monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    from types import SimpleNamespace
    from PySide6.QtWidgets import QApplication
    from mirrorcall.engines import full_look
    from mirrorcall.ui.pages import LivePage
    from mirrorcall.ui.state import AppState
    app = QApplication.instance() or QApplication([])
    monkeypatch.delenv("FAL_API_KEY", raising=False)
    monkeypatch.setattr(full_look, "store_path", lambda root=None: tmp_path / "full_look.json")
    monkeypatch.setattr(fa, "_billing_path", lambda root=None: tmp_path / fa.BILLING_KEY_FILE)
    full_look.save_key(FULL_LOOK_KEY, platform="fal")
    fa.save_billing_key(BILLING_KEY)
    st = AppState()
    st._gpus = []
    page = LivePage(st, lambda: None)
    try:
        other = SimpleNamespace(_engine=SimpleNamespace(name="cloud_swap"))
        assert page._fal_balance(other) == ""
        p = SimpleNamespace(_engine=SimpleNamespace(name="full_look", platform="fal"))
        page._fal_balance(p)                                     # starts the background read
        _wait(app, lambda: fa.last_report is not None)
        assert "fal.ai balance: $24.50 (about 20 min of Full Look)" in page._fal_balance(p)
        fal.balance = 2.0
        page._fal_next = 0
        page._fal_balance(p)
        _wait(app, lambda: fa.last_report.balance.amount == 2.0)
        assert "running low" in page._fal_balance(p)
        n = len(fal.seen)
        for _ in range(5):
            page._fal_balance(p)                                 # not asked again before 5 minutes
        assert len(fal.seen) == n
    finally:
        page.timer.stop()
        page.close()
