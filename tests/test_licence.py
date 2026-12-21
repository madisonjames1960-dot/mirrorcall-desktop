"""Licence keys: made on the seller's server, checked by the app, one computer per key."""
import asyncio
import base64
import json
import time

import pytest
from aiohttp.test_utils import TestClient, TestServer
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from callserver import licence_keys as lk
from callserver import server as cs
from mirrorcall import licence

HOST_KEY = "test-host-key-0123456789"
PASSWORD = "a-long-key-maker-password"
SIGNING = Ed25519PrivateKey.generate()
SIGNING_B64 = base64.urlsafe_b64encode(SIGNING.private_bytes_raw()).decode().rstrip("=")
PUBLIC_B64 = base64.urlsafe_b64encode(SIGNING.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode()


@pytest.fixture(autouse=True)
def test_key(monkeypatch):
    monkeypatch.setattr(licence, "PUBLIC_KEY_B64", PUBLIC_B64)


@pytest.fixture
def root(tmp_path):
    return tmp_path


def make(code=None, days=365, name="Tola", now=None):
    return lk.make_key(SIGNING, name, code or licence.computer_code(), days, now=now)


# ---------- computer code ----------
def test_computer_code_is_stable_and_readable():
    c = licence.computer_code()
    assert c == licence.computer_code()
    assert len(c) == 19 and c.count("-") == 3
    assert all(ch in licence._CODE_ALPHABET for ch in c.replace("-", ""))


def test_different_machines_get_different_codes():
    assert licence._to_code("win:aaaa") != licence._to_code("win:bbbb")


# ---------- keys ----------
def test_key_works_on_its_computer():
    key, p = make()
    lic = licence.check_key(key)
    assert lic.name == "Tola" and lic.key_id == p["i"] and lic.days_left(time.time()) in (364, 365)


def test_key_from_another_computer_is_refused():
    key, _ = make(code=licence._to_code("win:someone-else"))
    with pytest.raises(licence.LicenceError, match="another computer"):
        licence.check_key(key)


def test_changed_key_is_refused():
    key, _ = make()
    head, body, sig = key.split(".")
    d = json.loads(licence._unb64(body))
    d["e"] = 0                                                      # try to remove the end date
    forged = base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")
    with pytest.raises(licence.LicenceError, match="not valid"):
        licence.check_key(f"{head}.{forged}.{sig}")


def test_key_signed_by_someone_else_is_refused():
    other = Ed25519PrivateKey.generate()
    key, _ = lk.make_key(other, "X", licence.computer_code(), 365)
    with pytest.raises(licence.LicenceError, match="not valid"):
        licence.check_key(key)


def test_rubbish_is_refused():
    for bad in ("", "hello", "MCK1.abc", "MCK1.a.b"):
        with pytest.raises(licence.LicenceError):
            licence.check_key(bad)


def test_spaces_from_whatsapp_are_ignored():
    key, _ = make()
    messy = " " + key[:40] + "\n" + key[40:90] + "  " + key[90:] + "\n"
    assert licence.check_key(messy).name == "Tola"


def test_expired_and_no_end_keys():
    key, _ = make(days=30, now=time.time() - 40 * 86400)
    with pytest.raises(licence.LicenceError, match="ended on"):
        licence.check_key(key)
    key, _ = make(days=0, now=time.time() - 4000 * 86400)
    lic = licence.check_key(key)
    assert lic.ends == 0 and lic.ends_text() == "no end date" and lic.days_left(time.time()) is None


def test_app_without_public_key_refuses_everything(monkeypatch):
    monkeypatch.setattr(licence, "PUBLIC_KEY_B64", "REPLACED_AT_RELEASE")
    key, _ = make()
    with pytest.raises(licence.LicenceError, match="no key checker"):
        licence.check_key(key)


# ---------- saving, blocking, clock ----------
def test_activate_then_current(root):
    with pytest.raises(licence.LicenceError):
        licence.current(root)                                       # nothing saved yet
    key, _ = make()
    licence.activate(key, root)
    assert licence.current(root).name == "Tola"
    licence.forget(root)
    with pytest.raises(licence.LicenceError):
        licence.current(root)


def test_wrong_key_is_not_saved(root):
    key, _ = make(code=licence._to_code("win:other"))
    with pytest.raises(licence.LicenceError):
        licence.activate(key, root)
    assert "key" not in licence.load_state(root)


def test_blocked_by_server_stops_and_stays_blocked(root):
    key, _ = make()
    lic = licence.activate(key, root)
    assert licence.apply_server_answer(lic, None, root) is None    # offline: keep going
    reason = licence.apply_server_answer(lic, {"blocked": True, "time": time.time()}, root)
    assert "switched off" in reason
    with pytest.raises(licence.LicenceError, match="switched off"):
        licence.current(root)
    with pytest.raises(licence.LicenceError, match="switched off"):
        licence.activate(key, root)                                 # pasting it again doesn't help


def test_server_date_wins_over_a_turned_back_clock(root):
    now = time.time()
    key, _ = make(days=30, now=now - 20 * 86400)                    # 10 days left by the PC clock
    lic = licence.activate(key, root, now=now - 25 * 86400 + 6 * 86400)
    reason = licence.apply_server_answer(lic, {"blocked": False, "time": now + 15 * 86400}, root, now=now)
    assert "ended on" in reason                                     # the server says it's later
    with pytest.raises(licence.LicenceError):
        licence.current(root, now=now)


def test_clock_moved_far_back_is_caught(root):
    now = time.time()
    key, _ = make(days=365)
    licence.activate(key, root, now=now)
    with pytest.raises(licence.LicenceError, match="date looks wrong"):
        licence.current(root, now=now - 10 * 86400)
    assert licence.current(root, now=now - 3600).name == "Tola"     # small changes are fine


def test_background_check_calls_stop_only_when_needed(root):
    key, _ = make()
    lic = licence.activate(key, root)
    got = []
    licence.check_online_in_background(lic, got.append, ask=lambda kid: None, root=root).join(5)
    licence.check_online_in_background(lic, got.append, ask=lambda kid: {"blocked": False, "time": time.time()},
                                       root=root).join(5)
    assert got == []
    licence.check_online_in_background(lic, got.append, ask=lambda kid: {"blocked": True, "time": time.time()},
                                       root=root).join(5)
    assert len(got) == 1 and "switched off" in got[0]


def test_ask_server_offline_returns_none():
    assert licence.ask_server("KABCDEFG", server="http://127.0.0.1:9", timeout=2) is None


def test_whatsapp_link():
    link = licence.whatsapp_link("ABCD-EFGH-JKLM-NPQR")
    assert link.startswith("https://wa.me/") and "ABCD-EFGH-JKLM-NPQR" in link


# ---------- seller's server ----------
def run(coro):
    return asyncio.run(coro)


async def _client(maker):
    c = TestClient(TestServer(cs.build_app(HOST_KEY, keymaker=maker)))
    await c.start_server()
    return c


def test_key_maker_makes_keys_the_app_accepts():
    async def go():
        c = await _client(lk.KeyMaker(SIGNING_B64, PASSWORD))
        try:
            r = await c.get("/keys")
            assert r.status == 200 and "Key Maker" in await r.text()
            body = {"name": "Acme – Tola", "code": licence.computer_code().lower(), "days": "90"}
            r = await c.post("/api/keys", json=body, headers={"X-Licence-Password": PASSWORD})
            assert r.status == 200
            d = await r.json()
            lic = licence.check_key(d["key"])
            assert lic.key_id == d["id"] and lic.name == "Acme – Tola" and lic.days_left(time.time()) in (89, 90)
        finally:
            await c.close()
    run(go())


def test_key_maker_checks_password_and_input():
    async def go():
        c = await _client(lk.KeyMaker(SIGNING_B64, PASSWORD))
        try:
            good = {"name": "Tola", "code": licence.computer_code(), "days": "365"}
            r = await c.post("/api/keys", json=good)
            assert r.status == 403
            r = await c.post("/api/keys", json={**good, "code": "SHORT"}, headers={"X-Licence-Password": PASSWORD})
            assert r.status == 400 and "16 letters" in (await r.json())["error"]
            r = await c.post("/api/keys", json={**good, "name": "  "}, headers={"X-Licence-Password": PASSWORD})
            assert r.status == 400
            r = await c.post("/api/keys", json={**good, "days": "9999"}, headers={"X-Licence-Password": PASSWORD})
            assert r.status == 400
            for _ in range(lk.FAILS_PER_HOUR - 1):
                await c.post("/api/keys", json=good, headers={"X-Licence-Password": "wrong"})
            r = await c.post("/api/keys", json=good, headers={"X-Licence-Password": PASSWORD})
            assert r.status == 429                                  # locked out after too many guesses
        finally:
            await c.close()
    run(go())


def test_key_maker_off_until_set_up():
    async def go():
        for maker in (lk.KeyMaker("", PASSWORD), lk.KeyMaker(SIGNING_B64, "short"), lk.KeyMaker("rubbish", PASSWORD)):
            c = await _client(maker)
            try:
                r = await c.post("/api/keys", json={}, headers={"X-Licence-Password": PASSWORD})
                assert r.status == 503
            finally:
                await c.close()
    run(go())


def test_block_list_check(monkeypatch):
    monkeypatch.setenv("MIRRORCALL_BLOCKED_KEYS", "KAAAAAAA, kbbbbbbb")

    async def go():
        c = await _client(lk.KeyMaker("", ""))
        try:
            for kid, want in (("KAAAAAAA", True), ("KBBBBBBB", True), ("KCCCCCCC", False), ("", False)):
                d = await (await c.get(f"/api/licence/check?id={kid}")).json()
                assert d["blocked"] is want and abs(d["time"] - time.time()) < 60
        finally:
            await c.close()
    run(go())


def test_calls_still_work_with_key_maker():
    async def go():
        c = await _client(lk.KeyMaker(SIGNING_B64, PASSWORD))
        try:
            r = await c.post("/api/rooms", json={"name": "Ilias"}, headers={"X-Host-Key": HOST_KEY})
            assert r.status == 200
            r = await c.post("/api/keys", json={"name": "x", "code": licence.computer_code(), "days": "30"},
                             headers={"X-Licence-Password": HOST_KEY})
            assert r.status == 403                                  # the host key can't make licence keys
        finally:
            await c.close()
    run(go())


# ---------- Activate screen ----------
def test_activate_screen():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from mirrorcall.ui.activate import ActivateDialog
    licence.forget()
    dlg = ActivateDialog("This key ended on 1 Jan 2026. Ask for a new key.")
    assert dlg.code_lbl.text() == licence.computer_code() and dlg.reason_lbl.isVisibleTo(dlg)
    dlg.copy_code()
    assert app.clipboard().text() == licence.computer_code()
    dlg.key_edit.setPlainText("nonsense")
    dlg.try_activate()
    assert "not a MirrorCall key" in dlg.msg_lbl.text() and dlg.lic is None
    key, _ = make()
    dlg.key_edit.setPlainText(key)
    dlg.try_activate()
    assert dlg.lic is not None and dlg.result() == dlg.DialogCode.Accepted
    assert licence.current().name == "Tola"

    from mirrorcall.ui.pages import SettingsPage
    assert "Tola" in SettingsPage.licence_text()
    licence.forget()
    assert "No working key" in SettingsPage.licence_text()
