"""One-click "Start call": server helper, encrypted host key, and the button flow end to end."""
import asyncio
import socket
import threading
import time
import urllib.parse

import pytest
from aiohttp import web

from callserver import server as cs
from mirrorcall import calls

KEY = "desktop-test-host-key-0123456789"


@pytest.fixture(scope="module")
def live_server():
    """A real call server on a free local port, running in a background thread."""
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    loop = asyncio.new_event_loop()
    runner_box = {}

    def run():
        asyncio.set_event_loop(loop)
        runner = web.AppRunner(cs.build_app(KEY))
        loop.run_until_complete(runner.setup())
        loop.run_until_complete(web.TCPSite(runner, "127.0.0.1", port).start())
        runner_box["r"] = runner
        loop.run_forever()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    for _ in range(50):
        if "r" in runner_box:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    loop.call_soon_threadsafe(loop.stop)


def test_clean_server():
    assert calls.clean_server("mirrorcall.site/") == "https://mirrorcall.site"
    assert calls.clean_server("https://mirrorcall.site/host") == "https://mirrorcall.site"
    assert calls.clean_server("http://localhost:8765") == "http://localhost:8765"
    for bad in ("", "http://mirrorcall.site", "https://"):
        with pytest.raises(calls.CallError):
            calls.clean_server(bad)


def test_host_key_saved_encrypted(tmp_path):
    with pytest.raises(calls.CallError):
        calls.save_host_key("short", root=tmp_path)
    calls.save_host_key("  " + KEY + " ", root=tmp_path)
    raw = (tmp_path / calls.KEY_FILE).read_bytes()
    assert KEY.encode() not in raw                      # never stored as plain text
    assert calls.load_host_key(root=tmp_path) == KEY
    calls.forget_host_key(root=tmp_path)
    assert calls.load_host_key(root=tmp_path) is None


def test_create_room_and_links(live_server):
    room = calls.create_room(live_server, KEY, "Ilias", "Digital presenter", wait_s=5)
    assert len(room["room"]) == 10
    inv = calls.invite_url(live_server, room)
    assert inv == f"{live_server}/{room['room']}"
    host = calls.host_page_url(live_server, KEY, room, "Ilias", "Digital presenter")
    path, frag = host.split("#", 1)
    assert path == f"{live_server}/host" and "?" not in path   # secrets only after '#'
    f = dict(urllib.parse.parse_qsl(frag))
    assert f["key"] == KEY and f["room"] == room["room"] and f["auto"] == "1"
    assert "invited" in calls.invite_message(inv) and calls.whatsapp_url(inv).startswith("https://wa.me/?text=")
    with pytest.raises(calls.CallError, match="host key"):
        calls.create_room(live_server, "wrong-key-0123456789", "x", "y", wait_s=5)


def test_create_room_server_down_gives_plain_error():
    with pytest.raises(calls.CallError, match="Could not reach"):
        calls.create_room("http://127.0.0.1:9", KEY, "x", "y", wait_s=0.5)


def test_start_call_button_flow(face, live_server, monkeypatch):
    """Click Start call: twin starts, invite created + copied, host page opened with the hand-over."""
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication
    from mirrorcall.ui.startcall import StartCall
    from mirrorcall.ui.state import AppState

    app = QApplication.instance() or QApplication([])
    st = AppState()
    st.settings.call_server = live_server
    st.settings.disclosure_text = "Digital presenter"
    calls.save_host_key(KEY)
    started = {}
    monkeypatch.setattr(st, "active_profile", lambda: ("p1", face[0], face[1], {"name": "Work look",
                                                                                "consent": {"full_name": "Ilias"}}))

    class FakePipe:
        running = True
    def fake_start():
        started["yes"] = True
        st.pipeline = FakePipe()
        return None
    monkeypatch.setattr(type(st), "session_running", property(lambda s: s.pipeline is not None))
    monkeypatch.setattr(st, "start_session", fake_start)

    opened = []
    sc = StartCall(st, None, lambda: None)
    sc.ask = False
    sc.open_url = opened.append
    sc.start()
    for _ in range(100):
        app.processEvents()
        if opened or sc.last_error:
            break
        time.sleep(0.05)
    assert sc.last_error is None, sc.last_error
    assert started.get("yes"), "twin must be switched on"
    assert len(opened) == 1 and opened[0].startswith(live_server + "/host#")
    frag = dict(urllib.parse.parse_qsl(opened[0].split("#", 1)[1]))
    assert frag["name"] == "Ilias" and frag["tag"] == "Digital presenter"
    clip = QGuiApplication.clipboard().text()
    assert sc.last_invite in clip and "invited" in clip
    calls.forget_host_key()


def test_start_call_needs_a_twin(monkeypatch):
    from PySide6.QtWidgets import QApplication
    from mirrorcall.ui.startcall import StartCall
    from mirrorcall.ui.state import AppState
    QApplication.instance() or QApplication([])
    st = AppState()
    monkeypatch.setattr(st, "active_profile", lambda: None)
    sc = StartCall(st, None, lambda: None)
    sc.ask = False
    sc.start()
    assert "Twin Studio" in sc.last_error
