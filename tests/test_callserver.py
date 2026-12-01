"""Tests for the MirrorCall call server (signaling, security, limits)."""
import asyncio
import time

import pytest
from aiohttp.test_utils import TestClient, TestServer

from callserver import server as cs

KEY = "test-host-key-0123456789"


def run(coro):
    return asyncio.run(coro)


async def _client():
    client = TestClient(TestServer(cs.build_app(KEY)))
    await client.start_server()
    return client


async def _room(client, name="Ilias"):
    r = await client.post("/api/rooms", json={"name": name}, headers={"X-Host-Key": KEY})
    assert r.status == 200
    return await r.json()


def test_key_must_be_long():
    with pytest.raises(ValueError):
        cs.CallServer("short")


def test_create_room_needs_key():
    async def go():
        c = await _client()
        try:
            r = await c.post("/api/rooms", json={}, headers={"X-Host-Key": "wrong"})
            assert r.status == 403
            r = await c.post("/api/rooms", json={})
            assert r.status == 403
        finally:
            await c.close()
    run(go())


def test_room_info_and_pages():
    async def go():
        c = await _client()
        try:
            d = await _room(c, "A" * 100)
            info = await (await c.get(f"/api/rooms/{d['room']}")).json()
            assert info["hostName"] == "A" * 40           # name is trimmed
            assert info["tag"] == "Digital twin"            # default wording, never blank
            assert info["iceServers"] and info["busy"] is False
            assert "hostToken" not in info                 # token never leaked to guests
            r = await c.get(d["joinPath"])
            assert r.status == 200 and "not a live camera" in await r.text()
            assert "script-src 'self'" in r.headers["Content-Security-Policy"]
            assert d["joinPath"] == f"/{d['room']}" and len(d["room"]) == 10
            assert (await c.get(f"/join/{d['room']}")).status == 200   # old links still work
            assert (await c.get("/abcdefghjk")).status == 404           # unknown short link
            r = await c.get("/join/doesnotexist")
            assert r.status == 404
            assert (await c.get("/api/rooms/nope")).status == 404
            assert (await c.get("/host")).status == 200
            assert (await c.get("/static/rtc.js")).status == 200
            assert (await c.get("/static/../server.py")).status in (403, 404)
        finally:
            await c.close()
    run(go())


def test_signaling_relay_and_peer_events():
    async def go():
        c = await _client()
        try:
            d = await _room(c)
            host = await c.ws_connect(f"/ws?room={d['room']}&role=host&token={d['hostToken']}")
            w = await host.receive_json()
            assert w == {"type": "welcome", "role": "host", "peerPresent": False}

            guest = await c.ws_connect(f"/ws?room={d['room']}&role=guest")
            assert (await guest.receive_json())["peerPresent"] is True
            assert (await host.receive_json())["type"] == "peer-joined"

            await host.send_json({"type": "offer", "sdp": {"type": "offer", "sdp": "x"}})
            assert (await guest.receive_json())["type"] == "offer"
            await guest.send_json({"type": "answer", "sdp": {"type": "answer", "sdp": "y"}})
            assert (await host.receive_json())["type"] == "answer"

            # unknown message types are dropped, not relayed
            await guest.send_json({"type": "evil", "x": 1})
            await guest.send_str("not json")
            await guest.send_json({"type": "ice", "candidate": {"candidate": "c"}})
            assert (await host.receive_json())["type"] == "ice"

            # a newer guest connection (same link, e.g. phone changed network) takes over
            g2 = await c.ws_connect(f"/ws?room={d['room']}&role=guest")
            assert (await g2.receive_json())["type"] == "welcome"
            assert (await host.receive_json())["type"] == "peer-joined"
            await guest.receive()  # old socket closed (4001)
            guest = g2

            # ping is answered by the server, not relayed
            await guest.send_json({"type": "ping"})
            assert (await guest.receive_json())["type"] == "pong"

            await guest.close()
            assert (await host.receive_json())["type"] == "peer-left"
            await host.close()
        finally:
            await c.close()
    run(go())


def test_host_needs_token():
    async def go():
        c = await _client()
        try:
            d = await _room(c)
            r = await c.get(f"/ws?room={d['room']}&role=host&token=bad")
            assert r.status == 403
            r = await c.get(f"/ws?room=nope&role=guest")
            assert r.status == 404
        finally:
            await c.close()
    run(go())


def test_host_reconnect_does_not_kick_guest():
    async def go():
        c = await _client()
        try:
            d = await _room(c)
            url = f"/ws?room={d['room']}&role=host&token={d['hostToken']}"
            h1 = await c.ws_connect(url)
            await h1.receive_json()
            g = await c.ws_connect(f"/ws?room={d['room']}&role=guest")
            await g.receive_json(); await h1.receive_json()
            h2 = await c.ws_connect(url)           # host reloads the page
            await h2.receive_json()
            assert (await g.receive_json())["type"] == "peer-joined"
            # the guest must not get a false "peer-left" from the old host socket
            await h2.send_json({"type": "offer", "sdp": {}, "fresh": True})
            assert (await g.receive_json())["type"] == "offer"
            await h2.close(); await g.close()
        finally:
            await c.close()
    run(go())


def test_rate_limit_and_expiry(monkeypatch):
    srv = cs.CallServer(KEY)
    for _ in range(cs.CREATE_LIMIT_PER_HOUR):
        assert srv._rate_ok("1.2.3.4")
    assert not srv._rate_ok("1.2.3.4")
    assert srv._rate_ok("5.6.7.8")

    room = cs.Room(id="r", host_token="t", host_name="x")
    srv.rooms["r"] = room
    assert srv.cleanup() == 0
    room.last_active -= cs.IDLE_ROOM_TTL_S + 1
    assert srv.cleanup() == 1 and "r" not in srv.rooms


def test_turn_from_env(monkeypatch):
    monkeypatch.delenv("MIRRORCALL_TURN_URL", raising=False)
    assert cs.ice_from_env() is None
    monkeypatch.setenv("MIRRORCALL_TURN_URL", "turn:a:80, turns:a:443")
    monkeypatch.setenv("MIRRORCALL_TURN_USER", "u")
    monkeypatch.setenv("MIRRORCALL_TURN_PASS", "p")
    ice = cs.ice_from_env()
    assert ice[1]["urls"] == ["turn:a:80", "turns:a:443"] and ice[1]["username"] == "u"


def test_tag_custom_and_never_blank():
    assert cs.clean_tag("") == "Digital twin"
    assert cs.clean_tag("  x ") == "Digital twin"
    assert cs.clean_tag("Acme Virtual Host") == "Acme Virtual Host"
    assert len(cs.clean_tag("y" * 99)) == 32


def test_signed_tokens():
    tok = cs.make_host_token(KEY, "room123456", int(time.time()) + 60)
    assert cs.check_host_token(KEY, "room123456", tok)
    assert not cs.check_host_token(KEY, "otherroom1", tok)          # bound to the room
    assert not cs.check_host_token("another-key-0123456789", "room123456", tok)
    old = cs.make_host_token(KEY, "room123456", int(time.time()) - 1)
    assert not cs.check_host_token(KEY, "room123456", old)          # expired
    assert not cs.check_host_token(KEY, "room123456", "garbage")


def test_room_survives_server_restart():
    async def go():
        c1 = await _client()
        d = await _room(c1, "Ilias")
        await c1.close()                       # server "restarts": all rooms in memory are lost
        c2 = await _client()
        try:
            assert (await c2.get(f"/api/rooms/{d['room']}")).status == 404
            r = await c2.post(f"/api/rooms/{d['room']}/resume",
                              json={"hostToken": d["hostToken"], "name": "Ilias", "tag": "Virtual host"})
            assert r.status == 200
            info = await (await c2.get(f"/api/rooms/{d['room']}")).json()
            assert info["hostName"] == "Ilias" and info["tag"] == "Virtual host"
            host = await c2.ws_connect(f"/ws?room={d['room']}&role=host&token={d['hostToken']}")
            assert (await host.receive_json())["type"] == "welcome"
            await host.close()
            bad = await c2.post(f"/api/rooms/{d['room']}/resume", json={"hostToken": "1.abc"})
            assert bad.status == 410
        finally:
            await c2.close()
    run(go())


def test_filter_ice():
    servers = [{"urls": ["stun:stun.cloudflare.com:3478", "stun:stun.cloudflare.com:53"]},
               {"urls": ["turn:turn.cloudflare.com:3478?transport=udp", "turn:turn.cloudflare.com:53?transport=udp",
                         "turns:turn.cloudflare.com:443?transport=tcp"], "username": "u", "credential": "p"}]
    out = cs.filter_ice(servers)
    flat = [u for s in out for u in s["urls"]]
    assert not any(":53" in u for u in flat) and len(flat) == 3
    assert out[1]["username"] == "u"
    assert cs.filter_ice(None) == cs.STUN_ONLY
    assert cs.filter_ice([{"urls": "stun:x:53"}]) == cs.STUN_ONLY


def test_cloudflare_turn_credentials(monkeypatch):
    """Relay credentials come from the Cloudflare API; if it fails, fall back to STUN."""
    from aiohttp import web as _web
    seen = {}

    async def fake_cf(request):
        seen["auth"] = request.headers.get("Authorization")
        seen["path"] = request.path
        seen["body"] = await request.json()
        return _web.json_response({"iceServers": [
            {"urls": ["turn:turn.cloudflare.com:3478?transport=udp"], "username": "abc", "credential": "xyz"}]})

    async def go():
        cf = _web.Application()
        cf.router.add_post("/v1/turn/keys/{kid}/credentials/generate-ice-servers", fake_cf)
        cf_srv = TestServer(cf)
        await cf_srv.start_server()
        monkeypatch.setattr(cs, "CF_TURN_API", str(cf_srv.make_url("/v1/turn/keys")))
        turn = cs.TurnProvider(key_id="KID", api_token="SECRET")
        c = TestClient(TestServer(cs.build_app(KEY, turn=turn)))
        await c.start_server()
        try:
            assert (await (await c.get("/health")).json())["relay"] is True
            d = await _room(c)
            info = await (await c.get(f"/api/rooms/{d['room']}")).json()
            assert info["iceServers"][0]["username"] == "abc"
            assert seen["auth"] == "Bearer SECRET" and "/KID/" in seen["path"]
            assert seen["body"]["customIdentifier"] == d["room"]
            # Cloudflare down -> STUN fallback, call still works on most networks
            await cf_srv.close()
            d2 = await _room(c)
            info2 = await (await c.get(f"/api/rooms/{d2['room']}")).json()
            assert info2["iceServers"] == cs.STUN_ONLY
        finally:
            await c.close()
    run(go())
