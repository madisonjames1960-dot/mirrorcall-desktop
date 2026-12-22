"""AI avatar engines: key storage, the three adapters against local stand-in servers, the session runner,
the provider test module and the AI Avatar Engines page.

The stand-in servers check that MirrorCall sends exactly the requests in each provider's documentation.
They are NOT proof that a live provider works: that needs a real key (see PROVIDER_TESTING.md).
"""
import asyncio
import base64
import hashlib
import hmac
import json
import threading
import time

import numpy as np
import pytest
from aiohttp import web

from mirrorcall.avatars import PROVIDERS, status_of
from mirrorcall.avatars import anam as anam_mod
from mirrorcall.avatars import did as did_mod
from mirrorcall.avatars import lemonslice as ls_mod
from mirrorcall.avatars import photo as aphoto
from mirrorcall.avatars import testing as atest
from mirrorcall.avatars.audio_io import VoiceGate
from mirrorcall.avatars.base import (CONFIGURED, ERROR, KEY_MISSING, NOT_CONFIGURED, AvatarProvider, Capabilities,
                                     KeyField, ProviderError, photo_id, redact)
from mirrorcall.avatars.keys import AvatarState, Credentials, RemoteAvatars, masked
from mirrorcall.avatars.livekit_token import http_url, make_token
from mirrorcall.avatars.runner import AvatarRunner

KEY = "sk-test-SECRET-1234567890"


# ---------------------------------------------------------------- local stand-in server
class Fake:
    """aiohttp server on 127.0.0.1 in its own thread. routes: {(METHOD, path): handler(request, body)}."""

    def __init__(self, routes, ws_route=None):
        self.routes, self.calls, self.ws_msgs = routes, [], []
        self.ws_route = ws_route
        self.loop = asyncio.new_event_loop()
        ready = threading.Event()

        async def handle(req):
            raw = await req.read()
            ctype = req.headers.get("Content-Type", "")
            body = None
            if ctype.startswith("application/json") and raw:
                body = json.loads(raw)
            elif ctype.startswith("multipart/"):
                body = {}
                req2 = web.BaseRequest.clone(req) if False else None  # noqa: F841
                import email
                msg = email.message_from_bytes(b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + raw)
                for part in msg.get_payload():
                    name = part.get_param("name", header="content-disposition")
                    data = part.get_payload(decode=True)
                    body[name] = (part.get_content_type(), data)
            self.calls.append({"method": req.method, "path": req.path, "query": dict(req.query),
                               "headers": dict(req.headers), "body": body})
            h = self.routes.get((req.method, req.path))
            if h is None:
                return web.json_response({"detail": "not found"}, status=404)
            res = h(req, body)
            if asyncio.iscoroutine(res):
                res = await res
            st, payload = res
            return web.json_response(payload, status=st)

        async def ws(req):
            w = web.WebSocketResponse()
            await w.prepare(req)
            async for m in w:
                self.ws_msgs.append(json.loads(m.data))
                if self.ws_msgs[-1].get("command") == "audio_end":
                    await w.send_str(json.dumps({"command": "playback_finished", "playback_position": 1.0,
                                                 "interrupted": False}))
            return w

        async def boot():
            app = web.Application(client_max_size=20 * 1024 * 1024)
            app.router.add_route("*", "/ws", ws)
            app.router.add_route("*", "/{tail:.*}", handle)
            self.runner = web.AppRunner(app)
            await self.runner.setup()
            site = web.TCPSite(self.runner, "127.0.0.1", 0)
            await site.start()
            self.port = site._server.sockets[0].getsockname()[1]
            ready.set()

        threading.Thread(target=lambda: (self.loop.run_until_complete(boot()), self.loop.run_forever()),
                         daemon=True).start()
        assert ready.wait(10)
        self.url = f"http://127.0.0.1:{self.port}"

    def close(self):
        asyncio.run_coroutine_threadsafe(self.runner.cleanup(), self.loop).result(5)
        self.loop.call_soon_threadsafe(self.loop.stop)


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


@pytest.fixture()
def tmp_state(tmp_path):
    from mirrorcall.secure_store import SecureStore
    from cryptography.fernet import Fernet
    store = SecureStore(Fernet.generate_key())
    return Credentials(tmp_path, store), AvatarState(tmp_path, store), tmp_path


@pytest.fixture()
def jpeg(face):
    return aphoto.for_provider("anam", face[0], face[1])


# ---------------------------------------------------------------- keys, status, tokens
def test_keys_are_encrypted_and_kept_per_provider(tmp_state):
    creds, state, root = tmp_state
    creds.save("anam", {"api_key": KEY})
    creds.save("did", {"api_key": "user:pass-123456"})
    raw = (root / "avatar_engines" / "avatar_keys.enc").read_bytes()
    assert KEY.encode() not in raw and b"pass-123456" not in raw          # encrypted on disk
    assert creds.get("anam") == {"api_key": KEY}
    creds.save("anam", {"api_key": ""})                                   # empty box keeps the saved key
    assert creds.get("anam") == {"api_key": KEY}
    creds.forget("anam")
    assert creds.get("anam") == {} and creds.get("did")                   # independent
    assert KEY not in masked(KEY) and masked(KEY).endswith("7890)")
    with pytest.raises(ValueError):
        creds.save("did", {"api_key": "two\nlines"})


def test_status_never_claims_more_than_is_true(tmp_state):
    creds, state, _ = tmp_state
    assert status_of("lemonslice", creds, state) == NOT_CONFIGURED
    creds.save("lemonslice", {"api_key": KEY})
    assert status_of("lemonslice", creds, state) == KEY_MISSING           # LiveKit keys still missing
    creds.save("lemonslice", {"livekit_url": "wss://x.livekit.cloud", "livekit_key": "APIabc",
                              "livekit_secret": "s" * 32})
    assert status_of("lemonslice", creds, state) == CONFIGURED
    state.save_test("lemonslice", False, "bad key")
    assert status_of("lemonslice", creds, state) == ERROR


def test_consent_and_remote_ids_are_per_provider_and_photo(tmp_state):
    _, state, _ = tmp_state
    assert not state.has_consent("anam", "p1")
    state.give_consent("anam", "p1", "Ada")
    assert state.has_consent("anam", "p1") and not state.has_consent("did", "p1")
    RemoteAvatars(state, "anam").set("p1", "av-1")
    assert state.remote_id("anam", "p1") == "av-1" and state.remote_id("did", "p1") is None
    state.withdraw_consent("anam", "p1")
    assert not state.has_consent("anam", "p1")


def test_livekit_token_matches_livekits_documented_format():
    t = make_token("APIkey", "s" * 40, "viewer", "room-1", can_publish=False, sync_streams=True, now=1000)
    h, c, sig = t.split(".")
    pad = lambda s: s + "=" * (-len(s) % 4)  # noqa: E731
    assert json.loads(base64.urlsafe_b64decode(pad(h))) == {"alg": "HS256", "typ": "JWT"}
    claims = json.loads(base64.urlsafe_b64decode(pad(c)))
    assert claims["iss"] == "APIkey" and claims["sub"] == "viewer" and claims["exp"] > claims["nbf"]
    assert claims["video"] == {"roomJoin": True, "room": "room-1", "canPublish": False, "canSubscribe": True,
                               "canPublishData": False}                  # denials written out explicitly
    good = hmac.new(b"s" * 40, f"{h}.{c}".encode(), hashlib.sha256).digest()
    assert base64.urlsafe_b64decode(pad(sig)) == good
    assert http_url("wss://p.livekit.cloud/") == "https://p.livekit.cloud"


def test_redact_removes_keys():
    assert KEY not in redact(f"failed with {KEY}", {"api_key": KEY})


def test_photo_sizes_follow_each_providers_docs(face):
    ls = aphoto.decode(aphoto.for_provider("lemonslice", face[0], face[1]))
    assert ls.shape[:2] == (560, 368)
    for pid, limit in (("lemonslice", 4 * 1024 * 1024), ("anam", 4_500_000), ("did", 10 * 1024 * 1024)):
        b = aphoto.for_provider(pid, face[0], face[1])
        assert aphoto.is_jpeg(b) and len(b) <= limit


# ---------------------------------------------------------------- LemonSlice
class FakeRoom:
    def __init__(self):
        self.connected = None
        self.handlers = {}

    def on(self, ev, fn):
        self.handlers[ev] = fn

    async def connect(self, url, token):
        self.connected = (url, token)

    async def disconnect(self):
        self.connected = None


def test_lemonslice_requests_follow_its_docs(monkeypatch):
    srv = Fake({})
    lk_tokens = []

    def sessions_get(req, body):
        return (200, {"sessions": [], "pagination": {}}) if req.headers.get("X-API-Key") == KEY \
            else (401, {"detail": "Invalid API key"})

    def list_rooms(req, body):
        lk_tokens.append(req.headers.get("Authorization", ""))
        return 200, {"rooms": []}

    def create(req, body):
        return 201, {"session_id": "s1", "websocket_address": srv.url.replace("http", "ws") + "/ws",
                     "control_url": "/api/liveai/sessions/s1/control"}
    srv.routes.update({("GET", "/api/liveai/sessions"): sessions_get, ("POST", "/api/liveai/sessions"): create,
                       ("POST", "/twirp/livekit.RoomService/ListRooms"): list_rooms})
    monkeypatch.setattr(ls_mod, "API", srv.url + "/api/liveai/sessions")
    creds = {"api_key": KEY, "livekit_url": srv.url.replace("http", "ws"), "livekit_key": "APIk",
             "livekit_secret": "z" * 40}
    events = []
    p = ls_mod.LemonSliceProvider(creds, on_event=lambda s, d: events.append(s), options={"model": "flash"})
    p._room_factory = FakeRoom
    try:
        assert "accepted" in run(p.check_credentials())
        assert srv.calls[0]["query"] == {"limit": "1"}
        assert lk_tokens[0].startswith("Bearer ")
        claims = json.loads(base64.urlsafe_b64decode(lk_tokens[0].split()[1].split(".")[1] + "=="))
        assert claims["video"] == {"roomList": True}

        bad = ls_mod.LemonSliceProvider({**creds, "api_key": "wrong-key-123"})
        with pytest.raises(ProviderError) as e:
            run(bad.check_credentials())
        assert "did not accept" in str(e.value) and "wrong-key" not in str(e.value)

        photo = b"\xff\xd8\xff" + b"0" * 2000
        loop = asyncio.new_event_loop()
        loop.run_until_complete(p.prepare(photo))
        loop.run_until_complete(p.start())
        post = [c for c in srv.calls if c["method"] == "POST" and c["path"] == "/api/liveai/sessions"][0]
        assert post["headers"]["X-API-Key"] == KEY
        assert post["body"]["image"] == ("image/jpeg", photo)
        ctype, payload = post["body"]["payload"]
        assert ctype == "application/json"
        payload = json.loads(payload)
        assert payload["transport_type"] == "websocket-livekit" and payload["audio_sample_rate"] == 16000
        assert payload["model"] == "flash" and "agent_image_url" not in payload
        tok = payload["livekit_properties"]["livekit_token"]
        c = json.loads(base64.urlsafe_b64decode(tok.split(".")[1] + "=="))
        assert c["video"]["canPublish"] is True and c["video"]["room"] == p.room_name
        viewer = json.loads(base64.urlsafe_b64decode(p._room.connected[1].split(".")[1] + "=="))
        assert viewer["video"]["canPublish"] is False and viewer["video"]["room"] == p.room_name

        loop.run_until_complete(p.send_audio(b"\x01\x00" * 1600, 16000))
        loop.run_until_complete(p.end_turn())
        loop.run_until_complete(p.interrupt())
        with pytest.raises(ProviderError):
            loop.run_until_complete(p.send_text("hi"))              # LemonSlice has no typed-text input
        loop.run_until_complete(asyncio.sleep(0.3))
        loop.run_until_complete(p.stop())
        time.sleep(0.3)
        cmds = [m["command"] for m in srv.ws_msgs]
        assert cmds == ["audio", "audio_end", "interrupt", "terminate"]
        a = srv.ws_msgs[0]
        assert a["sampleRate"] == 16000 and a["encoding"] == "PCM16"
        assert base64.b64decode(a["audio"]) == b"\x01\x00" * 1600
        assert p._room is None                                       # left the LiveKit room
        assert "Connected" in events                                 # playback_finished seen
    finally:
        srv.close()


# ---------------------------------------------------------------- Anam
class FakeFrame:
    def __init__(self, w=64, h=48):
        self.w, self.h = w, h

    def to_ndarray(self, format=None):
        return np.zeros((self.h, self.w, 3), np.uint8)


class FakeAudioFrame:
    sample_rate = 24000

    class layout:
        nb_channels = 1

    def to_ndarray(self):
        return (np.ones((1, 480)) * 3000).astype(np.int16)


def fake_anam_sdk():
    seen = {}

    class PersonaConfig:
        def __init__(self, **kw):
            seen["persona"] = kw

    class SessionOptions:
        def __init__(self, **kw):
            seen["session"] = kw

    class AgentAudioInputConfig:
        def __init__(self, **kw):
            seen["audio_cfg"] = kw

    class Stream:
        async def send_audio_chunk(self, b):
            seen.setdefault("chunks", []).append(b)

        async def end_sequence(self):
            seen["ended"] = True

    class Session:
        async def talk(self, text):
            seen["talk"] = text

        async def interrupt(self):
            seen["interrupt"] = True

        def create_agent_audio_input_stream(self, cfg):
            return Stream()

        async def video_frames(self):
            for _ in range(5):
                yield FakeFrame()
                await asyncio.sleep(0.01)
            await asyncio.sleep(10)

        async def audio_frames(self):
            yield FakeAudioFrame()
            await asyncio.sleep(10)

        async def close(self):
            seen["closed"] = True

    class AnamClient:
        def __init__(self, api_key, persona_config):
            seen["key"] = api_key

        async def connect_async(self, opts):
            return Session()

    class Mod:
        pass
    m = Mod()
    m.PersonaConfig, m.SessionOptions, m.AgentAudioInputConfig, m.AnamClient = (PersonaConfig, SessionOptions,
                                                                                AgentAudioInputConfig, AnamClient)
    return m, seen


def test_anam_avatar_from_photo_and_both_session_modes(monkeypatch, tmp_state, jpeg):
    _, state, _ = tmp_state
    made = {"n": 0}

    def create(req, body):
        made["n"] += 1
        assert req.headers["Authorization"] == f"Bearer {KEY}"
        assert body["displayName"][1].startswith(b"MirrorCall ") and body["imageFile"][0] == "image/jpeg"
        return 201, {"id": "av-123", "displayName": "MirrorCall"}
    srv = Fake({("GET", "/v1/voices"): lambda r, b: (200, {"data": [{"id": "v1", "displayName": "Emma",
                                                                     "gender": "female"}], "meta": {}}),
                ("POST", "/v1/avatars"): create,
                ("GET", "/v1/avatars/av-123"): lambda r, b: (200, {"id": "av-123"}),
                ("DELETE", "/v1/avatars/av-123"): lambda r, b: (200, {"message": "Avatar deleted successfully"})})
    monkeypatch.setattr(anam_mod, "API", srv.url + "/v1")
    try:
        remote = RemoteAvatars(state, "anam")
        p = anam_mod.AnamProvider({"api_key": KEY}, remote_store=remote)
        assert run(p.check_credentials()) == "Anam key accepted."
        assert run(p.voices()) == [("v1", "Emma (female)")]
        assert "made the avatar" in run(p.prepare(jpeg))
        assert remote.get(photo_id(jpeg)) == "av-123"
        p2 = anam_mod.AnamProvider({"api_key": KEY}, remote_store=remote)
        assert "already made" in run(p2.prepare(jpeg)) and made["n"] == 1      # reused, not uploaded again

        # text mode: Anam's own AI brain off, says exactly what is typed, session recording off
        sdk, seen = fake_anam_sdk()
        p2._sdk = sdk
        p2.options = {"mode": "text", "voice_id": "v1"}
        frames = []
        p2.on_video = frames.append
        loop = asyncio.new_event_loop()
        loop.run_until_complete(p2.start())
        loop.run_until_complete(p2.send_text("Hello there"))
        loop.run_until_complete(asyncio.sleep(0.15))
        assert seen["persona"]["avatar_id"] == "av-123" and seen["persona"]["llm_id"] == "CUSTOMER_CLIENT_V1"
        assert seen["persona"]["voice_id"] == "v1" and seen["persona"]["enable_audio_passthrough"] is False
        assert seen["session"] == {"enable_session_replay": False}
        assert seen["talk"] == "Hello there" and len(frames) == 5
        with pytest.raises(ProviderError):
            loop.run_until_complete(p2.send_audio(b"\0\0" * 160, 16000))
        loop.run_until_complete(p2.stop())
        assert seen["closed"]

        # voice mode: lip-sync to your voice
        sdk, seen = fake_anam_sdk()
        p3 = anam_mod.AnamProvider({"api_key": KEY}, remote_store=remote, options={"mode": "voice"})
        p3._sdk = sdk
        run(p3.prepare(jpeg))
        loop = asyncio.new_event_loop()
        loop.run_until_complete(p3.start())
        loop.run_until_complete(p3.send_audio(b"\x01\x00" * 1600, 16000))
        loop.run_until_complete(p3.end_turn())
        assert seen["persona"]["enable_audio_passthrough"] is True and "voice_id" not in seen["persona"]
        assert seen["audio_cfg"] == {"encoding": "pcm_s16le", "sample_rate": 16000, "channels": 1}
        assert seen["chunks"] == [b"\x01\x00" * 1600] and seen["ended"]
        with pytest.raises(ProviderError):
            loop.run_until_complete(p3.send_text("no"))
        loop.run_until_complete(p3.stop())

        assert "Deleted" in run(p.remove_remote(photo_id(jpeg)))
        assert remote.get(photo_id(jpeg)) is None
    finally:
        srv.close()


def test_anam_bad_photo_is_reported_plainly(monkeypatch, jpeg):
    srv = Fake({("POST", "/v1/avatars"): lambda r, b: (422, {"message": "moderation_blocked"})})
    monkeypatch.setattr(anam_mod, "API", srv.url + "/v1")
    try:
        with pytest.raises(ProviderError) as e:
            run(anam_mod.AnamProvider({"api_key": KEY}).prepare(jpeg))
        assert "could not use this photo" in str(e.value)
    finally:
        srv.close()


# ---------------------------------------------------------------- D-ID (real WebRTC against a local peer)
def test_did_photo_agent_and_live_webrtc_stream(monkeypatch, tmp_state, jpeg):
    from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
    _, state, _ = tmp_state
    raw = "user@x.com:secret999"
    b64 = base64.b64encode(raw.encode()).decode()
    peer = {}
    polls = {"n": 0}

    def credits(req, body):
        return (200, {"credits": []}) if req.headers["Authorization"] == f"Basic {b64}" else (401, {})

    def agent_status(req, body):
        polls["n"] += 1
        return 200, {"id": "agt_1", "status": "done" if polls["n"] > 1 else "created"}

    async def new_stream(req, body):
        pc = RTCPeerConnection()
        pc.addTrack(VideoStreamTrack())
        await pc.setLocalDescription(await pc.createOffer())
        peer["pc"] = pc
        return 201, {"id": "strm_1", "session_id": "sess_1", "ice_servers": [],
                     "jsep": {"type": "offer", "sdp": pc.localDescription.sdp}}

    async def sdp(req, body):
        assert body["session_id"] == "sess_1" and body["answer"]["type"] == "answer"
        await peer["pc"].setRemoteDescription(RTCSessionDescription(**body["answer"]))
        return 200, {"status": "success"}

    srv = Fake({("GET", "/credits"): credits,
                ("POST", "/images"): lambda r, b: (201, {"url": "s3://d-id-images/photo.jpg", "id": "img"}),
                ("POST", "/agents"): lambda r, b: (201, {"id": "agt_1"}),
                ("GET", "/agents/agt_1"): agent_status,
                ("POST", "/agents/agt_1/streams"): new_stream,
                ("POST", "/agents/agt_1/streams/strm_1/sdp"): sdp,
                ("POST", "/agents/agt_1/streams/strm_1/ice"): lambda r, b: (200, {"status": "success"}),
                ("POST", "/agents/agt_1/streams/strm_1"): lambda r, b: (200, {"status": "started"}),
                ("DELETE", "/agents/agt_1/streams/strm_1"): lambda r, b: (200, {"status": "success"}),
                ("DELETE", "/agents/agt_1"): lambda r, b: (200, {})})
    monkeypatch.setattr(did_mod, "API", srv.url)
    try:
        remote = RemoteAvatars(state, "did")
        p = did_mod.DIDProvider({"api_key": raw}, remote_store=remote)
        assert run(p.check_credentials()) == "D-ID key accepted." and p.options["auth_b64"] is True
        frames = []
        p.on_video = frames.append
        loop = asyncio.new_event_loop()
        assert "made the photo agent" in loop.run_until_complete(p.prepare(jpeg))
        img = [c for c in srv.calls if c["path"] == "/images"][0]
        assert img["body"]["image"][0] == "image/jpeg"
        agent = [c for c in srv.calls if c["path"] == "/agents" and c["method"] == "POST"][0]["body"]
        assert agent["presenter"]["type"] == "talk" and agent["presenter"]["source_url"] == "s3://d-id-images/photo.jpg"
        assert agent["presenter"]["voice"] == {"type": "microsoft", "voice_id": "en-US-JennyMultilingualV2Neural"}
        assert remote.get(photo_id(jpeg)) == "agt_1"

        loop.run_until_complete(p.start())
        t0 = time.time()
        while not frames and time.time() - t0 < 15:
            loop.run_until_complete(asyncio.sleep(0.1))
        assert frames and frames[0].ndim == 3 and frames[0].shape[2] == 3   # real WebRTC video arrived
        ice = [c["body"] for c in srv.calls if c["path"].endswith("/ice")]
        assert ice[-1] == {"session_id": "sess_1"}                           # end of candidates
        assert all(b["session_id"] == "sess_1" for b in ice)
        loop.run_until_complete(p.send_text("Good morning"))
        say = [c for c in srv.calls if c["path"] == "/agents/agt_1/streams/strm_1" and c["method"] == "POST"][0]
        assert say["body"] == {"script": {"type": "text", "input": "Good morning"}, "session_id": "sess_1"}
        with pytest.raises(ProviderError):
            loop.run_until_complete(p.send_audio(b"\0\0", 16000))          # no live mic in D-ID's API
        loop.run_until_complete(p.stop())
        dele = [c for c in srv.calls if c["method"] == "DELETE" and c["path"].endswith("strm_1")][0]
        assert dele["body"] == {"session_id": "sess_1"}
        assert "Deleted" in run(p.remove_remote(photo_id(jpeg)))
        run(peer["pc"].close())
    finally:
        srv.close()


def test_did_candidates_parser():
    sdp = "v=0\r\nm=audio 9 UDP\r\na=mid:0\r\na=candidate:1 1 udp 1 1.2.3.4 5 typ host\r\n" \
          "m=video 9 UDP\r\na=mid:1\r\na=candidate:2 1 udp 1 1.2.3.4 6 typ host\r\n"
    assert did_mod.candidates(sdp) == [
        {"candidate": "candidate:1 1 udp 1 1.2.3.4 5 typ host", "sdpMid": "0", "sdpMLineIndex": 0},
        {"candidate": "candidate:2 1 udp 1 1.2.3.4 6 typ host", "sdpMid": "1", "sdpMLineIndex": 1}]


# ---------------------------------------------------------------- runner and provider tests
class StubProvider(AvatarProvider):
    """A stand-in used only in tests (never offered in the app)."""
    id, title = "stub", "Stub"
    capabilities = Capabilities(photo_avatar=True, realtime=True, text_input=True, voice_input=True)
    fields = (KeyField("api_key", "Key"),)
    fail_with = None

    async def check_credentials(self):
        if self.fail_with:
            raise ProviderError(self.fail_with)
        return "ok"

    async def prepare(self, jpeg):
        await asyncio.sleep(0.05)
        return "made"

    async def start(self):
        async def feed():
            while not getattr(self, "_stop", False):
                self.on_video(np.zeros((360, 240, 3), np.uint8))
                await asyncio.sleep(1 / 25)
        self._t = asyncio.ensure_future(feed())

    async def send_text(self, text):
        async def reply():
            await asyncio.sleep(0.2)
            self.on_audio((np.ones(2400) * 5000).astype(np.int16), 24000)
        asyncio.ensure_future(reply())

    async def stop(self):
        self._stop = True


def test_runner_measures_and_never_leaks_keys(tmp_state):
    _, state, _ = tmp_state
    r = AvatarRunner("stub", {"api_key": KEY}, state, provider_cls=StubProvider, play_audio=False)
    try:
        assert r.check() == "ok"
        assert r.prepare(b"\xff\xd8\xff..") == "made" and r.stats.prepare_s is not None
        r.start()
        time.sleep(1.5)
        r.say("hello")
        time.sleep(0.5)
        s = r.stats
        assert r.status == "Connected" and s.first_frame_s is not None and (s.width, s.height) == (240, 360)
        assert 15 <= s.fps <= 30 and s.reply_delay_s is not None and 0.1 < s.reply_delay_s < 1.0
        r.stop()
        assert not r.live
        StubProvider.fail_with = f"rejected key {KEY}"
        r2 = AvatarRunner("stub", {"api_key": KEY}, state, provider_cls=StubProvider, play_audio=False)
        with pytest.raises(ProviderError) as e:
            r2.check()
        assert KEY not in str(e.value)
        r2.close()
    finally:
        StubProvider.fail_with = None
        r.close()


def test_voice_gate_sends_only_speech_then_ends_the_turn():
    g = VoiceGate(threshold=500, lead_chunks=2, quiet_chunks=3)
    quiet, loud = b"\0\0" * 1600, (np.ones(1600) * 3000).astype(np.int16).tobytes()
    assert g.feed(quiet) == [] and g.feed(quiet) == []
    out = g.feed(loud)
    assert [k for k, _ in out] == ["audio", "audio", "audio"]               # lead-in + speech
    acts = [k for c in (quiet, quiet, quiet) for k, _ in g.feed(c)]
    assert acts == ["audio", "audio", "audio", "end"] and not g.talking


def test_provider_test_records_only_what_was_measured(tmp_state, tmp_path, jpeg):
    _, state, _ = tmp_state

    class VoiceOnly(StubProvider):
        capabilities = Capabilities(photo_avatar=True, realtime=True, voice_input=True)
    r = AvatarRunner("stub", {"api_key": KEY}, state, provider_cls=VoiceOnly, play_audio=False)
    res = atest.run_test(r, jpeg, seconds=1.0, voice=None)
    r.close()
    assert res.ok and res.measured["first_picture_s"] is not None and res.measured["width"] == 240
    assert res.measured["reply_delay_s"] is None                              # not measured, not made up
    assert any("not measured" in n for n in res.notes) and res.provider_reported == {}
    atest.save_result(res, tmp_path)
    atest.set_ratings(0, {"Lip-sync": 4, "Face likeness": 9}, tmp_path)
    rows = atest.load_results(tmp_path)
    assert rows[0]["ratings"] == {"Lip-sync": 4}
    assert "Reply delay: not measured" in atest.describe(rows[0])


# ---------------------------------------------------------------- the page
@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _page(qapp):
    from mirrorcall.ui.avatarpage import AvatarEnginesPage
    from mirrorcall.ui.state import AppState
    st = AppState()
    page = AvatarEnginesPage(st, lambda: None)
    return st, page


def test_page_works_with_no_keys_and_never_selects_an_unset_engine(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIRRORCALL_HOME", str(tmp_path))
    st, page = _page(qapp)
    eng = page.engines
    assert set(eng.boxes) == {"lemonslice", "anam", "did"} and len(eng.builtins) == 2
    for b in eng.boxes.values():
        assert "Not configured" in b.status_lbl.text() and not b.act_btn.isEnabled()
    ws = page.workspace
    assert ws.pid() is None and not ws.start_btn.isEnabled() and not ws.prep_btn.isEnabled()
    for i in range(ws.engine_box.count()):
        assert not ws.engine_box.model().item(i).isEnabled()
    assert all(not c.isEnabled() for c in page.tests.checks.values())
    # saving a key does not activate it: only a passed connection test can
    box = eng.boxes["anam"]
    box.edits["api_key"].setText(KEY)
    box.save()
    assert box.edits["api_key"].text() == "" and KEY not in box.edits["api_key"].placeholderText()
    assert "Configured" in box.status_lbl.text() and not box.act_btn.isEnabled()
    page.ctx.state.save_test("anam", True, "Anam key accepted.")
    box.refresh()
    assert box.act_btn.isEnabled()
    box.activate()
    assert page.ctx.state.active == "anam"
    page.refresh()
    assert ws.pid() == "anam"
    page.shutdown()


def test_workspace_asks_consent_and_runs_a_session(qapp, tmp_path, monkeypatch, face):
    monkeypatch.setenv("MIRRORCALL_HOME", str(tmp_path))
    st, page = _page(qapp)
    ctx = page.ctx
    ctx.creds.save("did", {"api_key": KEY})
    ctx.state.save_test("did", True, "ok")
    ctx.photo = (face[0], face[1], "Ada", "test photo")
    made = []

    def factory(pid):
        class P(StubProvider):
            capabilities = PROVIDERS["did"].capabilities

            async def prepare(self, jpeg):
                made.append(jpeg)
                return "made"
        return AvatarRunner(pid, {"api_key": KEY}, ctx.state, provider_cls=P, play_audio=False)
    ctx.runner_factory = factory
    ws = page.workspace
    ws.refresh()
    assert ws.pid() == "did"
    asked = []
    ctx.ask_consent = lambda parent, cls, who: asked.append((cls.title, who)) or False
    ws.prepare()
    assert asked == [("D-ID", "Ada")] and made == [] and "not sent" in ws.info.text()   # no consent, no upload
    ctx.ask_consent = lambda parent, cls, who: True
    ws.start()                                            # makes the avatar first, then starts
    ws.job.wait()
    ws.job.wait()
    t0 = time.time()
    while (ctx.runner is None or ctx.runner.latest is None) and time.time() - t0 < 5:
        qapp.processEvents()
        time.sleep(0.05)
    assert len(made) == 1 and ctx.runner.live and ctx.state.has_consent("did", photo_id(made[0]))
    ws._tick()
    assert "Engine: Stub" in ws.stats_lbl.text() and "Size: 240 x 360" in ws.stats_lbl.text()
    assert ws.say_btn.isEnabled() and not ws.mic_btn.isEnabled()        # D-ID: typed text only
    ws.stop()
    ws.stop_job.wait()
    assert ctx.runner is None
    page.shutdown()


def test_main_window_has_the_new_page_and_keeps_the_others(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIRRORCALL_HOME", str(tmp_path))
    from mirrorcall.ui.app import MainWindow
    from mirrorcall.ui.state import AppState
    w = MainWindow(AppState())
    names = [w.nav.item(i).text() for i in range(w.nav.count())]
    assert names == ["Dashboard", "Twin Studio", "Live Session", "Upgrades", "AI Avatar Engines", "Settings"]
    w.avatars.engines.builtins[0].refresh()
    w.close()
