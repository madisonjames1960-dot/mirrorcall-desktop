"""D-ID: a live streaming avatar from one photo (D-ID's photo "talk" agent), saying text you type.

From D-ID's API reference (docs.d-id.com), base https://api.d-id.com, header Authorization: Basic <key>:
- POST /images (multipart field `image`, JPEG/PNG) -> temporary `url` (D-ID keeps it 24-48 hours).
- POST /agents {presenter: {type: "talk", source_url, voice: {type, voice_id}}, preview_name, llm}
  -> agent `id` ("talk" = Standard Avatar: based on a still photo, shows only the face).
  GET /agents/{id} until status is "done". DELETE /agents/{id} removes it.
- Live (Agents Streams, WebRTC):
    POST /agents/{id}/streams                    -> {id, jsep: {type: "offer", sdp}, ice_servers, session_id}
    POST /agents/{id}/streams/{sid}/sdp          {answer: {type: "answer", sdp}, session_id}
    POST /agents/{id}/streams/{sid}/ice          {candidate, sdpMid, sdpMLineIndex, session_id}; none = end
    POST /agents/{id}/streams/{sid}              {script: {type: "text", input}, session_id} -> it speaks
    DELETE /agents/{id}/streams/{sid}            {session_id}
- Live audio from your microphone is NOT offered: an audio script must be a file URL. So MirrorCall only
  offers typed text for D-ID. D-ID's /talks API (talking-head VIDEOS) is prerecorded and is not used here.
- GET /credits is used to check the key (no generation cost).
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import re
import time
from typing import List, Optional

import aiohttp

from . import http
from .anam import to_mono16
from .base import AvatarProvider, Capabilities, KeyField, ProviderError, GENERATING, photo_id

log = logging.getLogger(__name__)

API = "https://api.d-id.com"
DEFAULT_VOICE = ("microsoft", "en-US-JennyMultilingualV2Neural")    # D-ID's own documented example voice
AGENT_READY_S = 180
MAX_PHOTO = 10 * 1024 * 1024


class DIDProvider(AvatarProvider):
    id = "did"
    title = "D-ID"
    website = "https://www.d-id.com"
    key_page = "https://studio.d-id.com/account-settings"
    price = "API plans on D-ID's pricing page; streaming uses your plan's credits"
    uploads_to = "api.d-id.com"
    capabilities = Capabilities(
        photo_avatar=True, realtime=True, transport="WebRTC (D-ID Agents Streams)",
        text_input=True, voice_input=False, avatar_audio=True,
        remote_copy="D-ID keeps the uploaded photo for 24-48 hours, and the agent made from it until you "
                    "delete it (Delete from provider button).",
        notes=("Photo avatars show the face only (D-ID's 'Standard Avatar').",
               "Live microphone lip-sync is not offered by D-ID's API (only audio files).",
               "D-ID's talking-video API makes prerecorded clips; MirrorCall uses only the live stream."))
    fields = (KeyField("api_key", "D-ID API key", hint="D-ID Studio > Account settings > API key"),)

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.agent_id: Optional[str] = None
        self.stream_id = ""
        self.session_id = ""
        self._pc = None
        self._tasks: List[asyncio.Task] = []
        self._stopped = False
        self._b64 = bool(self.options.get("auth_b64"))

    # D-ID's page shows "Basic API_USERNAME:API_PASSWORD"; its credits page says base64. The key check
    # tries the key as D-ID gives it first, then base64-encoded, and remembers what D-ID accepted.
    def _headers(self, b64: Optional[bool] = None):
        k = self.creds.get("api_key", "").strip()
        if self._b64 if b64 is None else b64:
            k = base64.b64encode(k.encode()).decode()
        return {"Authorization": f"Basic {k}"}

    async def _req(self, method, path, **kw):
        return await http.request(method, API + path, headers=self._headers(), **kw)

    async def check_credentials(self) -> str:
        for b64 in (False, True):
            st, body = await http.request("GET", API + "/credits", headers=self._headers(b64), timeout=20)
            if st == 200:
                self._b64 = b64
                self.options["auth_b64"] = b64
                return "D-ID key accepted."
            if st != 401:
                raise ProviderError(http.explain("D-ID", st, body, self.key_page))
        raise ProviderError(http.explain("D-ID", 401, {}, self.key_page))

    # ---------- the photo agent ----------
    async def _agent_status(self, aid: str) -> tuple:
        st, body = await self._req("GET", f"/agents/{aid}", timeout=20)
        return st, (body.get("status") if isinstance(body, dict) else None), body

    async def prepare(self, jpeg: bytes) -> str:
        if len(jpeg) > MAX_PHOTO:
            raise ProviderError("The photo is too large for D-ID.")
        pid = photo_id(jpeg)
        old = self.remote.get(pid) if self.remote else None
        if old:
            st, status, body = await self._agent_status(old)
            if st == 200 and status == "done":
                self.agent_id = old
                return "Using the D-ID agent already made from this photo."
            if st not in (200, 404):
                raise ProviderError(http.explain("D-ID", st, body, self.key_page))
            if st == 404 or status == "error":
                self.remote.set(pid, None)
        form = aiohttp.FormData()
        form.add_field("image", jpeg, filename="photo.jpg", content_type="image/jpeg")
        st, body = await self._req("POST", "/images", data=form, timeout=90)
        if st not in (200, 201) or not isinstance(body, dict) or not body.get("url"):
            raise ProviderError("D-ID did not take the photo: " + http.explain("D-ID", st, body, self.key_page))
        vtype, vid = self.options.get("voice_type") or DEFAULT_VOICE[0], self.options.get("voice_id") or DEFAULT_VOICE[1]
        agent = {"presenter": {"type": "talk", "source_url": body["url"], "voice": {"type": vtype, "voice_id": vid}},
                 "preview_name": f"MirrorCall {pid[:8]}",
                 "llm": {"type": "openai", "provider": "openai", "model": "gpt-4.1-mini",
                         "instructions": "You are a digital human. Speak only the scripts you are given."}}
        st, body = await self._req("POST", "/agents", json_body=agent, timeout=60)
        if st not in (200, 201) or not isinstance(body, dict) or not body.get("id"):
            raise ProviderError("D-ID could not make the agent: " + http.explain("D-ID", st, body, self.key_page))
        aid = body["id"]
        if self.remote:
            self.remote.set(pid, aid)             # kept even before "done", so it can always be deleted
        t0 = time.monotonic()
        while time.monotonic() - t0 < AGENT_READY_S:
            st, status, b = await self._agent_status(aid)
            if status == "done":
                self.agent_id = aid
                return "D-ID made the photo agent."
            if status in ("error", "rejected") or st in (401, 404):
                raise ProviderError(f"D-ID could not prepare the agent ({status or st}): {http.detail(b)}")
            await asyncio.sleep(2)
        raise ProviderError("D-ID is still preparing the agent. Try again in a minute.")

    async def remove_remote(self, pid: str) -> str:
        rid = self.remote.get(pid) if self.remote else None
        if not rid:
            return "No D-ID agent from this photo is saved here."
        st, body = await self._req("DELETE", f"/agents/{rid}", timeout=30)
        if st in (200, 204, 404):
            self.remote.set(pid, None)
            return "Deleted the agent from D-ID (D-ID removes the uploaded photo itself within 48 hours)."
        raise ProviderError(http.explain("D-ID", st, body, self.key_page))

    # ---------- live stream (WebRTC) ----------
    async def start(self) -> None:
        if not self.agent_id:
            raise ProviderError("Prepare the avatar first.")
        from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
        st, body = await self._req("POST", f"/agents/{self.agent_id}/streams", json_body={}, timeout=60)
        if st not in (200, 201) or not isinstance(body, dict) or not body.get("id"):
            raise ProviderError(http.explain("D-ID", st, body, self.key_page))
        self.stream_id, self.session_id = body["id"], body.get("session_id", "")
        jsep = body.get("jsep") or body.get("offer") or {}
        servers = []
        for s in body.get("ice_servers") or []:
            urls = s.get("urls")
            if urls:
                servers.append(RTCIceServer(urls=urls, username=s.get("username"), credential=s.get("credential")))
        self._pc = RTCPeerConnection(RTCConfiguration(iceServers=servers or None))

        @self._pc.on("track")
        def on_track(track):
            fn = self._video if track.kind == "video" else self._audio
            self._tasks.append(asyncio.ensure_future(fn(track)))

        @self._pc.on("connectionstatechange")
        async def on_state():
            if self._pc is not None and self._pc.connectionState in ("failed", "closed") and not self._stopped:
                self.on_event("Error", f"D-ID connection {self._pc.connectionState}.")

        try:
            await self._pc.setRemoteDescription(RTCSessionDescription(sdp=jsep["sdp"], type=jsep.get("type", "offer")))
            await self._pc.setLocalDescription(await self._pc.createAnswer())   # gathers all candidates
        except Exception as e:
            await self.stop()
            raise ProviderError(f"Could not set up the video connection with D-ID: {e}") from e
        sid = {"session_id": self.session_id}
        base = f"/agents/{self.agent_id}/streams/{self.stream_id}"
        st, body = await self._req("POST", base + "/sdp",
                                   json_body={"answer": {"type": "answer", "sdp": self._pc.localDescription.sdp}, **sid})
        if st != 200:
            await self.stop()
            raise ProviderError(http.explain("D-ID", st, body, self.key_page))
        for cand in candidates(self._pc.localDescription.sdp):
            await self._req("POST", base + "/ice", json_body={**cand, **sid}, timeout=20)
        await self._req("POST", base + "/ice", json_body=sid, timeout=20)        # end of candidates

    async def _video(self, track) -> None:
        try:
            while True:
                f = await track.recv()
                self.on_video(f.to_ndarray(format="rgb24"))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if not self._stopped:
                self.on_event("Error", f"D-ID video stopped: {e or 'stream ended'}")

    async def _audio(self, track) -> None:
        try:
            while True:
                self.on_audio(*to_mono16(await track.recv()))
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def send_text(self, text: str) -> None:
        if not self.stream_id:
            raise ProviderError("Start the session first.")
        st, body = await self._req("POST", f"/agents/{self.agent_id}/streams/{self.stream_id}",
                                   json_body={"script": {"type": "text", "input": text},
                                              "session_id": self.session_id}, timeout=30)
        if st not in (200, 201):
            raise ProviderError(http.explain("D-ID", st, body, self.key_page))
        self.on_event(GENERATING, "")

    async def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        if self.stream_id:
            with contextlib.suppress(Exception):
                await self._req("DELETE", f"/agents/{self.agent_id}/streams/{self.stream_id}",
                                json_body={"session_id": self.session_id}, timeout=15)
        for t in self._tasks:
            t.cancel()
        self._tasks = []
        pc, self._pc = self._pc, None
        if pc is not None:
            with contextlib.suppress(Exception):
                await pc.close()


_CAND = re.compile(r"^a=(candidate:.+)$")


def candidates(sdp: str) -> List[dict]:
    """ICE candidates in an SDP, as D-ID's /ice body wants them (candidate, sdpMid, sdpMLineIndex)."""
    out, idx, mid = [], -1, None
    for line in sdp.splitlines():
        line = line.strip()
        if line.startswith("m="):
            idx += 1
            mid = None
        elif line.startswith("a=mid:"):
            mid = line[6:]
        else:
            m = _CAND.match(line)
            if m and idx >= 0:
                out.append({"candidate": m.group(1), "sdpMid": mid if mid is not None else str(idx),
                            "sdpMLineIndex": idx})
    return out
