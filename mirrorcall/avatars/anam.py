"""Anam: a saved avatar made from one photo, then live over WebRTC.

From Anam's documentation (anam.ai/docs) and its official Python SDK (package `anam`, MIT):
- POST https://api.anam.ai/v1/avatars (Bearer API key), multipart: displayName (3-50 chars), imageFile
  (JPEG/PNG/WebP, max 4.5 MB), optional avatarModel. Returns the avatar `id`. "One-shot" avatar.
- DELETE /v1/avatars/{id} removes it (Anam keeps the image until then).
- GET /v1/voices lists voices (used for the key check and the voice list).
- Live session: AnamClient(api_key, persona_config=PersonaConfig(...)).connect_async(); video frames
  arrive from session.video_frames(), the avatar's voice from session.audio_frames().
  * "Say typed text" mode: avatar_id + voice_id + llm_id "CUSTOMER_CLIENT_V1" (turns off Anam's own
    AI brain, so it only says what you send) and session.talk(text).
  * "Copy my voice" mode: enable_audio_passthrough=True and an agent audio input stream of PCM16;
    the avatar moves its lips to your voice. end_sequence() ends a turn.
- MirrorCall turns Anam's session recording OFF (SessionOptions(enable_session_replay=False)).
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import List, Optional, Tuple

import aiohttp
import numpy as np

from . import http
from .base import (AvatarProvider, Capabilities, KeyField, ProviderError, CONNECTED, GENERATING, photo_id)

log = logging.getLogger(__name__)

API = "https://api.anam.ai/v1"
MAX_PHOTO = 4_500_000
NO_BRAIN = "CUSTOMER_CLIENT_V1"          # Anam's documented llm_id that turns off its own AI replies
MODES = (("text", "Say typed text (Anam voice)"), ("voice", "Copy my voice (lip-sync to my microphone)"))
MODELS = (("", "Anam default (Cara 4.1 Express)"), ("cara-4", "Cara 4"), ("cara-4-latest", "Cara 4 latest"))
VOICE_RATE = 16000


class AnamProvider(AvatarProvider):
    id = "anam"
    title = "Anam AI"
    website = "https://anam.ai"
    key_page = "https://lab.anam.ai/api-keys"
    price = "free plan includes the API; paid plans add minutes (Anam pricing page)"
    uploads_to = "api.anam.ai"
    capabilities = Capabilities(
        photo_avatar=True, realtime=True, transport="WebRTC (Anam's SDK)",
        text_input=True, voice_input=True, avatar_audio=True,
        remote_copy="Anam keeps the avatar and the photo until you delete it (Delete from provider button).",
        notes=("Choose one mode per session: say typed text, or copy your microphone voice.",))
    fields = (KeyField("api_key", "Anam API key", hint="lab.anam.ai > API keys"),)

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.avatar_id: Optional[str] = None
        self._client = None
        self._session = None
        self._agent_in = None
        self._tasks: List[asyncio.Task] = []
        self._stopped = False
        self._sdk = None                   # replaceable in tests: module with AnamClient, PersonaConfig...

    def _headers(self):
        return {"Authorization": f"Bearer {self.creds.get('api_key', '').strip()}"}

    @property
    def mode(self) -> str:
        m = self.options.get("mode") or "text"
        return m if m in dict(MODES) else "text"

    async def check_credentials(self) -> str:
        st, body = await http.request("GET", API + "/voices?perPage=1", headers=self._headers(), timeout=20)
        if st != 200:
            raise ProviderError(http.explain("Anam", st, body, self.key_page))
        return "Anam key accepted."

    async def voices(self, search: str = "", per_page: int = 100) -> List[Tuple[str, str]]:
        """(id, name) of Anam's voices, for the voice picker."""
        url = f"{API}/voices?perPage={int(per_page)}"
        if search:
            from urllib.parse import quote
            url += "&search=" + quote(search)
        st, body = await http.request("GET", url, headers=self._headers(), timeout=20)
        if st != 200 or not isinstance(body, dict):
            raise ProviderError(http.explain("Anam", st, body, self.key_page))
        out = []
        for v in body.get("data", []):
            name = v.get("displayName") or v.get("id")
            extra = ", ".join(x for x in (v.get("gender"), v.get("country")) if x)
            out.append((v.get("id"), f"{name} ({extra})" if extra else name))
        return [o for o in out if o[0]]

    # ---------- avatar from the photo ----------
    async def prepare(self, jpeg: bytes) -> str:
        if len(jpeg) > MAX_PHOTO:
            raise ProviderError("The photo is over Anam's 4.5 MB limit.")
        pid = photo_id(jpeg)
        old = self.remote.get(pid) if self.remote else None
        if old:
            st, body = await http.request("GET", f"{API}/avatars/{old}", headers=self._headers(), timeout=20)
            if st == 200:
                self.avatar_id = old
                return "Using the Anam avatar already made from this photo."
            if st != 404:
                raise ProviderError(http.explain("Anam", st, body, self.key_page))
            self.remote.set(pid, None)
        for attempt in range(4):
            form = aiohttp.FormData()
            form.add_field("displayName", f"MirrorCall {pid[:8]}")
            form.add_field("imageFile", jpeg, filename="photo.jpg", content_type="image/jpeg")
            if self.options.get("avatar_model"):
                form.add_field("avatarModel", self.options["avatar_model"])
            st, body = await http.request("POST", f"{API}/avatars", headers=self._headers(), data=form, timeout=180)
            if st == 429 and attempt < 3 and "BUSY" in http.detail(body).upper():
                await asyncio.sleep(5)               # Anam: CREATION_BUSY -> retry after 5 seconds
                continue
            break
        if st == 422:
            raise ProviderError("Anam could not use this photo: " + http.detail(body) +
                                ". Try a clear, front-facing photo.")
        if st != 201 or not isinstance(body, dict) or not body.get("id"):
            raise ProviderError(http.explain("Anam", st, body, self.key_page))
        self.avatar_id = body["id"]
        if self.remote:
            self.remote.set(pid, self.avatar_id)
        return "Anam made the avatar from your photo."

    async def remove_remote(self, pid: str) -> str:
        rid = self.remote.get(pid) if self.remote else None
        if not rid:
            return "No Anam avatar from this photo is saved here."
        st, body = await http.request("DELETE", f"{API}/avatars/{rid}", headers=self._headers(), timeout=30)
        if st in (200, 204, 404):
            self.remote.set(pid, None)
            return "Deleted the avatar and photo from Anam."
        raise ProviderError(http.explain("Anam", st, body, self.key_page))

    # ---------- live session ----------
    def _anam(self):
        if self._sdk is None:
            import anam
            self._sdk = anam
        return self._sdk

    async def start(self) -> None:
        if not self.avatar_id:
            raise ProviderError("Prepare the avatar first.")
        sdk = self._anam()
        PC, SO = sdk.PersonaConfig, sdk.SessionOptions
        model = self.options.get("avatar_model") or None
        if self.mode == "voice":
            cfg = PC(name="MirrorCall", avatar_id=self.avatar_id, avatar_model=model, enable_audio_passthrough=True)
        else:
            voice = self.options.get("voice_id")
            if not voice:
                vs = await self.voices(per_page=1)
                if not vs:
                    raise ProviderError("Anam returned no voices. Choose a voice on the engine page.")
                voice = vs[0][0]
                self.on_event(CONNECTED, f"No voice chosen, so Anam's first voice is used ({vs[0][1]}).")
            cfg = PC(name="MirrorCall", avatar_id=self.avatar_id, avatar_model=model, voice_id=voice,
                     llm_id=NO_BRAIN, enable_audio_passthrough=False)
        self._client = sdk.AnamClient(api_key=self.creds.get("api_key", "").strip(), persona_config=cfg)
        try:
            self._session = await self._client.connect_async(SO(enable_session_replay=False))
        except Exception as e:
            raise ProviderError(_friendly(e)) from e
        if self.mode == "voice":
            self._agent_in = self._session.create_agent_audio_input_stream(
                sdk.AgentAudioInputConfig(encoding="pcm_s16le", sample_rate=VOICE_RATE, channels=1))
        self._tasks = [asyncio.ensure_future(self._video()), asyncio.ensure_future(self._audio())]

    async def _video(self) -> None:
        try:
            async for frame in self._session.video_frames():
                self.on_video(frame.to_ndarray(format="rgb24"))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if not self._stopped:
                self.on_event("Error", f"Anam video stopped: {_friendly(e)}")
                return
        if not self._stopped:
            self.on_event("Error", "Anam ended the session.")

    async def _audio(self) -> None:
        try:
            async for frame in self._session.audio_frames():
                self.on_audio(*to_mono16(frame))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.info("Anam audio ended: %s", e)

    async def send_text(self, text: str) -> None:
        if self.mode != "text":
            raise ProviderError("This Anam session copies your voice. Start it in 'Say typed text' mode to type.")
        if self._session is None:
            raise ProviderError("Start the session first.")
        await self._session.talk(text)
        self.on_event(GENERATING, "")

    async def send_audio(self, pcm16: bytes, sample_rate: int) -> None:
        if self._agent_in is None:
            raise ProviderError("This Anam session says typed text. Start it in 'Copy my voice' mode to talk.")
        if sample_rate != VOICE_RATE:
            raise ProviderError(f"Anam is set to {VOICE_RATE} Hz audio here.")
        await self._agent_in.send_audio_chunk(pcm16)
        self.on_event(GENERATING, "")

    async def end_turn(self) -> None:
        if self._agent_in is not None:
            await self._agent_in.end_sequence()

    async def interrupt(self) -> None:
        if self._session is not None:
            with contextlib.suppress(Exception):
                await self._session.interrupt()

    async def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        for t in self._tasks:
            t.cancel()
        self._tasks = []
        s, self._session = self._session, None
        if s is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(s.close(), 10)


def to_mono16(frame) -> Tuple[np.ndarray, int]:
    """A PyAV audio frame -> int16 mono samples + its sample rate."""
    a = frame.to_ndarray()
    ch = getattr(getattr(frame, "layout", None), "nb_channels", 1) or 1
    if a.ndim == 2 and a.shape[0] == ch and ch > 1 and not _packed(frame):
        a = a.mean(axis=0)                       # planar: one row per channel
    else:
        a = a.reshape(-1, ch).mean(axis=1) if ch > 1 else a.reshape(-1)
    if a.dtype.kind == "f":
        a = np.clip(a, -1, 1) * 32767
    return a.astype(np.int16), int(frame.sample_rate)


def _packed(frame) -> bool:
    fmt = getattr(frame, "format", None)
    return bool(getattr(fmt, "is_packed", True))


def _friendly(e) -> str:
    t = str(e)
    low = t.lower()
    if "401" in low or "unauthor" in low or "authentication" in low:
        return "Anam did not accept this API key."
    if "402" in low or "credit" in low or "quota" in low or "minutes" in low:
        return f"Your Anam account has no minutes left ({t[:150]})."
    if "concurren" in low:
        return "Anam says too many sessions are running on your account. Stop one and try again."
    return f"Anam could not start the session: {t[:200]}"
