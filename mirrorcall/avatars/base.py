"""One plug-in interface for every external AI avatar engine (LemonSlice, Anam, D-ID, and later ones).

These engines are different from Face Swap and Full Look: they do not redraw your webcam. They make a
talking digital human from ONE photo, and it is driven by your microphone voice or by text you type.

Each provider adapter translates these MirrorCall operations into that provider's documented API:

    check_credentials()  - a real call that proves the keys work (spends no generation credit)
    prepare(photo)       - upload the photo / create the avatar (initializeAvatar, uploadReferenceImage)
    start()              - open the live session (connect, startSession); video then arrives via on_video
    send_text(text)      - the avatar says this text                     (only if caps.text_input)
    send_audio(pcm16)    - the avatar moves its lips to this voice audio   (only if caps.voice_input)
    end_turn()           - the end of one spoken turn                     (only if caps.voice_input)
    interrupt()          - stop what the avatar is saying now
    stop()               - end the session and stop billing (disconnect, destroySession)
    remove_remote(id)    - delete the avatar this photo made at the provider (privacy)

All methods are coroutines that run in the avatar session's own asyncio thread (see runner.py).
Providers only implement what they really support: `capabilities` says which, and the UI hides the rest.
Nothing here pretends: a provider that cannot do something says so, it never returns a fake success.
"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


# ---------- the statuses people see ----------
NOT_CONFIGURED = "Not configured"
KEY_MISSING = "API key missing"
CONFIGURED = "Configured"
CONNECTING = "Connecting"
CONNECTED = "Connected"
GENERATING = "Generating"
ERROR = "Error"
STATUSES = (NOT_CONFIGURED, KEY_MISSING, CONFIGURED, CONNECTING, CONNECTED, GENERATING, ERROR)


class ProviderError(RuntimeError):
    """A problem in plain words (bad key, no credit, provider down...). Never contains a key."""


@dataclass(frozen=True)
class Capabilities:
    """What a provider really offers through its public API (from its documentation)."""
    photo_avatar: bool = False        # makes an avatar from one ordinary photo
    realtime: bool = False            # live, interactive video (not a prerecorded clip)
    transport: str = ""               # how the live video arrives, e.g. "WebRTC (LiveKit)"
    text_input: bool = False          # can say text you type
    voice_input: bool = False         # can move its lips to your live microphone voice
    avatar_audio: bool = False        # sends its own voice back (played on your speakers)
    head_turn_control: bool = False   # an API command to turn the head on request
    expression_control: bool = False  # an API command for a chosen expression (smile...)
    remote_copy: str = ""             # what the provider keeps of your photo, in plain words
    notes: Tuple[str, ...] = ()       # other honest limits, in plain words

    def lines(self) -> List[str]:
        yes = lambda b: "Yes" if b else "No"  # noqa: E731
        return [f"Avatar from one photo: {yes(self.photo_avatar)}",
                f"Live real-time video: {yes(self.realtime)}" + (f" ({self.transport})" if self.transport else ""),
                f"Says typed text: {yes(self.text_input)}",
                f"Lip-sync to your microphone: {yes(self.voice_input)}",
                f"Head-turn / expression commands: {yes(self.head_turn_control or self.expression_control)} "
                "(blinks, nods and expressions happen on their own)"]


@dataclass(frozen=True)
class KeyField:
    """One credential box on the AI Avatar Engines page."""
    name: str                 # stored under this name
    label: str
    secret: bool = True       # shown as dots, never logged
    hint: str = ""
    optional: bool = False


@dataclass
class SessionStats:
    """Measured on this computer (never provider-reported unless the name says so)."""
    prepare_s: Optional[float] = None          # avatar initialisation time
    connect_s: Optional[float] = None          # start() until the session is open
    first_frame_s: Optional[float] = None      # start() until the first video picture
    frames: int = 0
    fps: float = 0.0
    width: int = 0
    height: int = 0
    reply_delay_s: Optional[float] = None      # last text/voice sent -> first avatar audio back
    stalls: int = 0                            # gaps over 2 s with no picture during a session
    errors: List[str] = field(default_factory=list)
    provider_reported: Dict[str, str] = field(default_factory=dict)   # e.g. credits used, if the API says


def photo_id(jpeg: bytes) -> str:
    """Short fingerprint of a photo, so an avatar made from it can be found (and deleted) later."""
    return hashlib.sha256(jpeg).hexdigest()[:24]


VideoCb = Callable[[np.ndarray], None]
AudioCb = Callable[[np.ndarray, int], None]      # int16 mono samples, sample rate
EventCb = Callable[[str, str], None]              # (status, detail)


class AvatarProvider(ABC):
    id: str = "base"
    title: str = "Base"
    website: str = ""
    key_page: str = ""                 # where to get the API key
    price: str = ""                    # from the provider's own page, in plain words
    uploads_to: str = ""               # host name the photo is sent to (shown in the consent box)
    capabilities = Capabilities()
    fields: Tuple[KeyField, ...] = ()

    def __init__(self, creds: Dict[str, str], on_video: Optional[VideoCb] = None,
                 on_audio: Optional[AudioCb] = None, on_event: Optional[EventCb] = None,
                 remote_store=None, options: Optional[dict] = None):
        self.creds = dict(creds or {})
        self.on_video = on_video or (lambda rgb: None)
        self.on_audio = on_audio or (lambda pcm, sr: None)
        self.on_event = on_event or (lambda status, detail: None)
        self.remote = remote_store          # keeps remote avatar ids per photo (see keys.RemoteAvatars)
        self.options = dict(options or {})

    # ----- set-up -----
    @classmethod
    def missing(cls, creds: Dict[str, str]) -> List[str]:
        """Labels of required credentials that are still empty."""
        return [f.label for f in cls.fields if not f.optional and not (creds.get(f.name) or "").strip()]

    @abstractmethod
    async def check_credentials(self) -> str:
        """A real request that proves the keys are accepted. Returns a short plain-words result."""

    @abstractmethod
    async def prepare(self, jpeg: bytes) -> str:
        """Make the avatar from the photo (upload / create). Returns a short plain-words result."""

    @abstractmethod
    async def start(self) -> None:
        """Open the live session. Video pictures then go to on_video."""

    async def send_text(self, text: str) -> None:
        raise ProviderError(f"{self.title} cannot say typed text.")

    async def send_audio(self, pcm16: bytes, sample_rate: int) -> None:
        raise ProviderError(f"{self.title} cannot use your microphone voice.")

    async def end_turn(self) -> None:
        return None

    async def interrupt(self) -> None:
        return None

    @abstractmethod
    async def stop(self) -> None:
        """End the session and stop billing. Safe to call twice."""

    async def remove_remote(self, pid: str) -> str:
        return f"{self.title} keeps nothing to delete."

    def session_reported(self) -> Dict[str, str]:
        """Numbers the provider itself reported for this session (e.g. credits used). Empty if none."""
        return {}


def redact(text: str, creds: Dict[str, str]) -> str:
    """Remove every credential value from a message before it is shown or logged."""
    out = str(text)
    for v in (creds or {}).values():
        v = (v or "").strip()
        if len(v) >= 6:
            out = out.replace(v, "****")
    return out
