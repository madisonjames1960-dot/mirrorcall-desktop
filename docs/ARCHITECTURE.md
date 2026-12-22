# MirrorCall architecture (0.5.0)

MirrorCall is a Windows desktop app (Python 3.12, PySide6/Qt, packaged with PyInstaller and Inno Setup by
the GitHub Actions build). It now has two kinds of engines.

## 1. MirrorCall's own looks (webcam-driven)

| Name in the picker | In the code | What it does |
|---|---|---|
| Standard | Face Swap: `engines/cloud_swap.py` (cloud GPU), `engines/local_swap.py` (laptop CPU) | your real body and room, face from the photo |
| Pro | Full Look: `engines/full_look.py` (Decart direct, via LiveKit) `engines/fal_lucy.py` (fal.ai, until Dec 27, 2026) and `engines/xmax.py` (Xmax X2.2, new in 0.5.0) | the photo takes over your whole look |

These follow `engines/base.py::TwinEngine` (webcam picture in, picture out, every frame) and run in
`pipeline.py`, which sends the result to OBS Virtual Camera. The older engines called "Standard" (CPU
animation) and "Pro" (LivePortrait / NVIDIA) were removed in 0.2.0, and there is no NVIDIA or LivePortrait
code any more. The picker shows Face Swap as Standard and Full Look as Pro. Set-up stays on the Upgrades page.

Xmax (0.5.0) has no Python SDK, so `engines/xmax.py` runs Xmax's official Web SDK (`@xmaxai/web-sdk` 2.2.1,
MIT, in `assets/xmax/sdk` with SHA-256 sums) on the page `assets/xmax/bridge.html` inside a hidden
Edge/Chrome (throw-away profile). Pictures go both ways as JPEG over a WebSocket on 127.0.0.1 that needs
a one-time secret. The page ends the Xmax session when the link closes or no pictures come for 15 s.
`engines/xmax_fake.py` is a stand-in SDK for tests and the build self-check (`xmax_link`).

## 2. AI avatar engines (photo + voice or text) - new in 0.4.0

Package `mirrorcall/avatars/`:

| File | Job |
|---|---|
| `base.py` | `AvatarProvider` interface, `Capabilities`, statuses, `SessionStats`, `redact()` |
| `lemonslice.py`, `anam.py`, `did.py` | one adapter per provider (documented API only) |
| `keys.py` | encrypted keys per provider, active engine, options, photo consents, remote avatar ids |
| `photo.py` | the photo in each provider's documented size and format (memory only, never saved) |
| `livekit_token.py` | LiveKit access tokens made locally (for LemonSlice) |
| `runner.py` | runs one provider in its own thread and asyncio loop, measures, mic in, speaker out |
| `audio_io.py` | microphone (16 kHz PCM16, 100 ms chunks), speaker, voice gate (turns) |
| `testing.py` | provider comparison tests and saved results |
| `ui/avatarpage.py` | the AI Avatar Engines page: Engines, Workspace and Provider tests tabs |

### The interface

The names you suggested, and where they live:

| Your name | MirrorCall |
|---|---|
| initializeAvatar / uploadReferenceImage / createAvatar | `prepare(jpeg)` |
| connect / startSession | `start()` |
| sendAudio | `send_audio(pcm16, rate)` + `end_turn()` |
| sendText | `send_text(text)` |
| receiveVideo | the `on_video(rgb)` callback (and `on_audio` for the avatar's voice) |
| disconnect / destroySession | `stop()` |
| getStatus | `AvatarRunner.status` / `avatars.status_of()` |
| getCapabilities | `Provider.capabilities` |
| (extra) | `check_credentials()`, `interrupt()`, `remove_remote(photo_id)` |

A provider that cannot do something raises a plain-words `ProviderError`. It never returns a fake success.
The UI shows only the controls a provider's `capabilities` allow.

### Independence and failure

- Providers never import each other. Face Swap and Full Look never import `avatars/`.
- A missing key only marks that provider "Not configured". The app, the other providers and Standard/Pro
  work normally.
- A provider that fails (bad key, outage, disconnect) shows "Error" with the reason. Nothing crashes,
  because every call runs in the session's own thread with a time limit.
- An engine is activated only after its real connection test passed. MirrorCall never picks an unset engine.
- Switching engines in the workspace stops the current session (stops its billing) and starts the new one,
  with no restart.

### Adding a provider later

1. Write `mirrorcall/avatars/<name>.py` with a subclass of `AvatarProvider` (fields, capabilities, the
   methods it really supports).
2. Add it to `_providers()` in `mirrorcall/avatars/__init__.py`.
3. Add its tests to `tests/test_avatars.py` with a local stand-in server.

The page, key storage, consent, workspace and tests pick it up by themselves.
