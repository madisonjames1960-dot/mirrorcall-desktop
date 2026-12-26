# MirrorCall architecture (0.6.1)

MirrorCall is a Windows desktop app (Python 3.12, PySide6/Qt, packaged with PyInstaller and Inno Setup by
the GitHub Actions build). Since 0.6.0 it has one look: **Full Look**. Face Swap (laptop and cloud GPU),
fal.ai and the AI Avatar Engines (LemonSlice, Anam AI, D-ID) were removed.

## Screens

Dashboard, Twin Studio (photo, consent, live check, the photo in use), Full Look (platform, model, key,
Save and test), Live Session, Settings (privacy, licence key, calls, tag).

## Full Look

| File | Job |
|---|---|
| `engines/full_look.py` | the engine, the platform list (`PLATFORMS`), keys and models per platform, Decart's backend (LiveKit) |
| `engines/xmax.py` | Xmax's backend: runs Xmax's official Web SDK in a hidden Edge/Chrome and swaps pictures with it |
| `assets/xmax/` | `bridge.html` / `bridge.js` (the hidden page) and `sdk/` (`@xmaxai/web-sdk` 2.2.1, MIT, SHA-256 sums) |
| `engines/xmax_fake.py` | a stand-in SDK for tests and the build self-check (`xmax_link`) |
| `engines/hold.py` | the "Reconnecting" picture while Full Look reconnects (the real face is never shown) |
| `upgrades.py` | the real connection test; Full Look is used only after it passed (`full_look_problem` says why not) |
| `ui/upgradespage.py` | the Full Look page |

Xmax link: pictures go both ways as JPEG over a WebSocket on 127.0.0.1 that needs a one-time secret. The
page ends the Xmax session when the link closes or no pictures come for 15 s (so nothing keeps costing
money). The browser uses a throw-away profile, deleted afterwards.

Adding a platform: one backend class (`start` / `send` / `close`, callbacks `on_frame`, `on_tick`,
`on_state`, `on_error`) and one entry in `PLATFORMS`.

## Pipeline

`pipeline.py`: camera -> face tracking -> Full Look -> your background picture -> tag -> MirrorCall Camera
(and OBS Virtual Camera while OBS is still installed), with audio sync (`sync.py`, `audio.py`).

## MirrorCall Camera (0.7.0)
`mirror_camera.py` + `camera/`. Windows 11: `MirrorCallCameraMF.dll`, a Media Foundation virtual camera
source (from VCamSample, MIT); MirrorCall calls `MCCam_Start` at launch (session lifetime, current user),
Windows' Frame Server loads the source, creates `Global\MirrorCallCamera1` and reads NV12 pictures from it.
Windows 10: `MirrorCallCamera64/32.dll`, a DirectShow filter (from softcam, MIT); MirrorCall is the sender
(`scCreateCamera` / `scSendFrame`). The installer registers the part that fits the PC (`regserver`).
A waiting picture is sent while no session runs.

## Built-in updates (0.6.1)
`mirrorcall/updates.py` + `mirrorcall/ui/updatebar.py`. On start MirrorCall reads `update.json` from
`https://github.com/madisonjames1960-dot/mirrorcall-desktop/releases/latest/download/` (HTTPS, GitHub hosts only).
If it names a newer version, a bar across the top offers **Update now**: the installer is downloaded, its size
and SHA-256 must match `update.json` exactly, then it runs (`/SILENT /relaunch=1`; it asks Windows for
administrator rights itself) and MirrorCall closes; the installer opens it again. User data lives in
`%APPDATA%\MirrorCall` and is never touched by the installer. The build machine publishes the release
(installer + update.json) on every push to `main`, after all tests pass. The build also proves the update
path: it installs the real 0.6.0, adds customer data, lets the new updater install the new version, and
checks the version, the reopen and that every data file is unchanged; a swapped download must be refused.

## Opening the hidden browser (0.6.1)
`engines/xmax.py` tries, in order: hidden (`--headless=new`), hidden older mode without graphics card,
then Chrome the same ways, then a minimised window parked off the screen (for PCs where a company rule,
Edge policy `HeadlessModeEnabled=0`, turns hidden mode off: on such a PC Edge stops at once with
"Headless mode is disallowed by the system admin", which 0.6.0 reported as "closed straight away").
If the first browser process hands over to a second one (Edge can do this), MirrorCall waits for the
page instead of giving up, and closes every process with its throw-away profile afterwards. Each try
is written to `%APPDATA%\MirrorCall\full-look-browser.log` (no keys), opened by **Open log**.
