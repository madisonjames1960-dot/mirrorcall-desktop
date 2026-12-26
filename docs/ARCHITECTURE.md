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

## Sign in with a mirrorcall.site account (0.7.0)
- `mirrorcall/account.py`. MirrorCall opens with an approved mirrorcall.site account (the owner approves
  or pauses accounts on the website's owner page), or with an older MirrorCall key (`licence.py`).
- Sign-in sends email + password once to `POST /api/auth {action: appLogin}` with the header
  `X-MirrorCall-App: 1` (no Origin, no cookie). The website returns an app token (`mca_...`, 90 days,
  stored hashed in `mc_sessions`); the app keeps it encrypted (SecureStore/DPAPI), never the password.
- Start-up: `GET /api/auth?action=me` with the token. Approved = opens. Pending or paused = the sign-in
  screen says why. Offline: an account checked in the last 3 days still opens. While open, it checks
  again every 30 minutes; pausing the account (which also signs it out) closes the app.
- Full Look platform "MirrorCall minutes": `/api/studio` start (short-lived Xmax key for one session),
  beat every 10 s, stop - the same calls as the website studio, so minutes come off one balance and
  only one session per account runs at a time (a new start takes over).
- The website accepts app calls only on `/api/auth` (appLogin, appLogout, me) and `/api/studio`; the
  owner page's actions never accept an app token.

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
