# MirrorCall

Full Look for video calls on Windows. MirrorCall takes your webcam and redraws you live as the person in
your photo (face, hair, head and body), copying your movements. The result goes to Zoom, Teams, Meet,
WhatsApp and other call apps as a normal camera called **MirrorCall Camera** (no OBS needed, since 0.7.0).
It runs on a live AI video platform you connect: **Xmax** or **Decart**.

A small tag in the corner of the video ("Digital twin" by default) tells people they are seeing a digital
twin. In Settings you can change its words and corner. In Twin Studio you can put a picture behind you.

Since 0.6.0 MirrorCall is Full Look only: Face Swap, fal.ai and the AI Avatar Engines (LemonSlice, Anam,
D-ID) were removed.

---

## 1. Install (customers)

1. Download **MirrorCall-Setup.exe** (from your MirrorCall contact or https://mirrorcall.site).
2. Double-click it. If Windows says **"Windows protected your PC"**, click **More info → Run anyway**
   (shown because the installer is not code-signed yet).
3. Click **Yes** when Windows asks to allow changes, then **Next** → **Install**.
   - Python is **not** needed. Everything is inside MirrorCall.
   - The installer adds **MirrorCall Camera**, MirrorCall's own camera (see section 2b).
   - For now it still adds **OBS Studio** if the PC does not have it, and MirrorCall also sends the
     picture to "OBS Virtual Camera", so call apps already set to that camera keep working.
4. Open **MirrorCall** from the desktop shortcut.
5. **Activate:** the first time, MirrorCall shows this computer's code. Send it to your MirrorCall
   seller (the **Send on WhatsApp** button does this), paste the key you get back, then press
   **Activate**. The key works on this computer only.

Optional, for audio routing: install **VB-CABLE** from https://vb-audio.com/Cable/ and restart.

Developers working on the code: see section 7.

## 2. Use

1. **Twin Studio:** choose your photo, type your name, tick the box, do the live check (blink and smile),
   press **Create my twin**. Click a photo in the list to use it.
2. **Full Look:** pick Xmax or Decart, paste your API key, press **Save and test**. When the test passes,
   Full Look is used in your calls.
3. **Live Session** → **Start session**.
4. In your call app pick the camera **MirrorCall Camera** (Windows 11 may show it as "MirrorCall Camera
   (Windows Virtual Camera)"), and the microphone **CABLE Output** if you set "Send my voice to = CABLE
   Input" in Live Session. MirrorCall Camera is there whenever MirrorCall is open; until you press Start it
   shows a waiting picture.

The **Start call** button (Dashboard and Live Session) turns your twin on, makes an invite link on your
call server (Settings → Calls), copies it and opens the host page.

## 2b. MirrorCall Camera: which apps see it

| | Windows 11 | Windows 10 |
|---|---|---|
| Zoom, Teams, Discord, Telegram Desktop, OBS | yes | yes |
| Google Meet / any site in Chrome or Edge | yes | yes |
| WhatsApp Desktop, Windows Camera app (Store apps) | yes (Windows 11 camera) | **no**: Windows 10 does not let Store apps see software cameras |
| Phone apps | no (phones only use their own camera) | no |

Windows 11 uses a Windows 11 virtual camera that Windows' own camera service shares with every app.
Windows 10 uses a DirectShow camera, which desktop apps see. Details: `camera/README.md`. If a call app
was open before MirrorCall, close and reopen it so it lists the camera. On Windows 11, camera access for
desktop apps must be on (Settings → Privacy & security → Camera).

## 2c. The website's features in the app (0.8.0)

Everything the studio on mirrorcall.site does, the app does too, on the same account and minutes:

- **Sign in** with your mirrorcall.site email and password (Settings). The owner approves accounts.
  Minutes are shared with the website and shown on the Dashboard and Live Session.
- **Buy minutes** (Dashboard, Live Session, Settings): the owner's packs and prices, with **Buy on WhatsApp**
  and **Buy on Telegram**, custom minutes, and **2 free test minutes** on request. Nothing is paid in the app.
- **Video quality** (Live Session): Auto, Sharp or Smooth, like the website.
- **Background** (Twin Studio): My room, Blur my room, a place (8 Virtual Worlds, placed naturally), or my own
  picture.
- **Clean view** (Live Session): your look on the full screen. Click or press Esc to go back.
- **Record a video** (Live Session): records what others see (with the tag), Wide or Tall, with your voice
  matched to the look. Saved as MP4 in Videos\MirrorCall, up to 10 minutes. Minutes count like a call.
- If your look is already on in a browser or on another PC, MirrorCall asks before ending it there.
- On MirrorCall minutes the video service's name is never shown (like the website).

## 3. Full Look

| Platform | Models | Key | Price (from the platform) |
|---|---|---|---|
| Xmax (default) | X2.2 (default, up to 1080p), X2.2 Flash (720p) | https://platform.xmax.ai | about $6 an hour (X2.2) or $3 an hour (Flash); 600 free credits for new accounts |
| Decart | Lucy 2.6 (default), Lucy latest, Lucy 2.5, Lucy 2.1 | https://platform.decart.ai | about $0.02 per second |

- Paid per second on your own account; the Live Session page shows the time used.
- Each platform keeps its own key, stored only on this computer (`full_look.json` in the MirrorCall
  data folder). A new platform or model must pass its own test before it is used in calls. Without a
  passed test, Start session says why and does not start.
- If Full Look drops during a call, MirrorCall shows the last picture with "Reconnecting" and reconnects by
  itself. Your real face is never shown.
- Xmax has no Python kit, only browser and phone kits. MirrorCall runs Xmax's official Web SDK
  (`@xmaxai/web-sdk` 2.2.1, MIT, kept in `mirrorcall/assets/xmax/sdk` with SHA-256 sums) in a hidden
  Microsoft Edge (built into Windows 10/11; Chrome also works) and passes pictures to it over a private
  link on 127.0.0.1 that needs a one-time secret. The browser uses a throw-away profile. If MirrorCall
  stops, or stops sending pictures for 15 seconds, the page ends the Xmax session so nothing keeps costing
  money. Your photo is uploaded to Xmax's storage for the session, as Xmax's SDK requires.
- **Adding another platform:** write one small backend class (start / send / close) and add one entry to
  `PLATFORMS` in `mirrorcall/engines/full_look.py`.

## 4. Privacy

- Your photo and twin data are encrypted and locked to your Windows account (DPAPI), in
  `%APPDATA%\MirrorCall`.
- During a call, Full Look sends your camera video and the face photo to Xmax or Decart to make the picture.
- Settings → **Delete ALL my data** removes everything.

## 5. Status

| Part | Status |
|---|---|
| Photo checks, consent, live check | Built and tested |
| Full Look via Decart | Built and tested with stand-ins; **not yet tested live** against Decart |
| Full Look via Xmax | Built; the hidden-Edge route tested with a stand-in SDK and Xmax's real service (it refuses a fake key); **not yet tested live** with a real Xmax key |
| Hold and reconnect (real face never shown) | Built and tested |
| Digital twin tag on every frame | Built and tested |
| Your own background picture (Twin Studio, on the laptop) | Built and tested |
| MirrorCall Camera (own camera, no OBS) | Built; tested on GitHub's Windows Server 2025 (Windows 11 camera) and Server 2022 (Windows 10 camera) machines: a picture sent by MirrorCall comes out with the right colours through DirectShow and Media Foundation, under the name MirrorCall Camera. **Not yet tested in Zoom, Teams, Meet or WhatsApp themselves** |
| OBS Virtual Camera output (kept for now) | Built and tested on Windows (GitHub build machine) |
| VB-CABLE audio routing, lip sync, noise gate | Built and tested (logic) |

## 6. MirrorCall Calls (own call page)

WhatsApp on phones (and WhatsApp Desktop on Windows 10) cannot use MirrorCall Camera, so MirrorCall also has its own call page. Video and audio go straight between
the two browsers (WebRTC, encrypted); the server only connects them. Only you can create call links: they
need your **host key** (Settings → Calls, saved encrypted). Rooms allow 1 host + 1 guest and expire after
3 hours. The guest always sees an "AI twin" notice.

## 6b. Licence keys (seller)

MirrorCall only opens with a key made for that one computer. Only the seller's call server can make
keys, because only it holds the secret signing key.

- **Make a key:** open `https://mirrorcall.site/keys`, type the Key Maker password, the customer's name,
  their computer code and how long the key lasts (1 month, 3 months, 1 year or no end date) → **Make key**
  → **Copy WhatsApp message**. Save the key ID with the customer's name.
- **Switch a key off:** in Render (mirrorcall-calls → Environment) add its key ID to
  `MIRRORCALL_BLOCKED_KEYS` (IDs separated by commas). MirrorCall checks this list each time it opens,
  when online. If the server is asleep or the PC is offline, MirrorCall keeps working and checks again
  next time.
- **New computer:** the customer sends the new computer's code; make a new key (and block the old one
  if you want).
- **Server settings (Render):** `MIRRORCALL_LICENCE_SIGNING_KEY` (secret signing key),
  `MIRRORCALL_LICENCE_PASSWORD` (Key Maker password, 12+ characters, not the host key),
  `MIRRORCALL_BLOCKED_KEYS` (optional). The matching public key is `PUBLIC_KEY_B64` in
  `mirrorcall/licence.py`; a new signing key means a new installer.
- **Limits:** a key copied to another PC is refused. Because this code is public, a skilled person
  could build a copy without the check. Copies from before version 0.3.0 have no key check.

## 7. Building the installer (developers)

The installer is built automatically by GitHub on a real Windows machine every time code is
pushed to `main` (`.github/workflows/build-windows.yml`). Each build:

1. Scans the libraries for known security issues and runs all tests.
2. Builds `MirrorCall.exe` (Python included) and runs `MirrorCall.exe --selfcheck` with Python
   hidden from the machine, to prove customers do not need it.
3. Downloads the official OBS Studio installer and checks its OBS Project digital signature.
4. Makes `MirrorCall-Setup-<version>.exe` (Inno Setup).
5. Installs it silently like a customer, checks OBS and the right MirrorCall Camera part were installed,
   runs the self-check again **including a picture through MirrorCall Camera and through the OBS Virtual
   Camera**, then uninstalls and checks MirrorCall Camera is removed.

The MirrorCall Camera parts are built first (`camera-build`, Visual Studio C++) and tested on a Windows 11
family machine and a Windows 10 family machine (`camera-test`).

Download the installer: GitHub → **Actions** → latest green "Build Windows installer" run →
**Artifacts** → `MirrorCall-Setup`.

Local build on your own PC is still possible: `install.bat`, then `build.bat`. Tests: `run_tests.bat`.

To release a new version, change `__version__` in `mirrorcall/__init__.py`.

## Folder layout

```
mirrorcall/
  tracking.py      face tracking (MediaPipe)
  engines/         full_look.py (Decart), xmax.py (Xmax via hidden Edge), hold.py
  assets/xmax/     Xmax's official Web SDK + the hidden page (bridge.html, bridge.js)
  pipeline.py      camera -> tracking -> look -> background -> tag -> outputs (own thread)
  background.py    your own background picture behind you (MediaPipe selfie outline, on the laptop)
  compositor.py    1280x720 output + tag
  sync.py          audio/video timing
  audio.py         mic -> clean-up -> virtual cable
  video_out.py     camera output: MirrorCall Camera (mirror_camera.py) + OBS Virtual Camera (obs_camera.py)
camera/            MirrorCall Camera drivers: mf/ (Windows 11), ds/ (Windows 10), build.ps1
  profiles.py      twins, consent, export/delete
  secure_store.py  encryption
  licence.py       licence keys: this PC's code, key check, block-list check
  ui/              desktop app (PySide6)
callserver/        call rooms + signaling (aiohttp), host and guest pages, Key Maker (licence_keys.py)
tests/             automated tests
```
