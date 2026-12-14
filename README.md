# MirrorCall

A live digital twin for video calls. You upload your own photo, and MirrorCall animates it with
your real head and face movements from your webcam. Zoom, Teams or Meet see it as a normal camera.
Every frame carries an "AI-generated video" label.

**Cost: $0.** Everything runs on your own computer. No subscriptions, no API keys, no accounts.

---

## 1. Install (customers)

1. Download **MirrorCall-Setup.exe** (from your MirrorCall contact or https://mirrorcall.site).
2. Double-click it. If Windows says **"Windows protected your PC"**, click **More info → Run anyway**
   (shown because the installer is not code-signed yet).
3. Click **Yes** when Windows asks to allow changes, then **Next** → **Install**.
   - Python is **not** needed. Everything is inside MirrorCall.
   - If the PC does not have **OBS Studio**, the installer adds it automatically. It provides the
     "OBS Virtual Camera" that Zoom, Teams, Meet and MirrorCall's own call page use.
4. Open **MirrorCall** from the desktop shortcut.

Optional, for audio routing: install **VB-CABLE** from https://vb-audio.com/Cable/ and restart.

Developers working on the code: see section 9.

## 2. Use

1. Open **MirrorCall** from the desktop shortcut (developers: `run.bat`).
2. **Twin Studio**
   - Choose a photo of yourself: front-facing, eyes open, mouth closed, good light.
   - Type your name and tick the consent box.
   - Press **Start live check**, then blink and smile.
   - Press **Create my twin**.
3. **Live Session** → **Start session**.
   - Sit still with a relaxed face for 1 second (it calibrates).
   - Move your head, blink, smile, talk. The twin follows.
4. In **Zoom / Teams / Meet**:
   - Camera: **OBS Virtual Camera**
   - Microphone: your normal mic, **or** **CABLE Output** if you set
     "Send my voice to = CABLE Input" in Live Session (this adds noise clean-up and keeps lips in sync).

Tip: press **Re-calibrate** any time the twin's resting face looks off.

## 3. Check speed on your laptop

Double-click **benchmark.bat**. It prints how many frames per second your computer can make.
Please send me the result - it tells us exactly what your laptop can do.

## 4. What it does today (honest status)

| Feature | Status |
|---|---|
| Upload photo + quality checks | Built and tested |
| Consent + live presence check (blink + smile) | Built and tested (logic); camera part needs your real webcam |
| Face tracking (MediaPipe, 478 points) | Built and tested |
| Twin follows head tilt, nods, position | Built and tested |
| Blinking, eyebrows, smiling, mouth open/close | Built and tested |
| Keeps your exact identity (uses your real photo pixels) | Built and tested |
| Auto quality (lowers detail if the laptop is too slow) | Built and tested |
| AI-generated label on every frame | Built and tested |
| Lip sync timing (holds video to match audio delay) | Built and tested (logic) |
| Noise gate + no-clipping audio | Built and tested |
| Encrypted photo storage, delete all, export | Built and tested (Windows key lock needs Windows to verify) |
| OBS Virtual Camera output | Built; **not yet tested on Windows** |
| VB-CABLE audio routing | Built; **not yet tested on Windows** |
| Real webcam on your laptop | **Not yet tested** (tests used a simulated camera) |

All 32 automated tests pass (`run_tests.bat`). Measured speed on my test machine (2-core server CPU,
no GPU): about 13 ms per frame = plenty for 20-30 FPS. **Your laptop is not measured yet** - run
benchmark.bat.

## 5. Known limits of the free Lite engine

- It bends your 2D photo. Small head turns look good; big side turns (more than ~25°) look flat.
  The "Movement limit" slider stops ugly stretching.
- Teeth come from your photo if it shows teeth; otherwise the open mouth is drawn dark.
- It looks natural for small movements, but it is not fully photo-real.
- Your voice is your own voice (no voice changing). That is the lowest delay and the most honest.

## 6. Upgrade path (already designed in)

The twin engine is a plug-in (`mirrorcall/engines/`). When you get a laptop with an NVIDIA GPU:
- Add the **LivePortrait** engine (photo-real, MIT licence; we replace its non-commercial face
  detector with MediaPipe). It is already listed in Settings as "planned".
- Optional voice conversion plugs into `audio.VoiceConverter` (falls back to your real voice on error).

Nothing else in the app has to change.

## 7. MirrorCall Calls – your own video calls (Stage 1 done)

WhatsApp blocks virtual cameras, so MirrorCall has its own call page. The other person
opens a link in their phone browser (Chrome or Safari). No app, no account, $0.

**Start a call (on your laptop):**
1. Start MirrorCall (run.bat) and turn the twin ON, so "OBS Virtual Camera" shows your twin.
2. Double-click **call.bat**. A black window opens (keep it open) and your browser opens the host page.
3. Type your name, click **Allow camera & mic**. Pick **OBS Virtual Camera** as the camera and
   **CABLE Output** as the microphone (for the processed voice).
4. Click **Create call link**, then **Send on WhatsApp** or **Copy link**.
5. Your guest taps the link, reads the AI-twin notice, and joins.

**Stage 1 limit:** the call server runs on your laptop, so the link only works on the same
computer (good for testing with two browser tabs). Stage 2 puts the server online for free so
phones anywhere can join.

How it works: video and audio go straight between the two browsers (WebRTC, encrypted).
The server only connects them and never sees the video. Only you can create call links:
they need your **host key** (saved in `%APPDATA%\MirrorCall\call_host_key.txt`). Rooms
allow 1 host + 1 guest and expire after 3 hours. The guest always sees an "AI twin" label.

## 7c. Upgrades (Standard / Pro / Cloud)

Open **Upgrades** in the menu. MirrorCall checks this computer's graphics card:
- **Standard** works on every laptop (always available).
- **Pro** (photo-real, NVIDIA graphics card, 6 GB+): offered only if this computer can run it.
  After it is installed, MirrorCall runs a real speed test here and switches it on only if it is smooth.
- **Cloud** (rented graphics server, priced per hour): recommended when this computer can't run Pro.
Requests open WhatsApp to the seller with this computer's details filled in.
If any engine fails during a call, MirrorCall switches to Standard by itself and the call continues.

## 7d. Cloud Face (photo-real, on a cloud GPU)

**Customers:** Upgrades -> Cloud Face -> paste the access code you bought -> **Activate**.
MirrorCall tests the connection (speed and delay) and switches Cloud Face on only if it is smooth.
During calls the Live Session screen shows the cloud delay and hours left. If the internet or the
cloud fails, MirrorCall switches to Standard by itself and the call continues.

**Face Swap mode (personal use only):** with an active access code, choose **Upgrades -> Cloud mode ->
Face Swap**. Your real webcam picture (body, hands, room) goes to the cloud GPU and comes back with the
chosen face (the twin photo from Twin Studio) drawn over yours. MirrorCall tests it first and only uses it
if it is smooth; if the cloud drops, it switches to the Standard twin. It needs strong internet.
The swap model is licensed for non-commercial use only - see LICENSES.md.

**Test Face Swap free on your laptop (no cloud GPU):** Upgrades -> "Test Face Swap free on this laptop"
-> Download test files (about 1.07 GB, once - includes the face sharpener) -> Check speed -> tick "Use the Face Swap test in my next live session".
It runs on your normal processor, so it is slow (often about 1 picture per second or less) - it shows the
look, not a smooth call. Personal use only (the swap model's licence is non-commercial).

**Seller (you):** set up the GPU server and make access codes - see `cloudface/README_CLOUD.md`.

## 7b. Next stages (also $0)

1. **Stage 2 – online:** host the call server free (e.g. Render) so phones can join from anywhere,
   plus an optional free TURN relay for strict mobile networks.
2. **Stage 3 – inside the app:** a "Call" button in MirrorCall that starts everything for you.
3. Native mobile apps later, when there is budget for the Apple developer account ($99/year).

## 8. Privacy

- Your photo and twin data are encrypted and locked to your Windows account (DPAPI).
- Stored in `%APPDATA%\MirrorCall`. Nothing is uploaded.
- Settings → **Delete ALL my data** removes everything.

## 9. Building the installer (developers)

The installer is built automatically by GitHub on a real Windows machine every time code is
pushed to `main` (`.github/workflows/build-windows.yml`). Each build:

1. Scans the libraries for known security issues and runs all tests.
2. Builds `MirrorCall.exe` (Python included) and runs `MirrorCall.exe --selfcheck` with Python
   hidden from the machine, to prove customers do not need it.
3. Downloads the official OBS Studio installer and checks its OBS Project digital signature.
4. Makes `MirrorCall-Setup-<version>.exe` (Inno Setup).
5. Installs it silently like a customer, checks OBS was installed, runs the self-check again
   **including sending frames to the OBS Virtual Camera**, then uninstalls.

Download the installer: GitHub → **Actions** → latest green "Build Windows installer" run →
**Artifacts** → `MirrorCall-Setup`.

Local build on your own PC is still possible: `install.bat`, then `build.bat`.

To release a new version, change `__version__` in `mirrorcall/__init__.py`.

## Folder layout

```
mirrorcall/
  tracking.py      face tracking (MediaPipe)
  engines/         twin engines (lite_warp.py = current; slot for GPU engines)
  pipeline.py      camera -> tracking -> twin -> sync -> outputs (own thread)
  compositor.py    1280x720 output + AI label
  sync.py          audio/video timing
  audio.py         mic -> clean-up -> virtual cable
  video_out.py     virtual camera output (uses obs_camera.py)
  obs_camera.py    writes frames to the OBS Virtual Camera (MirrorCall's own code)
  profiles.py      twins, consent, export/delete
  secure_store.py  encryption
  ui/              desktop app (PySide6)
cloudface/         Cloud Face GPU server (runs on RunPod) + access codes + seller guide
callserver/
  server.py        call rooms + signaling (aiohttp)
  static/          host page, guest page (WebRTC)
tests/             automated tests
```

## Face Swap only (this version)

MirrorCall runs as a **Face Swap app**: your real body, hands, clothes and room - moving exactly as you
move - with the face from your reference photo. (The older twin modes are kept in the code but hidden:
`face_swap_only` setting.)

- **Skin match** (Twin Studio, on by default): neck, arms and hands take the skin colour of the swapped
  face - the reference face as it looks in your room's light. Only bare skin in the neck/arm/hand areas
  changes; your face (Face Swap's work), clothes and room stay exactly as filmed.
- **If Face Swap drops**: the last swapped picture is shown dimmed with "Reconnecting Face Swap..." and it
  reconnects by itself - the real face is never shown.
- The skin step runs in its own thread (about 60 ms per picture on a 2-core test machine).

## Full Look (Decart) - the photo takes over the whole look

Upgrades -> **Full Look**: paste your own Decart API key (platform.decart.ai; new accounts get free test
credits) -> **Save and test** (about 10 seconds; shows a real picture and the speed) -> **Use in calls: Full
Look**. Your webcam is sent to Decart's realtime model (Lucy 2.1) with your face photo as the character
reference; Decart redraws every picture - face, hair, head and body - as that person doing your movements.

- Paid per second on your Decart account; the Live page shows the seconds used in the session.
- The key is stored only on this computer (`decart_key.txt` in the MirrorCall data folder).
- If Decart or the internet drops: "Reconnecting Full Look..." and it reconnects by itself - the real camera
  picture is never shown.
- The result is AI-generated: it can look slightly different from a camera picture.

### Full Look platforms (plug-ins)

Upgrades -> Full Look -> **Platform**: *fal.ai - Decart Lucy 2.6* (default) or *Decart - Lucy 2.1 (direct)*.
Each platform keeps its own key (stored in `full_look.json` in the MirrorCall data folder) and must pass its
own test. A new platform is added in code as one small backend class (start / send / close) plus one entry
in `PLATFORMS` (`mirrorcall/engines/full_look.py`) - the rest of the app stays the same.
