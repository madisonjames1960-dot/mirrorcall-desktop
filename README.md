# MirrorCall

Live looks for video calls on Windows. MirrorCall takes your webcam, changes how you look, and sends the
result to Zoom, Teams or Meet as a normal camera (OBS Virtual Camera). There are two looks:

- **Face Swap** - your real body, hands, clothes and room, moving exactly as you move, with the face from
  your photo.
- **Full Look** - the person in your photo takes over your whole look (face, hair, head and body), doing
  your movements. It runs on a live AI video platform you connect: **Xmax**, **Decart** or **fal.ai**.

A small, faint tag in the corner of the video ("Digital twin" by default) tells people they are seeing a
digital twin. In Settings you can change its words and pick which corner it sits in.

In Twin Studio you can also put a picture of your choice behind you. The Full Look platforms can only
change a background from words, so MirrorCall does this part on your laptop, for free.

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
5. **Activate:** the first time, MirrorCall shows this computer's code. Send it to your MirrorCall
   seller (the **Send on WhatsApp** button does this), paste the key you get back, then press
   **Activate**. The key works on this computer only.

Optional, for audio routing: install **VB-CABLE** from https://vb-audio.com/Cable/ and restart.

Developers working on the code: see section 7.

## 2. Use

1. **Twin Studio**
   - Choose the face photo: front-facing, eyes open, mouth closed, good light.
   - Type your name and tick the consent box.
   - Press **Start live check**, then blink and smile.
   - Press **Create my twin**.
2. **Upgrades** - set up a look (section 3).
3. **Live Session** → **Start session**.
4. In **Zoom / Teams / Meet**:
   - Camera: **OBS Virtual Camera**
   - Microphone: your normal mic, **or** **CABLE Output** if you set
     "Send my voice to = CABLE Input" in Live Session (this adds noise clean-up and keeps lips in sync).

The **Start call** button (Dashboard and Live Session) turns the look on, makes an invite link on your
call server (Settings → Calls), copies it and opens the host page. The guest opens the link in a phone
browser, no app needed.

## 3. The looks (Upgrades page)

### Face Swap on this laptop (free, slow)
Download test files (about 1.07 GB, once) → **Check speed** → tick **Use the Face Swap test in my next
live session**. It runs on the normal processor, so it is slow (often about 1 picture per second or less).
It shows the look, not a smooth call.

### Face Swap on a cloud GPU (smooth, for real calls)
Paste the access code you bought → **Activate**. MirrorCall tests the connection (speed and delay) and
switches it on only if it is smooth. The Live Session screen shows the cloud delay and hours left.
Seller setup (GPU server and access codes): `cloudface/README_CLOUD.md`.

**Face Swap look:** High quality (sharper eyes, teeth and skin) and "show my real mouth". **Skin match**
(Twin Studio, on by default): neck, arms and hands take the skin colour of the swapped face. Clothes and
room stay as filmed.

The swap model is licensed for non-commercial use only - see LICENSES.md.

### Full Look (Xmax, Decart or fal.ai)
Choose **Platform** and **Model**, paste your own API key → **Save and test** (about 10 seconds; shows a
real picture and the speed) → **Use in calls: Full Look**.

| Platform | Models | Key | Price (from the platform) |
|---|---|---|---|
| fal.ai | Lucy 2.5 (default), Lucy 2.6 - fal stops all Decart Lucy models on Dec 27, 2026 (hidden from then on; use Decart direct) | https://fal.ai/dashboard/keys | about $0.02 per second |
| Decart (direct) | Lucy 2.6 (default), Lucy latest, Lucy 2.5, Lucy 2.1 | https://platform.decart.ai | about $0.02 per second |
| Xmax | X2.2 (default, up to 1080p), X2.2 Flash (720p) | https://platform.xmax.ai | about $6 an hour (X2.2) or $3 an hour (Flash); 600 free credits for new accounts |

- Paid per second on your own account; the Live Session page shows the time used.
- Each platform keeps its own key, stored only on this computer (`full_look.json` in the MirrorCall
  data folder). A new platform or model must pass its own test before it is used in calls.
- The result is AI-generated, so it can look slightly different from a camera picture.
- The fal.ai connection follows fal's own Lucy client step by step (`@fal-ai/client` 1.11,
  `src/realtime/lucy.js`): model input first, then `ready` (with or without STUN/TURN servers, or a separate
  `iceservers` message, or Google's STUN after 1 second), WebRTC offer, `icecandidate`s kept until the
  `answer`, a repeated answer ignored. `tests/test_fulllook.py` plays fal's side in each of these ways.
- Xmax has no Python kit, only browser and phone kits. MirrorCall runs Xmax's official Web SDK
  (`@xmaxai/web-sdk` 2.2.1, MIT, kept in `mirrorcall/assets/xmax/sdk` with SHA-256 sums) in a hidden
  Microsoft Edge (built into Windows 10/11; Chrome also works) and passes pictures to it over a private
  link on 127.0.0.1 that needs a one-time secret. The browser uses a throw-away profile. If MirrorCall
  stops, or stops sending pictures for 15 seconds, the page ends the Xmax session so nothing keeps costing
  money. Your photo is uploaded to Xmax's storage for the session, as Xmax's SDK requires.
  `tests/test_xmax.py` runs the whole route through a real hidden Edge with a stand-in for the SDK.

**Your fal.ai balance and usage** (Upgrades page, under Full Look, when fal.ai is chosen): what is left on
your fal.ai account, about how many minutes of Full Look that is, what you spent in the last 30 days (per
day and per model), a warning under $5, and an **Add credit on fal.ai** button. During a Full Look call
the Live Session page shows the balance too (read at the start, then every 5 minutes).
fal.ai's normal "API" key (the one that runs Full Look) can't read billing, so make a second key on
https://fal.ai/dashboard/keys with the **Billing** preset and paste it in the billing key box. That key
can only read - it can't run models or spend money. It is saved encrypted on this computer
(`fal_billing_key.bin`). Figures come from fal.ai's own usage API (`/v1/account/billing`,
`/v1/models/usage`); the final bill is on fal.ai.

**Adding another platform:** write one small backend class (start / send / close) and add one entry to
`PLATFORMS` in `mirrorcall/engines/full_look.py` (its title, key page, price and models). The rest of the
app stays the same. Each service has its own connection method, so each needs its own backend.

### If a look drops during a call
MirrorCall shows the last picture with "Reconnecting" and reconnects by itself. Your real face is never
shown.


### AI Avatar Engines (LemonSlice, Anam AI, D-ID)
A live, talking digital human made from one photo, driven by your microphone voice or by text you type
(not by your webcam). Open **AI Avatar Engines**:
- **Engines:** paste your own key for each provider, then **Save keys**, **Test connection** and
  **Activate engine**. Keys are encrypted on this computer.
- **Workspace:** choose a photo, then **Start session**. A consent box names the provider before the photo
  is sent. Type and press **Say**, or turn the **Microphone** on. Press **Stop** to end billing.
- **Provider tests:** run the same photo on each provider and compare.

| Provider | Typed text | Your voice | Extra |
|---|---|---|---|
| LemonSlice | - | Yes | needs a free LiveKit Cloud project |
| Anam AI | Yes | Yes (one mode per session) | free plan includes the API |
| D-ID | Yes | - | face only (photo "talk" agent) |

Details: docs/PROVIDER_INTEGRATION.md, docs/API_CONFIGURATION.md, docs/PROVIDER_TESTING.md, docs/ARCHITECTURE.md.

## 4. Privacy

- Your photo and twin data are encrypted and locked to your Windows account (DPAPI), in
  `%APPDATA%\MirrorCall`.
- During a call, cloud Face Swap and Full Look send your camera video and the face photo to that service to
  make the picture. The laptop test sends nothing.
- Settings → **Delete ALL my data** removes everything.

## 5. Status

| Part | Status |
|---|---|
| Photo checks, consent, live check | Built and tested |
| Face Swap on this laptop | Built and tested |
| Face Swap on a cloud GPU | Built and tested against the server code with a test renderer; the real GPU server is run by the seller |
| Full Look via fal.ai and Decart | Built and tested with stand-ins; **not yet tested live** against fal.ai or Decart |
| Full Look via Xmax | Built; the hidden-Edge route tested with a stand-in SDK; **not yet tested live** with a real Xmax key |
| Hold and reconnect (real face never shown) | Built and tested |
| Digital twin tag on every frame | Built and tested |
| Your own background picture (Twin Studio, both looks, on the laptop) | Built and tested |
| OBS Virtual Camera output | Built and tested on Windows (GitHub build machine) |
| VB-CABLE audio routing, lip sync, noise gate | Built and tested (logic) |

## 6. MirrorCall Calls (own call page)

WhatsApp blocks virtual cameras, so MirrorCall has its own call page. Video and audio go straight between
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
5. Installs it silently like a customer, checks OBS was installed, runs the self-check again
   **including sending frames to the OBS Virtual Camera**, then uninstalls.

Download the installer: GitHub → **Actions** → latest green "Build Windows installer" run →
**Artifacts** → `MirrorCall-Setup`.

Local build on your own PC is still possible: `install.bat`, then `build.bat`. Tests: `run_tests.bat`.

To release a new version, change `__version__` in `mirrorcall/__init__.py`.

## Folder layout

```
mirrorcall/
  tracking.py      face tracking (MediaPipe)
  engines/         the looks: local_swap.py, cloud_swap.py, full_look.py (+ fal_lucy.py), hold.py
  faceswap.py      the Face Swap model code (laptop test and cloud server)
  body.py          skin match for neck, arms and hands
  pipeline.py      camera -> tracking -> look -> background -> tag -> outputs (own thread)
  background.py    your own background picture behind you (MediaPipe selfie outline, on the laptop)
  compositor.py    1280x720 output + tag
  sync.py          audio/video timing
  audio.py         mic -> clean-up -> virtual cable
  video_out.py     virtual camera output (uses obs_camera.py)
  profiles.py      twins, consent, export/delete
  secure_store.py  encryption
  licence.py       licence keys: this PC's code, key check, block-list check
  ui/              desktop app (PySide6)
cloudface/         cloud Face Swap GPU server (runs on RunPod) + access codes + seller guide
callserver/        call rooms + signaling (aiohttp), host and guest pages, Key Maker (licence_keys.py)
tests/             automated tests
```
