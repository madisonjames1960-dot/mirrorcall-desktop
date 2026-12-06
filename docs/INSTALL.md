# MirrorCall - install and set-up guide

## A. Customers (and you, on your own laptop) - no Python needed

1. Download **MirrorCall-Setup-x.y.z.exe** (GitHub -> Actions -> latest green "Build Windows
   installer" run -> Artifacts -> `MirrorCall-Setup`; later from mirrorcall.site).
2. Double-click it. If Windows says "Windows protected your PC": **More info -> Run anyway**
   (the installer is not code-signed yet).
3. Click **Yes**, then **Next -> Install**. If OBS Studio (the virtual camera) is missing, it is
   installed automatically.
4. Open **MirrorCall** from the desktop.
5. **Twin Studio:** choose a front-facing photo (eyes open, mouth closed, good light), type your
   name, tick consent, **Start live check** (blink and smile), **Create my twin**.
6. **Live Session -> Start session.** Sit still, relaxed, looking straight for 1 second while it
   calibrates. If the status says "Hold your head still" or "Close your mouth", do that.
7. In Zoom / Teams / Meet / MirrorCall Calls: camera **OBS Virtual Camera**.
   For lip-sync with Cloud Face or Pro, set Live Session -> "Send my voice to" = **CABLE Input**
   (install VB-CABLE once), and pick **CABLE Output** as the microphone in the call app.

Engines are chosen automatically: Pro (if installed and it passed its speed test here) ->
Cloud Face (if you have an access code and its connection test passed) -> Standard (always
works). If Pro or Cloud fails during a call, MirrorCall switches to Standard and the call continues.

**Full body (optional):** Twin Studio -> Full body -> record a sitting video (and optionally
raise-hand and wave videos), then Live Session -> tick **Full body**. Step-by-step guide with tips:
`docs/FULL_BODY_GUIDE.md`.

## B. Pro - photo-real on your own NVIDIA graphics card (optional)

Needs: NVIDIA RTX card with 6 GB+ graphics memory (8 GB best), latest NVIDIA driver, 10 GB free
disk, internet for a one-time 3 GB download.

1. MirrorCall -> **Upgrades** -> tick **Show the Pro option** (seller switch).
2. If the computer qualifies, click **Install Pro Pack**. A window shows the progress
   (10-40 minutes). Don't close it.
3. When it finishes, MirrorCall tests Pro here automatically and switches it on **only** if it runs
   smoothly (24+ frames per second). Otherwise it explains why and keeps Standard/Cloud.

Support check (sends nothing anywhere): `"C:\Program Files\MirrorCall\MirrorCall.exe" --pro-check
%USERPROFILE%\Desktop\pro-check.json` writes a report and `pro-check.jpg` with sample twin frames.

To remove Pro: uninstalling MirrorCall deletes the Pro Pack too (`%LOCALAPPDATA%\MirrorCall\pro_pack`).

## C. Cloud Face - your GPU server on RunPod (seller)

1. RunPod -> Pods -> Deploy -> **Secure Cloud** -> **RTX 4090** -> template **RunPod PyTorch**.
   Expose HTTP port **8000**, volume 20 GB, environment variables:
   `CLOUDFACE_SECRET` = a long random password, `IDLE_STOP_MIN` = `20`.
2. Open the pod's **Jupyter** and upload **MirrorCall-CloudFace-Server.sh** (from the build's
   `MirrorCall-CloudFace-Server` artifact) into `/workspace`.
3. Web Terminal: `bash /workspace/MirrorCall-CloudFace-Server.sh auto`
   (first time installs about 5-10 minutes, then starts and prints your server address).
   Optional: set the pod's **Container Start Command** to that same line so it starts by itself.
4. Make a customer code (second terminal):
   `bash /workspace/MirrorCall-CloudFace-Server.sh code "Acme Ltd" 10 30` (10 hours, 30 days).
5. Customer: MirrorCall -> Upgrades -> paste code -> **Activate** (it tests the connection first).
6. Not in use: **Stop** the pod (GPU billing stops; the disk still costs a little).
   Finished for good: **Terminate**.

Phase A test on the same pod: upload `me.jpg` + clips to `/workspace/phase_a/input/`, run
`bash /workspace/MirrorCall-CloudFace-Server.sh phase-a`, download `/workspace/phase_a/results.zip`,
then `... clean`. From your laptop: `roundtrip.bat` (developer copy) measures the real round trip.

## D. Developers

`install.bat` (Python 3.12) -> `run.bat`. Tests: `run_tests.bat`. Installer: built by GitHub
Actions on every push/PR (`.github/workflows/build-windows.yml`).
