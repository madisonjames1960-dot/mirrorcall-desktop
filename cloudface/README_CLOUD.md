# MirrorCall Cloud Face - seller guide (you run this, customers just paste a code)

Cloud Face makes the twin's face photo-real on a rented NVIDIA GPU. Customers need nothing but
an access code from you. You decide hours and price; the server counts hours for each code.

## One-time setup (about 20 minutes)
1. **RunPod account:** runpod.io -> sign up -> add credit (about $10).
2. **Make a pod:** Pods -> Deploy -> GPU **RTX 4090** (24 GB) -> template **RunPod PyTorch**.
   - Expose HTTP port: **8000**
   - Environment variables:
     - `CLOUDFACE_SECRET` = a long random password only you know (e.g. 40 random letters/numbers)
     - `IDLE_STOP_MIN` = `20`  (the pod stops itself after 20 minutes without calls - saves money)
   - Volume disk: 20 GB (keeps the engine installed between restarts)
3. **Copy MirrorCall onto the pod:** open the pod's terminal (Connect -> Web Terminal):
   `cd /workspace && git clone <your private copy of MirrorCall> MirrorCall`
   (or upload the MirrorCall folder with the pod's file upload).
4. **Install:** `bash /workspace/MirrorCall/cloudface/setup_runpod.sh`
5. **Start:** `bash /workspace/MirrorCall/cloudface/start.sh`
6. **Your server address** is shown in RunPod under Connect -> HTTP port 8000, for example
   `https://abc123xyz-8000.proxy.runpod.net`. Open `.../health` in a browser: it should say `"ok": true`.

## Selling to a customer
1. They pay you.
2. Make their code (on the pod terminal, or any computer with MirrorCall and the same secret):
   `CLOUDFACE_SECRET=yoursecret python -m cloudface.make_code --server https://abc123xyz-8000.proxy.runpod.net --customer "Acme Ltd" --hours 10 --days 30`
3. Send them the code. They open MirrorCall -> Upgrades -> Cloud Face -> paste -> Activate.
   MirrorCall tests the connection and switches Cloud Face on only if it is smooth.

## Safety built in
- Codes are signed with your secret: they can't be faked, and hours/expiry can't be changed.
- Hours are counted per customer on the server; when used up, new calls are refused.
- If the cloud or the internet fails during a call, MirrorCall switches to Standard and the call continues.
- `MAX_SESSIONS` (default 2) limits how many customers share one GPU at the same time.

## Costs to watch
- You pay RunPod while the pod is ON (RTX 4090 is roughly $0.35-$0.70/hour). Stop it when not needed;
  `IDLE_STOP_MIN` does this automatically. Price your hours above your cost.
- If the pod is stopped, start it again in RunPod before customers' calls (the address stays the same
  for the same pod).

## Phase A test: Standard vs LivePortrait on your own face (about 1 hour, under $1-3)

**Privacy first:** create the pod on **Secure Cloud** (RunPod data centres, single-tenant), not Community
Cloud (other people's machines). Your photo and clips stay on the pod's disk only until you delete them
(step 9). Nothing in this test publishes them.

**Record first (phone or laptop):** good front light, plain background, face filling about a third of the
frame, 15-30 seconds each. Put them in one folder on your laptop called `phase_a_input` (inside the
MirrorCall folder):
- `me.jpg` - a front-facing photo: eyes open, mouth closed, relaxed.
- `talk.mp4` - talk normally (count 1 to 20, say a few sentences).
- `turn.mp4` - slowly turn your head left, right, then up and down.
- `blink.mp4` - blink, smile, raise eyebrows, open your mouth wide.

**A. Quality + GPU speed (on the pod)**
1. RunPod -> Pods -> Deploy -> **Secure Cloud** -> **RTX 4090** -> template **RunPod PyTorch**, HTTP port
   **8000**, volume 20 GB, environment variable `CLOUDFACE_SECRET` = a long random password.
2. Open the pod's Web Terminal. First time only: `cd /workspace && git clone <your MirrorCall repo> MirrorCall`
3. `cd /workspace/MirrorCall && git fetch origin && git checkout animation-fixes && git pull`
4. Upload `me.jpg` and the clips into `/workspace/phase_a/input/` (Jupyter file upload).
5. Run `bash /workspace/MirrorCall/cloudface/phase_a.sh`, then download `/workspace/phase_a/results.zip`
   (side-by-side videos + `report.txt`: Part 1 quality, Part 2 performance).

**B. Real round trip from your laptop (network + GPU + network)**
6. On the pod: `CLOUDFACE_SMOOTH=1 bash /workspace/MirrorCall/cloudface/start.sh` (leave it running), and in a
   second terminal make a 1-hour test code:
   `cd /workspace/MirrorCall && python -m cloudface.make_code --server https://<pod-id>-8000.proxy.runpod.net --customer test --hours 1 --days 1`
7. On your laptop (MirrorCall folder, after install.bat): double-click **roundtrip.bat**, paste the code.
   It writes `phase_a_input/roundtrip_report.txt`.
8. Phone check (network only): open `https://<pod-id>-8000.proxy.runpod.net/latency` on your phone using
   mobile data. Screenshot it. (A phone can't run the full video test; this shows its network delay.)

**C. Clean up (important)**
9. On the pod: `rm -rf /workspace/phase_a` (deletes your photo, clips and results from the server).
10. RunPod -> your pod -> **Stop**, then **Terminate**. Stop ends GPU charges but the disk keeps charging
    (at a higher rate while stopped); Terminate deletes the disk and ends all charges.

Send back: `results.zip`, `roundtrip_report.txt`, and the phone screenshot.
