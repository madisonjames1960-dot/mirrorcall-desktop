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

## Phase A test: Standard vs LivePortrait on your own face (about 1 hour, ~$1-3)

**Record first (on your phone or laptop):** good front light, plain background, face filling about a third of the frame, 15-30 seconds each.
- `me.jpg` - a front-facing photo: eyes open, mouth closed, relaxed.
- `talk.mp4` - talk normally (count 1 to 20, say a few sentences).
- `turn.mp4` - slowly turn your head left, right, then up and down.
- `blink.mp4` - blink, smile, raise eyebrows, open your mouth wide.

**Run on the GPU:**
1. Start your pod in RunPod (RTX 4090). Open its Web Terminal.
2. Get the test code: `cd /workspace/MirrorCall && git fetch origin && git checkout animation-fixes && git pull`
3. Upload the photo and clips into `/workspace/phase_a/input/` (Jupyter or the pod's file upload).
4. Run: `bash /workspace/MirrorCall/cloudface/phase_a.sh`
5. Download `/workspace/phase_a/results.zip`: one side-by-side video per clip, plus `report.txt` with the speed numbers.

**Delay test (from where your customers are):** run `bash /workspace/MirrorCall/cloudface/start.sh`, then open
`https://<pod-address>-8000.proxy.runpod.net/latency` on your laptop and on your phone (mobile data).
Screenshot both results.

**Then stop the pod** in RunPod so it stops charging.
