#!/usr/bin/env bash
# MirrorCall Phase A - one command on a RunPod GPU pod (PyTorch template, RTX 4090 or similar).
#
# 1. Put your photo as  /workspace/phase_a/input/me.jpg  and your clips (mp4/mov) in the same folder.
# 2. Run:   bash /workspace/MirrorCall/cloudface/phase_a.sh
# 3. Download /workspace/phase_a/results.zip  (videos + report). Then STOP the pod in RunPod.
set -euo pipefail
IN=/workspace/phase_a/input
OUT=/workspace/phase_a/results
mkdir -p "$IN" "$OUT"
if [ ! -f "$IN/me.jpg" ]; then
  echo "Put your photo at $IN/me.jpg (and your clips next to it), then run this again."; exit 1
fi
echo "== 1/4 Engine + model files (first time only, about 5 minutes) =="
if [ ! -d /workspace/LivePortrait/pretrained_weights/liveportrait ]; then
  bash /workspace/MirrorCall/cloudface/setup_runpod.sh
fi
echo "== 2/4 Face tracking packages =="
(apt-get update -qq && apt-get install -y -qq libgl1 libglib2.0-0 >/dev/null) || true
pip uninstall -y -q opencv-python-headless opencv-python 2>/dev/null || true   # one OpenCV only (avoids a clash)
pip install -q "mediapipe==0.10.21" "opencv-contrib-python==4.10.0.84" scipy cryptography psutil
echo "== 3/4 Test: Standard vs LivePortrait on your clips =="
cd /workspace/MirrorCall
LIVEPORTRAIT_DIR=/workspace/LivePortrait python -m cloudface.phase_a --photo "$IN/me.jpg" --out "$OUT"
echo "== 4/4 Packing results =="
cd /workspace/phase_a && rm -f results.zip && python -c "import shutil; shutil.make_archive('results', 'zip', 'results')"
echo
echo "Done. Download /workspace/phase_a/results.zip"
echo "Delay test from Nigeria: start the server (bash /workspace/MirrorCall/cloudface/start.sh),"
echo "then open  https://<your-pod-address>-8000.proxy.runpod.net/latency  on your laptop AND phone."
