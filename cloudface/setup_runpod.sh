#!/usr/bin/env bash
# MirrorCall cloud Face Swap - one-time setup on a RunPod GPU pod (PyTorch template, RTX 4090 or similar).
# Run in the pod's terminal:   bash /workspace/MirrorCall/cloudface/setup_runpod.sh
set -euo pipefail
cd /workspace
echo "== 1/3 Python packages =="
pip install -q -r /workspace/MirrorCall/cloudface/requirements.txt
pip install -q onnxruntime-gpu
echo "== 2/3 Face Swap model files (about 1.07 GB; inswapper_128 is a non-commercial model) =="
mkdir -p /workspace/models
for f in inswapper_128.onnx arcface_w600k_r50.onnx gfpgan_1.4.onnx; do
  [ -f /workspace/models/$f ] || wget -q -O /workspace/models/$f \
    https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/$f
done
echo "== 3/3 Quick check on the GPU =="
cd /workspace/MirrorCall
python -c "from cloudface.renderers import SwapRenderer; r=SwapRenderer(); print('Face Swap on:', r.gpu, r.sw.providers)"
echo
echo "Setup done. Start the server with:  bash /workspace/MirrorCall/cloudface/start.sh"
