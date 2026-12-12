#!/usr/bin/env bash
# MirrorCall Cloud Face - one-time setup on a RunPod GPU pod (PyTorch template, RTX 4090 or similar).
# Run in the pod's terminal:   bash /workspace/MirrorCall/cloudface/setup_runpod.sh
set -euo pipefail
cd /workspace
echo "== 1/5 LivePortrait engine for Twin mode (MIT licence) =="
if [ ! -d LivePortrait ]; then
  git clone https://github.com/KlingTeam/LivePortrait
  git -C LivePortrait checkout 9b294b3d0536135442ea73cb01e6cb3ca7029dd3   # the exact version MirrorCall was built against
fi
echo "== 2/5 Python packages =="
pip install -q -r /workspace/MirrorCall/cloudface/requirements.txt
pip install -q pyyaml tyro rich imageio "huggingface_hub[cli]"
echo "== 3/5 AI model files for Twin mode (about 500 MB) =="
huggingface-cli download KwaiVGI/LivePortrait --local-dir LivePortrait/pretrained_weights \
  --include "liveportrait/base_models/*" "liveportrait/retargeting_models/*"
echo "== 4/5 Face Swap mode (personal use only: inswapper_128 is a non-commercial model) =="
pip install -q onnxruntime-gpu "onnx==1.17.0"
mkdir -p /workspace/models
for f in inswapper_128.onnx arcface_w600k_r50.onnx gfpgan_1.4.onnx; do
  [ -f /workspace/models/$f ] || wget -q -O /workspace/models/$f \
    https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/$f
done
echo "== 5/5 Quick check on the GPU =="
cd /workspace/MirrorCall
python -c "from cloudface.renderers import LivePortraitRenderer; r=LivePortraitRenderer('/workspace/LivePortrait'); print('Twin mode GPU:', r.gpu)"
python -c "from cloudface.renderers import SwapRenderer; r=SwapRenderer(); print('Face Swap mode on:', r.gpu, r.sw.providers)"
echo
echo "Setup done. Start the server with:  bash /workspace/MirrorCall/cloudface/start.sh"
