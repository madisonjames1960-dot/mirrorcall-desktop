#!/usr/bin/env bash
# MirrorCall Cloud Face - one-time setup on a RunPod GPU pod (PyTorch template, RTX 4090 or similar).
# Run in the pod's terminal:   bash /workspace/MirrorCall/cloudface/setup_runpod.sh
set -euo pipefail
cd /workspace
echo "== 1/4 LivePortrait engine (MIT licence) =="
if [ ! -d LivePortrait ]; then
  git clone https://github.com/KlingTeam/LivePortrait
  git -C LivePortrait checkout 9b294b3d0536135442ea73cb01e6cb3ca7029dd3   # the exact version MirrorCall was built against
fi
echo "== 2/4 Python packages =="
pip install -q -r /workspace/MirrorCall/cloudface/requirements.txt
pip install -q pyyaml tyro rich imageio "huggingface_hub[cli]"
echo "== 3/4 AI model files (about 500 MB) =="
huggingface-cli download KwaiVGI/LivePortrait --local-dir LivePortrait/pretrained_weights \
  --include "liveportrait/base_models/*" "liveportrait/retargeting_models/*"
echo "== 4/4 Quick check on the GPU =="
cd /workspace/MirrorCall
python -c "from cloudface.renderers import LivePortraitRenderer; r=LivePortraitRenderer('/workspace/LivePortrait'); print('GPU:', r.gpu)"
echo
echo "Setup done. Start the server with:  bash /workspace/MirrorCall/cloudface/start.sh"
