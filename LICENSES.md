# Third-party licences

| Part | Licence | Notes |
|---|---|---|
| MediaPipe 0.10.21 (face tracking + bundled models) | Apache 2.0 | Free for personal and commercial use. Pulls in JAX (Apache 2.0), matplotlib (PSF-based), sentencepiece (Apache 2.0) |
| OpenCV (opencv-contrib-python) | Apache 2.0 | |
| NumPy, SciPy | BSD | |
| PySide6 / Qt | LGPL-3.0 | OK to use; if you sell the app, allow users to replace the Qt libraries (normal pip install does this) |
| sounddevice / PortAudio | MIT | |
| psutil | BSD | |
| aiohttp (call server) | Apache 2.0 | |
| cryptography | Apache 2.0 / BSD | |
| OBS Studio 32.2.2 (official, unmodified installer, bundled in MirrorCall-Setup) | GPL-2.0 | Installed separately by MirrorCall-Setup only if missing. Source: see "OBS Studio source" below |
| VB-CABLE (separate install) | Donationware | Free for personal use; check vb-audio.com for commercial terms |
| Sample face `mirrorcall/assets/sample_face.jpg` | Public domain | NASA portrait of astronaut Eileen Collins (via scikit-image). Used only for tests and the benchmark. |

Pro Pack (optional download for the local NVIDIA engine; NOT inside MirrorCall-Setup.exe):

| Part | Licence | Notes |
|---|---|---|
| Python 3.11 embeddable (python.org) | PSF License | Private copy, used only by MirrorCall Pro |
| PyTorch 2.5.1 (+ NVIDIA CUDA runtime libraries) | BSD-3-Clause; NVIDIA CUDA EULA for the runtime libraries | Downloaded from download.pytorch.org at install time; redistribution of CUDA libraries follows NVIDIA's EULA (we do not redistribute them ourselves) |
| LivePortrait code + base/retargeting model weights | MIT | Downloaded from GitHub (fixed version) and Hugging Face (KwaiVGI/LivePortrait) |
| OpenCV (headless), NumPy, SciPy, PyYAML, Rich, aiohttp | Apache 2.0 / BSD / MIT | |

LivePortrait's optional InsightFace face detector (non-commercial licence) and its animal model
(X-Pose, non-commercial) are never downloaded or used: MirrorCall finds and crops faces with MediaPipe.

Cloud Face (server side, runs on your GPU): LivePortrait - code and weights MIT. Its InsightFace
face detector (non-commercial licence) is NOT used: MirrorCall crops faces with MediaPipe instead.
`mirrorcall/assets/cloud_mask.png` is LivePortrait's paste-back mask (MIT).

## OBS Studio source

MirrorCall-Setup includes the official, unmodified OBS Studio installer, published by the OBS
Project (https://obsproject.com) under the GNU General Public License v2. The complete source
code for that exact version is at https://github.com/obsproject/obs-studio (tag for the bundled
version). On request, MirrorCall will also supply a copy of that source code for at least three
years from distribution, at no more than the cost of providing it: contact https://mirrorcall.site.
