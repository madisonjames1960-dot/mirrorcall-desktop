# Third-party licences

| Part | Licence | Notes |
|---|---|---|
| MediaPipe 0.10.21 (face + body tracking, bundled models) | Apache 2.0 | Free for personal and commercial use |
| OpenCV (opencv-contrib-python) | Apache 2.0 | |
| NumPy, SciPy | BSD | |
| PySide6 / Qt | LGPL-3.0 | OK to use; if you sell the app, allow users to replace the Qt libraries (normal pip install does this) |
| sounddevice / PortAudio | MIT | |
| psutil | BSD | |
| aiohttp (call server) | Apache 2.0 | |
| cryptography | Apache 2.0 / BSD | |
| anam (Anam AI Python SDK 0.17.0, AI avatar engines) | MIT | Talks to Anam's service with your own key |
| python-dotenv (needed by anam) | BSD-3-Clause | |
| OBS Studio 32.2.2 (official, unmodified installer, bundled in MirrorCall-Setup) | GPL-2.0 | Installed separately by MirrorCall-Setup only if missing. Source: see "OBS Studio source" below |
| VB-CABLE (separate install) | Donationware | Free for personal use; check vb-audio.com for commercial terms |
| Sample face `mirrorcall/assets/sample_face.jpg` | Public domain | NASA portrait of astronaut Eileen Collins (via scikit-image). Used only for tests and the connection tests. |

## OBS Studio source

MirrorCall-Setup includes the official, unmodified OBS Studio installer, published by the OBS
Project (https://obsproject.com) under the GNU General Public License v2. The complete source
code for that exact version is at https://github.com/obsproject/obs-studio (tag for the bundled
version). On request, MirrorCall will also supply a copy of that source code for at least three
years from distribution, at no more than the cost of providing it: contact https://mirrorcall.site.

Face Swap mode (server side, optional): InsightFace (code MIT) with its buffalo_l detector and the
inswapper_128 swap model. These MODELS are licensed for NON-COMMERCIAL research use only - Face Swap
is for personal use; commercial use needs a licence from InsightFace (contact@insightface.ai).

Face Swap test on the laptop (optional download, never shipped inside MirrorCall): onnxruntime (MIT),
onnx (Apache-2.0). The model files inswapper_128.onnx and arcface_w600k_r50.onnx are downloaded by
the user from the facefusion-assets releases; they are InsightFace models for NON-COMMERCIAL use only.

| Decart Python SDK 0.3.0 (Full Look connector, kept in `mirrorcall/_vendor/decart`) | MIT | Free for personal and commercial use (licence file included) |
| LiveKit Python SDK 1.0.0 (Full Look live video) | Apache 2.0 | Free for personal and commercial use |

| fal-client 1.1.0 (Full Look via fal.ai) | Apache 2.0 | Free for personal and commercial use |
| Xmax Web SDK 2.2.1 (`@xmaxai/web-sdk`, Full Look via Xmax, kept in `mirrorcall/assets/xmax/sdk`, runs in Edge/Chrome) | MIT | Free for personal and commercial use (licence file included); its bundled Agora, Tencent TRTC/COS and Volcengine RTC web parts keep their own licences and are used only to reach Xmax's service |
| aiortc 1.17.2 + PyAV 19.1.0 (Full Look WebRTC video) | BSD-3-Clause / BSD-3-Clause (PyAV bundles FFmpeg, LGPL) | Free to use; FFmpeg under LGPL |

Full Look itself runs on the chosen platform's servers (Xmax, Decart or fal.ai) under that platform's own terms of
service, paid per second from the user's own account there.
