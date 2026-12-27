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
| OBS Studio 32.2.2 (official, unmodified installer, bundled in MirrorCall-Setup) | GPL-2.0 | Installed separately by MirrorCall-Setup only if missing. Source: see "OBS Studio source" below |
| imageio-ffmpeg 0.8.2 (Record a video) | BSD-2 | Python helper that finds its bundled FFmpeg |
| FFmpeg 9.0 (`ffmpeg-win-x86_64` from imageio-ffmpeg, unmodified, run as its own program to save videos) | GPL-3.0 (build with libx264) | Not linked into MirrorCall; started as a separate program. Source: https://ffmpeg.org and https://github.com/imageio/imageio-binaries; same source offer as below |
| Virtual Worlds pictures (`mirrorcall/assets/worlds`, copied from mirrorcall.site at build time) | Unsplash License | Free photos from https://unsplash.com, the same ones the MirrorCall website offers |
| VB-CABLE (separate install) | Donationware | Free for personal use; check vb-audio.com for commercial terms |
| Sample face `mirrorcall/assets/sample_face.jpg` | Public domain | NASA portrait of astronaut Eileen Collins (via scikit-image). Used only for tests and the connection tests. |

## OBS Studio source

MirrorCall-Setup includes the official, unmodified OBS Studio installer, published by the OBS
Project (https://obsproject.com) under the GNU General Public License v2. The complete source
code for that exact version is at https://github.com/obsproject/obs-studio (tag for the bundled
version). On request, MirrorCall will also supply a copy of that source code for at least three
years from distribution, at no more than the cost of providing it: contact https://mirrorcall.site.

| Decart Python SDK 0.3.0 (Full Look connector, kept in `mirrorcall/_vendor/decart`) | MIT | Free for personal and commercial use (licence file included) |
| LiveKit Python SDK 1.0.0 (Full Look live video) | Apache 2.0 | Free for personal and commercial use |

| Xmax Web SDK 2.2.1 (`@xmaxai/web-sdk`, Full Look via Xmax, kept in `mirrorcall/assets/xmax/sdk`, runs in Edge/Chrome) | MIT | Free for personal and commercial use (licence file included); its bundled Agora, Tencent TRTC/COS and Volcengine RTC web parts keep their own licences and are used only to reach Xmax's service |

Full Look itself runs on the chosen platform's servers (Xmax or Decart) under that platform's own terms of
service, paid per second from the user's own account there.

| MirrorCall Camera, Windows 11 part (`camera/mf`, based on VCamSample by Simon Mourier) | MIT | Licence file in `camera/mf/LICENSE`. Changed for MirrorCall: name, ID, picture from MirrorCall instead of a test pattern |
| MirrorCall Camera, Windows 10 part (`camera/ds`, based on softcam by tshino, with Microsoft's DirectShow base classes) | MIT | Licence file in `camera/ds/LICENSE`. Changed for MirrorCall: name, ID, static runtime |
