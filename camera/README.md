# MirrorCall Camera

MirrorCall's own camera. Call apps list it as **MirrorCall Camera**. No OBS needed.

| Windows | Part | Who sees it |
|---|---|---|
| Windows 11 (build 22000+) | `MirrorCallCameraMF.dll`: a Windows 11 virtual camera (Media Foundation). MirrorCall asks Windows to add it while MirrorCall is open (this Windows user only, no admin rights needed then). Windows' camera service runs it and shares it with every app. | Desktop apps and Store apps: Zoom, Teams, Chrome/Edge (Google Meet), Discord, Telegram, WhatsApp, the Camera app |
| Windows 10 | `MirrorCallCamera64.dll`, `MirrorCallCamera32.dll`: a DirectShow camera | Desktop apps that use DirectShow: Zoom, Teams, Chrome/Edge (Google Meet), Discord, Telegram, OBS. **Not** Store apps such as WhatsApp or the Camera app (Windows 10 gives them no way to see a software camera) |

The installer copies all three files to `<install folder>\camera` and registers the one that fits the PC
(administrator rights, once, like any installer). Uninstall unregisters it.

How the picture travels: MirrorCall writes each picture (NV12, 1280x720) into shared memory, and the
camera part hands the newest one to the call app. Windows 11: the block is created by Windows' camera
service (`Global\MirrorCallCamera1`, layout in `common/mccam_shm.h`). Windows 10: softcam's own shared
memory. While no session runs, MirrorCall sends a waiting picture, so call apps can be opened first.

Build: `powershell -File camera\build.ps1` (Visual Studio 2022+ with C++). GitHub Actions builds and
tests it on every installer build (`camera-build`, `camera-test` jobs).

Upstream code: `mf/` from https://github.com/smourier/VCamSample, `ds/` from https://github.com/tshino/softcam
(both MIT, licence files kept).
