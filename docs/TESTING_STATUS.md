# MirrorCall - what is tested, and what still needs your hardware

Every result below comes from a real run. Nothing is marked "tested" from reasoning alone.

## Tested automatically (every build, on GitHub's Windows and Linux machines)

| What | How | Result |
|---|---|---|
| All automated tests (engine, quality, sync, cloud, Pro, UI, calls) | `pytest` on Windows | Pass: 133 passed, 2 skipped (the 2 are Linux-only script checks, run on Linux) |
| Standard engine head-turn fix | Turn/nod tests (fail on the old engine, pass now) | Pass |
| Two Cloud Face customers on one GPU stay separate | Two live sessions, different photos | Pass (old code failed this) |
| Pro engine path (app -> private 127.0.0.1 server -> LivePortrait -> app), crash -> Standard | Real separate server process (stub model) | Pass |
| MirrorCall.exe runs with **no Python on the PC** | Self-check with Python hidden from the machine | Pass |
| Installer installs silently like a customer, OBS camera installed, frames sent to OBS Virtual Camera | Install + self-check + uninstall | Pass |
| **Pro Pack install script** (private Python, PyTorch, LivePortrait, model files, checksums) | Run on Windows, processor version | Pass |
| **Installed app + real LivePortrait model, end to end** | `MirrorCall.exe --pro-check` after the Pro Pack install | Pass: 6 of 6 twin frames came back and still look like a face. 13.5 s per frame on a processor (expected; Pro needs an NVIDIA card) |
| One-file cloud server: unpack, start, make code, clean | Linux, stub model | Pass |
| Full body: video checks, encrypted storage, gesture detection (raise/hold/lower/wave, no flicker), smooth video switching, live face on the body, session + fallback, recording window, screens | Automated tests with the sample photo and simulated hands | Pass (render about 13 ms per frame) |
| Body model is inside the app (no internet download) | Self-check in the built app | Checked by every build |
| Real LivePortrait quality (sample face driven by LivePortrait's example clips) (sample face driven by LivePortrait's example clips) | Linux, real model, processor | Pass. Close-ups: LivePortrait gives a natural grin with real teeth, follows sideways glances and wide eyes, keeps identity. It found a Standard bug (dark band over the mouth when a smiling photo smiles wider), now fixed. Smoothing cuts frame-to-frame change 0.72 -> 0.33. 10 s per frame on a processor |

## Needs YOUR hardware or a paid GPU (I can't access these)

| # | Test | Why I couldn't | How (about) |
|---|---|---|---|
| 1 | Your real webcam with the fixed Standard engine: talk, turn, nod, blink | No webcam here | Install, Live Session, 5 min |
| 2 | `benchmark.bat` speed on your laptop | Your hardware | 1 min |
| 3 | OBS Virtual Camera picked up by Zoom/Meet/MirrorCall Calls on your PC | Real Windows desktop | 5 min |
| 4 | VB-CABLE voice routing + lip-sync by ear | Real audio devices | 10 min |
| 5 | **Pro on a real NVIDIA card**: Pro Pack install with CUDA, speed test (must reach 24 fps), quality | No NVIDIA card here | Upgrades -> Install Pro Pack (needs an RTX 6 GB+ laptop) |
| 6 | **Cloud Face on a real RunPod GPU**: speed, quality on YOUR face and skin tone | Paid GPU | `MirrorCall-CloudFace-Server.sh auto`, then `phase-a` (~$1) |
| 7 | Real round trip from Nigeria to the GPU (laptop + phone mobile data) | Network location | `roundtrip.bat` + `/latency` page |
| 8 | Two real customers on one cloud GPU at the same time | Paid GPU | Two laptops with codes |
| 9 | Installer on a clean Windows 10 laptop (not just Windows Server) | Different machine | Install from the artifact |
| 10 | **Full body with a real person**: recording window on your webcam, real raise-hand/wave detection, how the face sits on your body | No webcam or real person here (tests used the sample photo and simulated hand movements) | docs/FULL_BODY_GUIDE.md, 10 min |

## Known limits (not bugs)

- Standard is an animated photo: big side turns (beyond ~30 degrees) look flat; mouth inside is drawn.
- LivePortrait (Pro/Cloud) is photo-real but works best within about 45 degrees of head turn.
- Full body shows only the movements you recorded (sitting, raise hand, wave); it does not copy free arm/finger movement live.
- Cloud transport is JPEG over WebSocket; WebRTC would be smoother on weak mobile networks (next stage).
- The installer is not code-signed, so Windows shows a warning the first time.
