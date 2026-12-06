# MirrorCall - security, privacy and licensing review (December 2026)

Plain-language review of the current version (branch `animation-fixes`). I am not a lawyer; the
legal points below are what to check with one before selling to companies.

## 1. Where face data goes

| Engine | Photo | Live camera frames | Leaves the computer? |
|---|---|---|---|
| Standard | Encrypted on disk (Windows DPAPI, `%APPDATA%\MirrorCall`) | Memory only | No |
| Pro (local NVIDIA) | Same; a 512 px face crop is given to the private face server on `127.0.0.1` | Memory only | **No** |
| Cloud Face | Same; a 512 px face crop is sent once per call to the seller's GPU server | 256 px face crops, about 20 per second | **Yes**, over HTTPS to the seller's server |

- The cloud server keeps the photo and frames **in memory for that call only**, in that customer's
  own session (fixed in this version: before, two customers on one GPU could see each other's face).
  Nothing is written to disk except a usage file with customer name and hours used.
- Every outgoing frame carries the disclosure tag (it cannot be turned off).
- Consent: Twin Studio requires the consent box and a live presence check before a twin is made.

## 2. Security checks done

| Item | Status |
|---|---|
| Pro face server listens only on `127.0.0.1`, new random secret on every start, never saved | Built + tested |
| Cloud access codes are HMAC-signed; hours/expiry can't be changed; wrong code refused | Existing, tested |
| Two customers on one GPU kept apart | **Bug found and fixed**, test added |
| Library security scan (pip-audit) on every Windows build | Existing |
| OBS installer signature checked before bundling | Existing |
| Pro Pack downloads over HTTPS only; files checked with SHA-256 | Model files and Python: checksums printed by the build, **to be pinned** in `install_pro_pack.ps1` (see TESTING_STATUS) |
| PyTorch download | HTTPS from download.pytorch.org; not hash-pinned (pip) - acceptable, documented |
| Cloud server `/health` and `/latency` pages are public | They show only GPU name and number of calls, no customer data |
| Installer not code-signed | Windows shows "Windows protected your PC". Buy a code-signing certificate before selling widely |

## 3. Privacy - what to do before selling to companies

1. Use **RunPod Secure Cloud** (single-tenant data centres) for Cloud Face, not Community Cloud.
2. Put the server in a **European region** (closest to Nigeria; RunPod states GDPR compliance there).
3. A face is biometric personal data. Under Nigeria's Data Protection Act 2023 (and GDPR for
   European customers) you need a clear privacy notice, consent (already in the app), a contract with
   each business customer saying you process faces only to run their calls, and a named data controller.
   Have a lawyer review the wording.
4. Delete Phase A test files after testing (`... Server.sh clean`), then terminate the pod.

## 4. Model and software licences

| Part | Licence | Commercial use |
|---|---|---|
| LivePortrait code and the base + retargeting weights we download | MIT | Yes (keep the copyright notice: LICENSES.md) |
| LivePortrait's InsightFace detector, X-Pose animal model | Non-commercial | **Not used, not downloaded** - MirrorCall crops faces with MediaPipe |
| MediaPipe (+ JAX etc.) | Apache 2.0 | Yes |
| PyTorch | BSD-3 | Yes; NVIDIA CUDA libraries come from PyTorch's own download under NVIDIA's EULA |
| OBS Studio (virtual camera) | GPL-2.0, bundled unmodified, separate program | Yes, with the source offer already in LICENSES.md |
| VB-CABLE | Donationware | Check vb-audio.com for commercial terms |
| Not used: FLAME (research-only versions), FaceIt (no code), NVIDIA Maxine (paid) | - | - |

LivePortrait was trained mostly on public video datasets; check its quality on darker skin tones
during Phase A before promising results to customers.

## 5. Deployment requirements

- **Customers:** Windows 10/11 64-bit. Standard: any 4-core laptop, 8 GB RAM. No Python needed.
- **Pro:** NVIDIA RTX with 6 GB+ graphics memory (8 GB recommended), recent NVIDIA driver,
  10 GB free disk, about 3 GB download once.
- **Cloud Face:** seller runs `MirrorCall-CloudFace-Server.sh` on a RunPod RTX 4090 (Secure Cloud),
  with `CLOUDFACE_SECRET` set; customers need stable internet (about 3-5 Mbps up and down).
