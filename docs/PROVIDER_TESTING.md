# Testing the avatar providers

## What has been tested (without keys)

`tests/test_avatars.py` runs local stand-in servers that answer like each provider's documentation. The
tests check that MirrorCall sends exactly the documented requests, handles errors plainly, never shows a
key, asks for consent before any upload, and stops every session. D-ID's live video is tested over real
WebRTC against a local peer.

**This is not proof that a live provider works.** Only a real key can show that. MirrorCall calls no
provider "working" until its own **Test connection** has passed with your key.

## Test with your key (a few cents to a few dollars)

1. **Engines** tab: paste the key > **Save keys** > **Test connection**. This costs nothing. Then
   **Activate engine**.
2. **Workspace** tab: choose a photo, or **Use my Twin Studio face**.
3. Press **Start session**. The consent box names the provider first, then the avatar is made and the
   live session opens.
4. Type a sentence and press **Say** (Anam, D-ID), or turn **Microphone** on and speak (LemonSlice, Anam in
   "Copy my voice").
5. Watch the numbers under the video: first picture, pictures per second, size, reply delay.
6. Press **Stop**. This ends the session and stops billing.

## Compare providers

**Provider tests** tab: tick the providers you've set up, then press **Run tests with the workspace photo**.
Each one opens a real, paid session for the seconds you choose (20 by default), says a test sentence,
measures it, and stops it. LemonSlice gets the sentence as speech, made by Windows' own voice.

| Kind | Values |
|---|---|
| Measured on this computer | avatar set-up time, session open time, time to first picture, pictures per second, width x height, reply delay, stalls over 2 s, errors |
| Provider-reported | only what the API returns. Today that is LemonSlice's `credits_used`. Anam and D-ID report nothing per session through these calls, so the table says "Nothing reported" |
| Your ratings (1-5) | face likeness, lip-sync, head movement, expressions. Select a row, rate it, then **Save ratings** |

A value that could not be measured is saved as "not measured". It is never estimated. Results stay on this
computer in `%APPDATA%\MirrorCall\avatar_engines\avatar_tests.json`, without photos or keys.

## Troubleshooting

| Message | What to do |
|---|---|
| "did not accept this API key" | Copy the key again from the provider's site. No spaces. |
| "LiveKit did not accept this API key and secret" | Check that the key and secret come from the same LiveKit project. |
| "The LiveKit URL must start with wss://" | Copy the project URL from LiveKit Cloud > Settings. |
| "has no credits left" / HTTP 402 | Add credit or a plan at the provider. |
| "refused this (your plan ...)" / 403 | Your plan does not include this. For LemonSlice Zero Data Retention, untick it unless LemonSlice enabled it. |
| "could not use this photo" (Anam) | Use a clear, front-facing photo with one face. |
| "too many requests" | Wait a minute. Anam limits how many photos are checked per minute and per day. |
| Status "Error" during a session | The reason is under the video. Press **Stop**, then **Start session** again. |
| No sound | Untick **Mute avatar voice**, and check Windows' sound output. |
