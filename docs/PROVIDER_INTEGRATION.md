# How each avatar provider works in MirrorCall

Everything below comes from each provider's current public documentation (read Dec 22, 2026). MirrorCall
uses only documented endpoints. Nothing was tested against a live account yet, because no keys have been
bought. See PROVIDER_TESTING.md.

## Summary

| | LemonSlice | Anam AI | D-ID |
|---|---|---|---|
| Avatar from one ordinary photo | Yes (photo sent with each session) | Yes ("one-shot" avatar, saved at Anam) | Yes (photo "talk" agent, face only) |
| Live real-time video | Yes, WebRTC through your LiveKit room | Yes, WebRTC (Anam's Python SDK) | Yes, WebRTC (Agents Streams) |
| Says typed text | No (not in its API) | Yes | Yes |
| Lip-sync to your microphone | Yes | Yes (in "Copy my voice" mode) | No (its API takes audio files only) |
| Head-turn or expression commands | No | No | No |
| Extra account needed | LiveKit Cloud (free plan) | No | No |
| Keeps your photo | per session; may keep a reframed copy, unless Zero Data Retention | until you delete it | photo 24-48 h, agent until you delete it |

Blinking, nodding and natural expressions are made by each model on its own. None of the three exposes a
command for "turn your head" or "smile", so MirrorCall shows no such buttons.

## LemonSlice (lemonslice.com/docs)

1. MirrorCall joins a new room in your LiveKit project as a viewer that can't publish.
2. `POST https://lemonslice.com/api/liveai/sessions` (header `X-API-Key`), multipart: `image` (368 x 560,
   max 4 MB) and `payload` JSON: `transport_type: "websocket-livekit"`, `livekit_properties` (your
   LiveKit URL plus a token with publish permission), `audio_sample_rate: 16000`, and optionally `model`,
   `zdr_mode`.
3. LemonSlice joins the room and publishes the avatar's video and voice. MirrorCall shows and plays them.
4. Your microphone goes over the returned WebSocket as `{"command": "audio", ...}` chunks of 100 ms. A
   pause sends `audio_end`. **Stop** sends `terminate`, which ends billing. If the socket is gone,
   MirrorCall posts `terminate` to the session's `control_url`.

This follows LemonSlice's official example `10-websocket-app`. Models: default, Flash, Pro, CWM-1, CWM-1
Lite.

## Anam AI (anam.ai/docs, Python SDK `anam` 0.17.0, MIT)

1. `POST https://api.anam.ai/v1/avatars` (Bearer key), multipart `displayName` + `imageFile` makes the
   avatar. MirrorCall remembers its id per photo and reuses it, so the photo is uploaded once.
2. Live session through the SDK, with **session recording turned off**:
   - **Say typed text:** voice of your choice, `llm_id = "CUSTOMER_CLIENT_V1"` (Anam's documented way to
     turn off its own AI replies), and `talk(text)`. The avatar says exactly what you type.
   - **Copy my voice:** `enable_audio_passthrough`, with your microphone sent as PCM16 16 kHz. The avatar
     moves its lips to your voice.
3. **Delete from provider:** `DELETE /v1/avatars/{id}`.

## D-ID (docs.d-id.com)

1. `POST /images` (the photo; D-ID keeps it 24-48 h), then `POST /agents` with
   `presenter: {type: "talk", source_url, voice}`. MirrorCall waits until `GET /agents/{id}` says `done`.
2. Live: `POST /agents/{id}/streams` gives a WebRTC offer, then MirrorCall answers on `/sdp`, sends its
   network candidates on `/ice`, and plays the video.
3. Typed text: `POST /agents/{id}/streams/{stream}` with `script: {type: "text", input}`.
4. **Stop** deletes the stream. **Delete from provider** deletes the agent.

D-ID's **/talks** API makes prerecorded talking-head videos. MirrorCall does **not** use it and never labels
anything prerecorded as live. D-ID's API has no live-microphone input, only audio files, so MirrorCall offers
typed text only for D-ID.
