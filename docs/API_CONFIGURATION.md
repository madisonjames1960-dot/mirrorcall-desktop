# Adding your API keys

No keys are in the code or the installer. Each person adds their own, and you can add them any time without
rebuilding MirrorCall.

**Where:** MirrorCall > **AI Avatar Engines** > **Engines** tab > the provider's box > paste > **Save keys** >
**Test connection** > **Activate engine**.

- Keys are encrypted on this computer. The encryption key is protected by Windows (DPAPI), so only your
  Windows user on this PC can read them.
- Keys are never written to the log or shown again. The box only shows "saved (ends ...1234)".
- **Remove keys** deletes them from this computer.
- Settings > **Delete ALL my data** removes them too.
- Changing a key clears its test, so it has to pass **Test connection** again before it can be activated.

## LemonSlice (4 boxes)

1. Sign up at https://lemonslice.com and buy a plan with API access (from $8/month on their pricing page).
2. https://lemonslice.com/developers > create an API key > paste it into **LemonSlice API key**.
3. Make a free LiveKit Cloud account at https://cloud.livekit.io and create a project.
4. In the project's **Settings > Keys**, copy the **URL** (starts `wss://`), **API key** and **API secret**
   into the three LiveKit boxes.

**Test connection** checks the LemonSlice key with a free list request, and the LiveKit key with LiveKit's
ListRooms. Neither costs anything.

## Anam AI (1 box)

1. Sign up at https://lab.anam.ai. The free plan includes API access and custom avatars.
2. **API keys** > create one > paste it into **Anam API key**.
3. Optional: **Load voices** and choose the voice for typed text.

## D-ID (1 box)

1. Sign up at https://studio.d-id.com and choose a plan with API access.
2. Account settings > **API key** > generate > paste the whole key into **D-ID API key**.
3. Optional: type a Microsoft voice id. The default is `en-US-JennyMultilingualV2Neural`.

MirrorCall tries the key as D-ID shows it and also base64-encoded, then remembers whichever one D-ID
accepts, because D-ID's pages show both forms.

## What needs a paid subscription

| Feature | LemonSlice | Anam | D-ID |
|---|---|---|---|
| Key test | free | free | free |
| Making the avatar | at session start (paid plan) | free plan allows it | uses credits |
| Live sessions | paid plan | free plan has limited minutes | paid API plan |
| LiveKit | free plan is enough | - | - |
