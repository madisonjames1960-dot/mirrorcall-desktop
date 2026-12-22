"""A stand-in for Xmax's Web SDK, used by the tests and the build self-check.

It has the same parts of the official @xmaxai/web-sdk 2.2.1 API that bridge.js uses, but never goes
online: the "redrawn" picture is your picture with its colours turned around (so a test can tell it came
back through the whole route: MirrorCall -> hidden browser -> SDK -> browser -> MirrorCall).
The key "bad-key-123456" is refused like Xmax refuses a wrong key; "empty-key-1234" has no credits.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

BAD_KEY = "bad-key-123456"
EMPTY_KEY = "empty-key-1234"
FAKE_REF_URL = "https://fake.xmax.test/reference.jpg"

FAKE_SDK_JS = r"""
export const XmaxEnvironment = { china: 'china', global: 'global' };
export class XmaxError extends Error { constructor(code, message) { super(message); this.code = code; } }
export class XmaxConfiguration { constructor(i) { this.apiKey = i.apiKey; this.environment = i.environment; } }
export class RealtimeConfiguration { constructor(i) { this.model = i.model; } }
export class RealtimeVideoFormat { constructor(i) { Object.assign(this, i); } }
export class RealtimeContext { constructor(i) { this.prompt = i.prompt; this.referencePath = i.referencePath; } }
const BAD = '__BAD__', EMPTY = '__EMPTY__', URL_ = '__URL__';
export class XmaxClient {
  constructor(conf) { this.conf = conf; }
  async getCreditBalance() {
    if (this.conf.apiKey === BAD) throw new XmaxError('INVALID_API_KEY', 'unauthorized: invalid API key');
    return { currentBalance: this.conf.apiKey === EMPTY ? 0 : 600 };
  }
  createStorageService() {
    return { uploadImage: async (o) => {
      const head = o.data.slice(0, 2);
      if (!(head[0] === 0xFF && head[1] === 0xD8)) throw new XmaxError('UPLOAD_ERROR', 'not a jpeg');
      return { url: URL_, objectKey: 'ref' };
    } };
  }
  createRealtimeManager(conf) { return new FakeRealtime(conf); }
}
class FakeRealtime {
  constructor(conf) { this.conf = conf; this.closed = false; }
  async setStateListener(l) { this.onState = l; }
  setRemoteMediaTracksListener(l) { this.onTracks = l; }
  async createExternalVideoStream(o) {
    const fmt = o.source.videoFormat;
    this.canvas = document.createElement('canvas');
    this.canvas.width = fmt.width; this.canvas.height = fmt.height;
    this.ctx = this.canvas.getContext('2d');
    this.out = this.canvas.captureStream(30).getVideoTracks()[0];
    const ctx = this.ctx, c = this.canvas;
    await o.source.start({
      videoFormat: fmt, isRequestingFrames: true,
      pushVideo: (frame) => {
        ctx.filter = 'invert(1)';
        ctx.drawImage(frame, 0, 0, c.width, c.height);
        ctx.filter = 'none';
      },
      pushAudio() {}, reportError() {},
    });
    return { id: 'local' };
  }
  async startGeneration(o) {
    if (o.context.referencePath !== URL_) throw new XmaxError('INVALID_CONFIGURATION', 'no reference photo');
    if (!o.context.prompt.includes('参考图')) throw new XmaxError('INVALID_CONFIGURATION', 'wrong prompt');
    if (!['x2.2', 'x2.2-flash'].includes(this.conf.model)) throw new XmaxError('API_ERROR', 'unknown model');
    this.onState && this.onState({ connectionState: 'Connected' });
    this.onTracks && this.onTracks({ bindingID: 'b', userID: 'u', videoTrack: this.out });
    this.onState && this.onState({ connectionState: 'Generating' });
    return { id: 'remote', videoTrack: { id: 'r', mediaStreamTrack: this.out } };
  }
  async close() { this.closed = true; this.out && this.out.stop(); }
}
"""


def write_fake_sdk(folder: Path = None) -> Path:
    folder = Path(folder or tempfile.mkdtemp(prefix="mirrorcall-fakexmax-"))
    folder.mkdir(parents=True, exist_ok=True)
    js = (FAKE_SDK_JS.replace("__BAD__", BAD_KEY).replace("__EMPTY__", EMPTY_KEY)
          .replace("__URL__", FAKE_REF_URL))
    (folder / "index.js").write_text(js, encoding="utf-8")
    return folder
