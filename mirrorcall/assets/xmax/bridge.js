// MirrorCall <-> Xmax link. Runs in a hidden Microsoft Edge / Chrome window started by MirrorCall.
//
// Xmax only offers browser and phone kits (no Python kit), so MirrorCall runs Xmax's official Web SDK
// (@xmaxai/web-sdk, MIT, kept in ./sdk) here and talks to it over a private WebSocket on 127.0.0.1:
//   MirrorCall -> page : {"type":"start", ...settings} once, then each webcam picture as JPEG bytes,
//                        {"type":"stop"} at the end.
//   page -> MirrorCall : {"type":"started"|"state"|"generating"|"tick"|"balance"|"error"|"log"|"stopped"}
//                        and each redrawn picture as JPEG bytes.
// Safety: if MirrorCall goes away (link closed) or stops sending pictures, the page ends the Xmax
// session at once, so nothing keeps running (and costing money) in the background.
import * as X from './sdk/index.js';

const token = location.hash.slice(1);
const ws = new WebSocket(`ws://${location.host}/ws?t=${encodeURIComponent(token)}`);
ws.binaryType = 'arraybuffer';

const NO_INPUT_STOP_MS = 15000;     // no webcam pictures for this long -> end the session (billing guard)
let realtime = null;
let sink = null;
let stopped = false;
let lastInput = performance.now();
let lastTs = 0;
let pushing = false;
let readingTrackId = null;
let billedFrom = 0;
let tickTimer = null;
let watching = false;          // the billing guard starts once MirrorCall has been told to send pictures
let noInputMs = NO_INPUT_STOP_MS;

function send(msg) {
  if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
}
function log(text) { send({ type: 'log', text: String(text).slice(0, 500) }); }

function errInfo(e) {
  return { code: (e && e.code) || '', apiCode: (e && e.apiCode) ?? '',
           message: String((e && e.message) || e).slice(0, 400) };
}
function fail(e) {
  send({ type: 'error', ...errInfo(e) });
  stop();
}

function b64ToBytes(b64) {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

// ---- webcam pictures in ----
async function pushFrame(buf) {
  lastInput = performance.now();
  if (!sink || !sink.isRequestingFrames || pushing || stopped) return;   // drop: keep it live, never queue
  pushing = true;
  try {
    const bmp = await createImageBitmap(new Blob([buf], { type: 'image/jpeg' }));
    let ts = Math.round(performance.now() * 1000);
    if (ts <= lastTs) ts = lastTs + 1;
    lastTs = ts;
    const vf = new VideoFrame(bmp, { timestamp: ts });
    try { sink.pushVideo(vf); } finally { vf.close(); bmp.close(); }
  } catch (e) {
    log('picture in failed: ' + (e && e.message));
  } finally {
    pushing = false;
  }
}

// ---- redrawn pictures out ----
async function readRemote(track) {
  if (!track || track.id === readingTrackId) return;
  readingTrackId = track.id;
  const canvas = new OffscreenCanvas(2, 2);
  const ctx = canvas.getContext('2d');
  let encoding = false;
  const out = (src, w, h) => {
    if (encoding || ws.bufferedAmount > 4e6 || !w || !h) return false;
    encoding = true;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    ctx.drawImage(src, 0, 0, w, h);
    canvas.convertToBlob({ type: 'image/jpeg', quality: 0.9 })
      .then(b => b.arrayBuffer())
      .then(a => { if (ws.readyState === WebSocket.OPEN && !stopped) ws.send(a); })
      .catch(e => log('picture out failed: ' + (e && e.message)))
      .finally(() => { encoding = false; });
    return true;
  };
  if (typeof MediaStreamTrackProcessor === 'function') {
    const reader = new MediaStreamTrackProcessor({ track }).readable.getReader();
    while (!stopped && readingTrackId === track.id) {
      const { value: frame, done } = await reader.read();
      if (done) break;
      try { out(frame, frame.displayWidth, frame.displayHeight); } finally { frame.close(); }
    }
    return;
  }
  // older browsers: play the track in a <video> and copy each new picture
  const v = document.createElement('video');
  v.muted = true; v.playsInline = true; v.srcObject = new MediaStream([track]);
  await v.play();
  const step = () => {
    if (stopped || readingTrackId !== track.id) return;
    out(v, v.videoWidth, v.videoHeight);
    v.requestVideoFrameCallback(step);
  };
  v.requestVideoFrameCallback(step);
}

// ---- the Xmax session ----
async function start(m) {
  if (m.noInputStopMs > 0) noInputMs = m.noInputStopMs;
  const client = new X.XmaxClient(new X.XmaxConfiguration({
    apiKey: m.apiKey, environment: X.XmaxEnvironment[m.environment] || X.XmaxEnvironment.global,
  }));
  // 1. key and credits (also proves the key works before anything is paid)
  const bal = await client.getCreditBalance();
  send({ type: 'balance', credits: bal.currentBalance });
  if (!(bal.currentBalance > 0)) throw Object.assign(new Error('insufficient credits: balance is 0'),
                                                    { code: 'NO_CREDITS' });
  // 2. reference photo -> Xmax storage (the SDK needs it as an online address)
  const stored = await client.createStorageService().uploadImage({
    data: b64ToBytes(m.reference), fileName: 'reference.jpg', contentType: 'image/jpeg',
  });
  if (stopped) return;
  // 3. live session with MirrorCall's own pictures as the camera
  realtime = client.createRealtimeManager(new X.RealtimeConfiguration({ model: m.model }));
  await realtime.setStateListener(s => {
    const r = s.reason;
    send({ type: 'state', state: s.connectionState, reason: r && r.kind,
           ...(r && r.kind === 'failure' ? errInfo(r.error) : {}) });
    // Xmax bills from the moment the connection is up until it is closed
    if (!billedFrom && ['Connected', 'Starting', 'Generating'].includes(s.connectionState)) {
      billedFrom = performance.now();
    }
    if (r && r.kind === 'failure' && !stopped) fail(r.error);
  });
  const fmt = new X.RealtimeVideoFormat({ width: m.width, height: m.height, fps: m.fps });
  const source = {
    videoFormat: fmt, hasAudio: false,
    async start(s) { sink = s; },
    async stop() { sink = null; },
  };
  const local = await realtime.createExternalVideoStream({ source });
  realtime.setRemoteMediaTracksListener(t => { if (t && t.videoTrack) readRemote(t.videoTrack); });
  lastInput = performance.now();
  watching = true;
  send({ type: 'started' });
  const remote = await realtime.startGeneration({
    localStream: local,
    context: new X.RealtimeContext({ prompt: m.prompt, referencePath: stored.url }),
    faceRestoration: false,
  });
  if (remote && remote.videoTrack && remote.videoTrack.mediaStreamTrack && !readingTrackId) {
    readRemote(remote.videoTrack.mediaStreamTrack);
  }
  send({ type: 'generating' });
}

// once a second: the seconds counter, and the billing guard
tickTimer = setInterval(() => {
  if (stopped) return;
  if (billedFrom) send({ type: 'tick', seconds: Math.floor((performance.now() - billedFrom) / 1000) });
  if (watching && performance.now() - lastInput > noInputMs) {
    log('no pictures from MirrorCall - ending the session');
    stop();
  }
}, 1000);

async function stop() {
  if (stopped) return;
  stopped = true;
  if (tickTimer) clearInterval(tickTimer);
  sink = null;
  try { if (realtime) await realtime.close(); } catch (e) { log('close: ' + (e && e.message)); }
  send({ type: 'stopped' });
  try { ws.close(); } catch (e) { /* already closed */ }
  try { window.close(); } catch (e) { /* headless */ }
}

ws.onopen = () => send({ type: 'hello', userAgent: navigator.userAgent,
                         mstp: typeof MediaStreamTrackProcessor === 'function' });
ws.onmessage = ev => {
  if (typeof ev.data !== 'string') { pushFrame(ev.data); return; }
  let m;
  try { m = JSON.parse(ev.data); } catch (e) { return; }
  if (m.type === 'start') start(m).catch(fail);
  else if (m.type === 'stop') stop();
};
ws.onclose = () => stop();
window.addEventListener('unhandledrejection', e => log('unhandled: ' + (e.reason && e.reason.message)));
