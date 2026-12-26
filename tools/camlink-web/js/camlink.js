// MirrorCall Camera link: sends the studio's finished picture (look + background + tag) to the
// MirrorCall Camera helper on this Windows PC, which shows it as a camera in call apps.
// The helper listens on this computer only (127.0.0.1) and accepts only this website.
// Pictures go as JPEG over a local WebSocket; nothing extra goes over the internet.

export const CAM_URL = 'ws://127.0.0.1:47823/mirrorcall';
const W = 1280, H = 720;
const CORNERS = ['top-right', 'top-left', 'bottom-right', 'bottom-left'];
const MAX_QUEUE = 1500000;          // bytes waiting to go out before we skip a picture

// Draws the small tag like the output window does (dark box, blue dot, white words).
export function drawTag(ctx, tag) {
  const text = String((tag && tag.text) || '').trim().slice(0, 30) || 'Digital twin';
  const corner = CORNERS.includes(tag && tag.corner) ? tag.corner : 'top-right';
  ctx.save();
  ctx.font = '600 22px system-ui, "Segoe UI", sans-serif';
  const tw = ctx.measureText(text).width;
  const bw = Math.ceil(tw + 46), bh = 36, m = 18;
  const x = corner.endsWith('left') ? m : W - m - bw;
  const y = corner.startsWith('top') ? m : H - m - bh;
  ctx.fillStyle = 'rgba(0,0,0,0.55)';
  const r = 9;
  ctx.beginPath();
  ctx.moveTo(x + r, y); ctx.lineTo(x + bw - r, y); ctx.quadraticCurveTo(x + bw, y, x + bw, y + r);
  ctx.lineTo(x + bw, y + bh - r); ctx.quadraticCurveTo(x + bw, y + bh, x + bw - r, y + bh);
  ctx.lineTo(x + r, y + bh); ctx.quadraticCurveTo(x, y + bh, x, y + bh - r);
  ctx.lineTo(x, y + r); ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.fill();
  ctx.fillStyle = '#3d6ef0';
  ctx.beginPath(); ctx.arc(x + 18, y + bh / 2, 5.5, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = 'rgba(255,255,255,0.9)';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, x + 32, y + bh / 2 + 1);
  ctx.restore();
}

// Keeps time with a small worker, because browsers slow timers right down in hidden tabs, and
// the studio tab is usually hidden while you're in your call app.
function makeTicker(fps, onTick) {
  const src = `let t=null;onmessage=e=>{clearInterval(t);if(e.data>0)t=setInterval(()=>postMessage(0),e.data)}`;
  try {
    const url = URL.createObjectURL(new Blob([src], { type: 'text/javascript' }));
    const w = new Worker(url);
    URL.revokeObjectURL(url);
    w.onmessage = onTick;
    return { start: () => w.postMessage(Math.round(1000 / fps)), stop: () => w.postMessage(0), kill: () => w.terminate() };
  } catch {
    let t = null;
    return { start: () => { clearInterval(t); t = setInterval(onTick, 1000 / fps); }, stop: () => clearInterval(t), kill: () => clearInterval(t) };
  }
}

/**
 * createCamLink({ getSource, onState, fps, WebSocketImpl })
 *   getSource() -> { stream, version, tag } (the studio's window.mcOutput)
 *   onState(info) is called with { state, inUse, backend, message }
 *     state: 'off' | 'connecting' | 'connected' (helper found, nothing to send) | 'live' | 'missing'
 */
export function createCamLink({ getSource, onState = () => {}, fps = 24, WebSocketImpl } = {}) {
  const WS = WebSocketImpl || window.WebSocket;
  let ws = null, enabled = false, state = 'off', retry = null, tries = 0;
  let info = { inUse: false, backend: '', version: '' };
  let video = null, shownVersion = -1, encoding = false, lastPing = 0, sent = 0;
  const canvas = document.createElement('canvas');
  canvas.width = W; canvas.height = H;
  const ctx = canvas.getContext('2d', { alpha: false });
  const ticker = makeTicker(fps, tick);

  function emit(message = '') { onState({ state, inUse: info.inUse, backend: info.backend, version: info.version, sent, message }); }
  function set(s, message) { if (s !== state || message) { state = s; emit(message); } }

  function connect() {
    clearTimeout(retry);
    if (!enabled) return;
    set(state === 'live' || state === 'connected' ? state : 'connecting');
    let opened = false;
    try { ws = new WS(CAM_URL); } catch { ws = null; scheduleRetry(); return; }
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => {
      opened = true; tries = 0;
      ws.send(JSON.stringify({ type: 'hello', from: 'mirrorcall-studio' }));
      set('connected');
      ticker.start();
    };
    ws.onmessage = (e) => {
      if (typeof e.data !== 'string') return;
      let m = null;
      try { m = JSON.parse(e.data); } catch { return; }
      if (!m || (m.type !== 'hello' && m.type !== 'status')) return;
      const changed = m.inUse !== info.inUse;
      info = { inUse: !!m.inUse, backend: String(m.backend || ''), version: String(m.version || '') };
      if (changed || m.type === 'hello') emit();
    };
    ws.onclose = () => {
      ticker.stop();
      ws = null;
      if (!enabled) { set('off'); return; }
      if (!opened) tries++;
      set(tries >= 2 || !opened ? 'missing' : 'connecting');
      scheduleRetry();
    };
    ws.onerror = () => { /* onclose follows */ };
  }

  function scheduleRetry() {
    clearTimeout(retry);
    if (enabled) retry = setTimeout(connect, state === 'missing' ? 4000 : 1500);
  }

  function attach(src) {
    if (!src || !src.stream) {
      if (video) { video.srcObject = null; }
      shownVersion = src ? src.version : -1;
      return false;
    }
    if (src.version !== shownVersion || !video) {
      shownVersion = src.version;
      if (!video) {
        video = document.createElement('video');
        video.muted = true; video.playsInline = true; video.autoplay = true;
      }
      video.srcObject = src.stream;
      const p = video.play(); if (p && p.catch) p.catch(() => {});
    }
    return true;
  }

  function tick() {
    if (!ws || ws.readyState !== 1) return;
    const src = getSource();
    const now = Date.now();
    if (now - lastPing > 5000) { lastPing = now; try { ws.send('{"type":"ping"}'); } catch { /* closing */ } }
    if (!attach(src) || !video || video.readyState < 2 || !video.videoWidth) {
      if (state === 'live') set('connected');
      return;
    }
    if (encoding || ws.bufferedAmount > MAX_QUEUE) return;     // skip this picture, keep up with live
    const vw = video.videoWidth, vh = video.videoHeight;
    const s = Math.min(W / vw, H / vh);
    const dw = Math.round(vw * s), dh = Math.round(vh * s);
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, W, H);
    ctx.drawImage(video, (W - dw) / 2, (H - dh) / 2, dw, dh);
    drawTag(ctx, src.tag);
    encoding = true;
    canvas.toBlob((blob) => {
      encoding = false;
      if (!blob || !ws || ws.readyState !== 1) return;
      try { ws.send(blob); sent++; } catch { return; }
      if (state !== 'live') set('live');
    }, 'image/jpeg', 0.85);
  }

  return {
    get state() { return state; },
    get inUse() { return info.inUse; },
    get sent() { return sent; },
    enable() { if (enabled) return; enabled = true; tries = 0; connect(); },
    disable() {
      enabled = false; clearTimeout(retry); ticker.stop();
      if (ws) { try { ws.close(1000, 'off'); } catch { /* gone */ } ws = null; }
      if (video) video.srcObject = null;
      set('off');
    },
    destroy() { this.disable(); ticker.kill(); },
  };
}
