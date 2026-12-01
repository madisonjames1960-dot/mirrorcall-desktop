// Shared WebRTC call logic for host and guest pages.
// The host always makes the offer; the guest answers.
//
// Reconnect rules:
// - The signaling socket reconnects forever (with back-off) until the call is ended.
// - A ping every 10 s detects a dead socket quickly (e.g. phone switched network).
// - When the socket drops but the video link (WebRTC) still works, the video keeps going.
// - When the video link breaks, the host restarts it (ICE restart) without a new link.
// - After a page reload, both sides say "hello"; the host builds a fresh link if needed.
"use strict";

class MirrorCallSession {
  constructor({ role, room, token, iceServers, localStream, remoteVideo, onStatus, onEvent, beforeReconnect }) {
    this.role = role;
    this.room = room;
    this.token = token || "";
    this.iceServers = iceServers;
    this.localStream = localStream;
    this.remoteVideo = remoteVideo;
    this.onStatus = onStatus || (() => {});
    this.onEvent = onEvent || (() => {});
    this.beforeReconnect = beforeReconnect || (async () => {});
    this.pc = null;
    this.ws = null;
    this.pendingIce = [];
    this.closed = false;
    this.retries = 0;
    this.peerPresent = false;
    this.lastPong = Date.now();
    this.dropTimer = null;
    this.pingTimer = setInterval(() => this._ping(), 10000);
    this._onOnline = () => this._kick("network back");
    window.addEventListener("online", this._onOnline);
  }

  // ---------- signaling socket ----------
  connect() {
    if (this.closed) return;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const q = new URLSearchParams({ room: this.room, role: this.role });
    if (this.token) q.set("token", this.token);
    const ws = new WebSocket(`${proto}://${location.host}/ws?${q}`);
    this.ws = ws;
    ws.onopen = () => { this.retries = 0; this.lastPong = Date.now(); };
    ws.onmessage = (e) => { let m; try { m = JSON.parse(e.data); } catch (_) { return; } this._onSignal(m); };
    ws.onclose = (e) => {
      if (this.ws !== ws || this.closed) return;
      if (e.code === 4000) { this.onEvent("ended", "The call has expired."); this.hangup(false); return; }
      if (e.code === 4001) { this.onEvent("ended", "This call was opened in another window."); this.hangup(false); return; }
      this._scheduleReconnect();
    };
  }

  _scheduleReconnect() {
    if (this.closed || this._reconnecting) return;
    this._reconnecting = true;
    const wait = Math.min(1000 * Math.pow(1.6, this.retries++), 10000);
    if (!this._mediaOk()) this.onStatus("Reconnecting…");
    setTimeout(async () => {
      this._reconnecting = false;
      if (this.closed) return;
      try { await this.beforeReconnect(); } catch (_) {}
      this.connect();
    }, wait);
  }

  _kick(why) {
    // force a fresh socket now (e.g. the phone just came back online)
    if (this.closed) return;
    if (this.ws && this.ws.readyState === WebSocket.OPEN) { this._checkMedia(); return; }
    if (this.ws) { try { this.ws.close(); } catch (_) {} }
    this.retries = 0;
    this._scheduleReconnect();
  }

  _ping() {
    if (this.closed || !this.ws) return;
    if (this.ws.readyState === WebSocket.OPEN) {
      if (Date.now() - this.lastPong > 25000) { try { this.ws.close(); } catch (_) {} return; }
      this.send({ type: "ping" });
    }
  }

  send(obj) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(obj));
  }

  _mediaOk() { return !!this.pc && this.pc.connectionState === "connected"; }

  _sayHello() { this.send({ type: "hello", connected: this._mediaOk() }); }

  // ---------- media link ----------
  _teardown() {
    clearTimeout(this.dropTimer);
    if (this.pc) { this.pc.onconnectionstatechange = null; this.pc.close(); this.pc = null; }
    this.remoteVideo.srcObject = null;
  }

  _newPeer() {
    this._teardown();
    this.pendingIce = [];
    const pc = new RTCPeerConnection({ iceServers: this.iceServers });
    this.pc = pc;
    const remote = new MediaStream();
    this.remoteVideo.srcObject = remote;
    pc.ontrack = (e) => {
      remote.addTrack(e.track);
      this.remoteVideo.play().catch(() => {});
      this.onEvent("remote-track", e.track.kind);
    };
    pc.onicecandidate = (e) => { if (e.candidate) this.send({ type: "ice", candidate: e.candidate }); };
    pc.onconnectionstatechange = () => {
      if (this.pc !== pc) return;
      const s = pc.connectionState;
      this.onEvent("pc-state", s);
      if (s === "connected") { clearTimeout(this.dropTimer); this.onStatus("Connected"); }
      else if (s === "connecting") this.onStatus("Connecting…");
      else if (s === "disconnected") {
        this.onStatus("Weak connection – reconnecting…");
        clearTimeout(this.dropTimer);
        this.dropTimer = setTimeout(() => this._checkMedia(), 4000);
      } else if (s === "failed") this._checkMedia();
    };
    return pc;
  }

  _checkMedia() {
    // Video link is broken (or never came up): repair it without a new invite link.
    if (this.closed || this._mediaOk()) return;
    if (!this.peerPresent) {
      if (this.pc && this.pc.connectionState === "failed") { this._teardown(); this.onEvent("peer-gone"); }
      return;
    }
    this.onStatus("Reconnecting video…");
    if (this.role === "host") this._offer(!!this.pc && this.pc.connectionState !== "closed");
    else this.send({ type: "state", restart: true });
  }

  _addLocal(pc, asAnswerer) {
    const s = this.localStream;
    for (const kind of ["audio", "video"]) {
      const track = s ? s.getTracks().find((t) => t.kind === kind) : null;
      if (asAnswerer) {
        if (track) pc.addTrack(track, s);
      } else {
        if (track && kind === "video") track.contentHint = "detail"; // keep the face sharp
        const tr = pc.addTransceiver(track || kind, { direction: "sendrecv", streams: s ? [s] : [],
          sendEncodings: kind === "video" ? [{ maxBitrate: 2500000, maxFramerate: 30 }] : undefined });
        if (kind === "video") {
          const p = tr.sender.getParameters();
          p.degradationPreference = "balanced";
          tr.sender.setParameters(p).catch(() => {});
        }
      }
    }
  }

  async _offer(iceRestart = false) {
    if (this._offering) return;
    this._offering = true;
    try {
      let pc = this.pc;
      const fresh = !pc || !iceRestart;
      if (fresh) { pc = this._newPeer(); this._addLocal(pc, false); }
      const offer = await pc.createOffer({ iceRestart: !fresh });
      await pc.setLocalDescription(offer);
      this.send({ type: "offer", sdp: pc.localDescription, fresh });
    } catch (e) {
      console.warn("offer failed", e);
    } finally {
      this._offering = false;
    }
  }

  async _flushIce() {
    for (const c of this.pendingIce) { try { await this.pc.addIceCandidate(c); } catch (_) {} }
    this.pendingIce = [];
  }

  async _onSignal(m) {
    switch (m.type) {
      case "pong":
        this.lastPong = Date.now();
        break;
      case "welcome":
        this.lastPong = Date.now();
        this.peerPresent = !!m.peerPresent;
        if (this.peerPresent) this._sayHello();
        else if (!this._mediaOk()) this.onStatus(this.role === "host" ? "Waiting for your guest…" : "Waiting for the host…");
        break;
      case "peer-joined":
        this.peerPresent = true;
        this.onEvent("peer-joined");
        this._sayHello();
        break;
      case "hello":
        // The other side (re)connected. Host rebuilds the video link unless both say it still works.
        this.peerPresent = true;
        if (this.role === "host" && !(m.connected && this._mediaOk())) {
          this.onStatus("Connecting…");
          await this._offer(false);
        }
        break;
      case "peer-left":
        this.peerPresent = false;
        this.onEvent("peer-left");
        if (this._mediaOk()) {
          // signaling blip only - keep the video running; it is repaired if it really breaks
          clearTimeout(this.dropTimer);
          this.dropTimer = setTimeout(() => this._checkMedia(), 8000);
        } else {
          this._teardown();
          this.onEvent("peer-gone");
          this.onStatus(this.role === "host" ? "Guest left. Waiting…" : "Host disconnected. Waiting…");
        }
        break;
      case "offer": {
        if (this.role !== "guest") break;
        try {
          const restart = !m.fresh && this.pc && this.pc.signalingState !== "closed" && this.pc.remoteDescription;
          const pc = restart ? this.pc : this._newPeer();
          await pc.setRemoteDescription(m.sdp);
          if (!restart) this._addLocal(pc, true);
          await this._flushIce();
          const answer = await pc.createAnswer();
          await pc.setLocalDescription(answer);
          this.send({ type: "answer", sdp: pc.localDescription });
        } catch (e) {
          console.warn("answer failed", e);
          this.send({ type: "state", restart: true });
        }
        break;
      }
      case "answer":
        if (this.role === "host" && this.pc && this.pc.signalingState === "have-local-offer") {
          try { await this.pc.setRemoteDescription(m.sdp); await this._flushIce(); }
          catch (e) { console.warn("bad answer", e); }
        }
        break;
      case "ice":
        if (!this.pc || !this.pc.remoteDescription) this.pendingIce.push(m.candidate);
        else { try { await this.pc.addIceCandidate(m.candidate); } catch (_) {} }
        break;
      case "state":
        if (this.role === "host" && m.restart && !this._mediaOk()) await this._offer(!!this.pc);
        break;
      case "bye":
        if (this.role === "guest") {
          this.onEvent("ended", m.reason || "The call has ended.");
          this.hangup(false);
        } else {
          // the guest pressed Leave: keep the room open for them or someone else
          this.peerPresent = false;
          this._teardown();
          this.onEvent("peer-gone");
          this.onStatus("Guest left. Waiting…");
        }
        break;
      case "error":
        this.onEvent("error", m.message);
        break;
    }
  }

  setMuted(kind, off) {
    if (!this.localStream) return;
    this.localStream.getTracks().filter((t) => t.kind === kind).forEach((t) => (t.enabled = !off));
  }

  hangup(notify = true) {
    if (notify) this.send({ type: "bye", reason: "The call has ended." });
    this.closed = true;
    clearInterval(this.pingTimer);
    clearTimeout(this.dropTimer);
    window.removeEventListener("online", this._onOnline);
    if (this.pc) this.pc.close();
    if (this.ws) this.ws.close();
    if (this.localStream) this.localStream.getTracks().forEach((t) => t.stop());
  }
}

function fmtTime(sec) {
  const m = Math.floor(sec / 60), s = sec % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}
