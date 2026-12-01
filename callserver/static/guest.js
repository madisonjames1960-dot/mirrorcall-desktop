"use strict";
const $ = (id) => document.getElementById(id);
const room = location.pathname.split("/").pop();
const JOIN_KEY = "mcJoined:" + room;   // remembered only in this browser tab
let info = null, session = null, timer = null, waitTries = 0;

(async function load() {
  const joinedAs = sessionStorage.getItem(JOIN_KEY);   // "cam" | "audio" if already in this call
  try {
    const r = await fetch(`/api/rooms/${encodeURIComponent(room)}`);
    const data = await r.json();
    if (!r.ok) {
      const err = new Error(data.error || "This call has ended.");
      err.missing = r.status === 404;
      throw err;
    }
    info = data;
    $("who").textContent = data.hostName;
    $("hostShort").textContent = data.hostName;
    $("tag").textContent = data.tag || "digital twin";
    if (joinedAs) { join(joinedAs === "cam"); return; }   // page refreshed mid-call: rejoin by itself
    if (data.busy) $("err").textContent = "Someone else is already in this call.";
    $("join").disabled = false;
    $("joinAudio").disabled = false;
  } catch (e) {
    // If we were already in this call, the server may be restarting: wait for the host.
    if (joinedAs && e.missing !== false && waitTries++ < 40) {
      $("who").textContent = "Reconnecting…";
      $("sub").textContent = "Waiting for the call to come back. Please keep this page open.";
      setTimeout(load, 4000);
      return;
    }
    sessionStorage.removeItem(JOIN_KEY);
    $("who").textContent = "Call not available";
    $("sub").textContent = e.message;
  }
})();

async function getMedia(withCamera) {
  const tries = withCamera
    ? [{ video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } }, audio: true }, { audio: true }]
    : [{ audio: true }];
  for (const c of tries) {
    try { return await navigator.mediaDevices.getUserMedia(c); } catch (_) {}
  }
  return null; // still join: they can see and hear the host
}

async function join(withCamera) {
  $("join").disabled = $("joinAudio").disabled = true;
  if (!navigator.mediaDevices || !window.RTCPeerConnection) {
    $("err").textContent = "This browser can't do video calls. Open the link in Chrome or Safari.";
    return;
  }
  sessionStorage.setItem(JOIN_KEY, withCamera ? "cam" : "audio");
  const stream = await getMedia(withCamera);
  if (!stream) $("err").textContent = "Camera/mic not allowed – you will only see and hear the host.";
  $("gate").classList.add("hidden");
  $("stage").classList.remove("hidden");
  if (stream) $("self").srcObject = stream; else $("self").classList.add("hidden");
  if (!stream || !stream.getVideoTracks().length) { $("camBtn").classList.add("hidden"); $("self").classList.add("hidden"); }

  session = new MirrorCallSession({
    role: "guest", room, iceServers: info.iceServers, localStream: stream, remoteVideo: $("remote"),
    onStatus: (s) => ($("status").textContent = s),
    onEvent: (ev, msg) => {
      if (ev === "remote-track") $("ph").classList.add("hidden");
      if (ev === "pc-state" && msg === "connected" && !timer) {
        const t0 = Date.now();
        timer = setInterval(() => ($("status").textContent = "Connected · " + fmtTime(Math.round((Date.now() - t0) / 1000))), 1000);
      }
      if (ev === "peer-gone") { $("ph").classList.remove("hidden"); clearInterval(timer); timer = null; }
      if (ev === "ended" || ev === "error") finish(msg);
    },
  });
  session.connect();
  window.mcSession = session; // for testing
}

function finish(text) {
  sessionStorage.removeItem(JOIN_KEY);
  clearInterval(timer); timer = null;
  if (session) session.hangup(false);
  $("controls").classList.add("hidden");
  $("ph").classList.remove("hidden");
  $("ph").textContent = "";
  const b = document.createElement("b"); b.textContent = text || "The call has ended.";
  const s = document.createElement("span"); s.textContent = "You can close this page.";
  $("ph").append(b, s);
  $("status").textContent = "Ended";
  $("remote").srcObject = null;
}

$("join").onclick = () => join(true);
$("joinAudio").onclick = () => join(false);
$("mute").onclick = () => {
  const off = $("mute").classList.toggle("off");
  session && session.setMuted("audio", off);
  $("mute").textContent = off ? "Unmute" : "Mute";
};
$("camBtn").onclick = () => {
  const off = $("camBtn").classList.toggle("off");
  session && session.setMuted("video", off);
  $("camBtn").textContent = off ? "Camera on" : "Camera off";
};
$("end").onclick = () => { if (session) session.hangup(true); finish("You left the call."); };
