"use strict";
const $ = (id) => document.getElementById(id);
let stream = null, session = null, timer = null, started = 0;

// ---- host key: from the link (#key=...) or typed in, kept only for this tab ----
(function readKey() {
  // #key=... (bookmark link) or the full hand-over from the desktop app's "Start call" button:
  // #key=..&room=..&token=..&name=..&tag=..&auto=1   (the #part is never sent to any server)
  const h = new URLSearchParams(location.hash.slice(1));
  const key = h.get("key");
  if (key && /^[A-Za-z0-9_-]{16,}$/.test(key)) localStorage.setItem("mcKey", key);
  const room = h.get("room"), token = h.get("token");
  if (room && token && /^[A-Za-z0-9_-]{8,20}$/.test(room)) {
    localStorage.setItem("mcActive", JSON.stringify({
      room, hostToken: token, joinPath: "/" + room, name: h.get("name") || "", tag: h.get("tag") || "" }));
    if (h.get("name")) localStorage.setItem("mcName", h.get("name"));
    if (h.get("tag")) localStorage.setItem("mcTag", h.get("tag"));
    if (h.get("auto") === "1") {      // started from the app: always use the twin camera + voice
      localStorage.removeItem("mcCam");
      localStorage.removeItem("mcMic");
    }
  }
  if (location.hash) history.replaceState(null, "", location.pathname);
  if (!localStorage.getItem("mcKey")) $("keyBox").classList.remove("hidden");
})();
$("name").value = localStorage.getItem("mcName") || "";
$("tagText").value = localStorage.getItem("mcTag") || "";

const TWIN_CAM = /obs virtual camera|mirrorcall/i;
const TWIN_MIC = /cable output|vb-audio/i;

async function listDevices() {
  const devs = await navigator.mediaDevices.enumerateDevices();
  fill($("cam"), devs.filter((d) => d.kind === "videoinput"), TWIN_CAM, "camera");
  fill($("mic"), devs.filter((d) => d.kind === "audioinput"), TWIN_MIC, "microphone");
  hints();
}

function fill(sel, list, prefer, word) {
  const old = sel.value;
  sel.innerHTML = "";
  if (!list.length) sel.add(new Option(`No ${word} found`, ""));
  list.forEach((d, i) => sel.add(new Option(d.label || `${word} ${i + 1}`, d.deviceId)));
  const twin = list.find((d) => prefer.test(d.label));
  const saved = localStorage.getItem(sel.id === "cam" ? "mcCam" : "mcMic");
  if (old && list.some((d) => d.deviceId === old)) sel.value = old;
  else if (saved && list.some((d) => d.deviceId === saved)) sel.value = saved;
  else if (twin) sel.value = twin.deviceId;
}

function hints() {
  if (!stream) {
    $("camHint").textContent = "Click \"Allow camera & mic\" first to see your camera names.";
    $("camHint").className = "hint warn"; $("micHint").textContent = ""; return;
  }
  const cam = $("cam").selectedOptions[0]?.text || "";
  const mic = $("mic").selectedOptions[0]?.text || "";
  const ch = $("camHint"), mh = $("micHint");
  if (TWIN_CAM.test(cam)) { ch.textContent = "Good: this is your MirrorCall twin camera."; ch.className = "hint ok"; }
  else { ch.textContent = "Pick \"OBS Virtual Camera\" to send your twin. Start MirrorCall first."; ch.className = "hint warn"; }
  if (TWIN_MIC.test(mic)) { mh.textContent = "Good: this is your MirrorCall voice."; mh.className = "hint ok"; }
  else { mh.textContent = "For the processed voice pick \"CABLE Output\". Your normal mic also works."; mh.className = "hint"; }
}

async function openMedia() {
  $("err").textContent = "";
  if (stream) stream.getTracks().forEach((t) => t.stop());
  const cam = $("cam").value, mic = $("mic").value;
  const want = {
    video: cam ? { deviceId: { exact: cam }, width: { ideal: 1280 }, height: { ideal: 720 } } : true,
    audio: mic ? { deviceId: { exact: mic }, echoCancellation: true, noiseSuppression: false } : true,
  };
  try {
    stream = await navigator.mediaDevices.getUserMedia(want);
  } catch (e) {
    try { stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true }); }
    catch (e2) { $("err").textContent = "Camera/mic blocked or not found: " + e2.message; return false; }
  }
  $("self").srcObject = stream;
  if (cam) localStorage.setItem("mcCam", cam);
  if (mic) localStorage.setItem("mcMic", mic);
  await listDevices();
  $("create").disabled = false;
  $("allow").textContent = "Camera & mic ready";
  if (session) replaceTracks();
  return true;
}

function replaceTracks() {
  if (!session || !session.pc) return;
  session.localStream = stream;
  for (const sender of session.pc.getSenders()) {
    const kind = sender.track ? sender.track.kind : null;
    const t = kind && stream.getTracks().find((x) => x.kind === kind);
    if (t) sender.replaceTrack(t);
  }
}

$("allow").onclick = async () => { if (await openMedia() && pendingResume) finishResume(); };
$("cam").onchange = () => { hints(); if (stream) openMedia(); };
$("mic").onchange = () => { hints(); if (stream) openMedia(); };

$("create").onclick = async () => {
  $("err").textContent = "";
  let key = localStorage.getItem("mcKey") || $("hostKey").value.trim();
  if (!key) { $("err").textContent = "Enter your host key first."; return; }
  const name = $("name").value.trim();
  localStorage.setItem("mcName", name);
  const tag = $("tagText").value.trim();
  localStorage.setItem("mcTag", tag);
  $("create").disabled = true;
  try {
    const r = await fetch("/api/rooms", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Host-Key": key },
      body: JSON.stringify({ name, tag }),
    });
    const data = await r.json();
    if (r.status === 403) { localStorage.removeItem("mcKey"); $("keyBox").classList.remove("hidden"); }
    if (!r.ok) throw new Error(data.error || r.statusText);
    localStorage.setItem("mcKey", key);
    $("keyBox").classList.add("hidden");
    const info = await (await fetch(`/api/rooms/${data.room}`)).json();
    localStorage.setItem("mcActive", JSON.stringify({ ...data, name, tag }));
    startSession(data, info.iceServers);
  } catch (e) {
    $("err").textContent = "Could not create the call: " + e.message;
    $("create").disabled = false;
  }
};

function startSession(data, iceServers) {
  const url = location.origin + data.joinPath;
  $("link").textContent = url;
  const msg = `You're invited to a video call 📞\nTap to join: ${url}`;
  $("wa").href = "https://wa.me/?text=" + encodeURIComponent(msg);
  $("share").classList.remove("hidden");
  if (/^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname)) $("localWarn").classList.remove("hidden");
  $("controls").classList.remove("hidden");
  $("create").textContent = "Invite link created";

  session = new MirrorCallSession({
    role: "host", room: data.room, token: data.hostToken, iceServers,
    beforeReconnect: () => resumeRoom(data),
    localStream: stream, remoteVideo: $("remote"),
    onStatus: (s) => ($("status").textContent = s),
    onEvent: (ev, info) => {
      if (ev === "remote-track") $("ph").classList.add("hidden");
      if (ev === "pc-state" && info === "connected" && !timer) {
        started = Date.now();
        timer = setInterval(() => ($("status").textContent = "Connected · " + fmtTime(Math.round((Date.now() - started) / 1000))), 1000);
      }
      if (ev === "peer-gone") { $("ph").classList.remove("hidden"); clearInterval(timer); timer = null; }
      if (ev === "ended") endUi(info);
    },
  });
  session.connect();
  window.mcSession = session; // for testing
}

$("copy").onclick = async () => {
  try { await navigator.clipboard.writeText($("link").textContent); $("copy").textContent = "Copied ✓"; }
  catch (_) { $("copy").textContent = "Select and copy the link"; }
  setTimeout(() => ($("copy").textContent = "Copy invite link"), 2000);
};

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
$("end").onclick = () => {
  localStorage.removeItem("mcActive");
  if (session) session.hangup(true);
  endUi("You ended the call.");
};

function endUi(text) {
  localStorage.removeItem("mcActive");
  clearInterval(timer); timer = null;
  $("status").textContent = text || "Call ended";
  $("controls").classList.add("hidden");
  $("ph").classList.remove("hidden");
  const ph = $("ph"); ph.textContent = "";
  const b = document.createElement("b"); b.textContent = text || "Call ended";
  const sp = document.createElement("span"); sp.textContent = "Reload this page to start a new call.";
  ph.append(b, sp);
}

// ---- keep the call alive across a page refresh / server restart ----
async function resumeRoom(data) {
  const r = await fetch(`/api/rooms/${data.room}/resume`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ hostToken: data.hostToken, name: data.name, tag: data.tag }),
  });
  if (r.status === 410) { localStorage.removeItem("mcActive"); throw new Error("ended"); }
  return r.ok;
}

let pendingResume = null;
async function tryResume() {
  let data;
  try { data = JSON.parse(localStorage.getItem("mcActive") || "null"); } catch (_) { data = null; }
  if (!data || !data.room) return;
  $("status").textContent = "Reconnecting your call…";
  try {
    if (!(await resumeRoom(data))) throw new Error("server busy");
  } catch (e) {
    if (e.message === "ended") { $("status").textContent = "Your last call has ended."; return; }
    $("status").textContent = "Reconnecting… (server waking up)";
    setTimeout(tryResume, 4000);
    return;
  }
  $("name").value = data.name || $("name").value;
  $("tagText").value = data.tag || $("tagText").value;
  pendingResume = data;
  if (await openMedia()) finishResume();
  else $("status").textContent = "Click \"Allow camera & mic\" to rejoin your call";
}

async function finishResume() {
  const data = pendingResume; pendingResume = null;
  if (!data || session) return;
  const info = await (await fetch(`/api/rooms/${data.room}`)).json();
  $("create").disabled = true;
  startSession(data, info.iceServers);
}

navigator.mediaDevices.addEventListener?.("devicechange", listDevices);
listDevices().catch(() => {});
tryResume();
