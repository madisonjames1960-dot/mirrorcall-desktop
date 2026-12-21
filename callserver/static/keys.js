"use strict";
const $ = (id) => document.getElementById(id);
let last = null;

function endText(ends) {
  if (!ends) return "no end date";
  return new Date(ends * 1000).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
}

async function copy(text, btn) {
  try {
    await navigator.clipboard.writeText(text);
    const old = btn.textContent;
    btn.textContent = "Copied ✓";
    setTimeout(() => { btn.textContent = old; }, 1500);
  } catch (e) {
    $("err").textContent = "Couldn't copy. Press and hold the key to copy it.";
  }
}

$("make").addEventListener("click", async () => {
  $("err").textContent = "";
  $("make").disabled = true;
  try {
    const r = await fetch("/api/keys", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Licence-Password": $("pw").value },
      body: JSON.stringify({ name: $("name").value, code: $("code").value, days: $("days").value }),
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) { $("err").textContent = d.error || "Something went wrong. Try again."; return; }
    last = d;
    $("summary").textContent = `For ${d.name} · key ID ${d.id} · ends: ${endText(d.ends)}`;
    $("key").textContent = d.key;
    $("result").classList.remove("hidden");
    $("result").scrollIntoView({ behavior: "smooth" });
  } catch (e) {
    $("err").textContent = "Couldn't reach the server. Check your internet and try again.";
  } finally {
    $("make").disabled = false;
  }
});

$("copyKey").addEventListener("click", () => last && copy(last.key, $("copyKey")));
$("copyMsg").addEventListener("click", () => last && copy(
  `Here is your MirrorCall key (ends: ${endText(last.ends)}). Open MirrorCall, paste it in the key box and press Activate:\n\n${last.key}`,
  $("copyMsg")));
