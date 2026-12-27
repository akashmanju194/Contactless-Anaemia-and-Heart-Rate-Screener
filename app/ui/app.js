"use strict";
const $ = (id) => document.getElementById(id);
const key = new URLSearchParams(location.search).get("k") || "";
let state = null, misses = 0, screen = null, busy = "", closed = false, mark = null;

/* ---- talking to the app */
async function ask(path, options = {}) {
  const r = await fetch(path, { ...options, headers: { "X-Key": key } });
  if (!r.ok) throw Object.assign(new Error(`Error ${r.status}`), { status: r.status });
  return r;
}
async function act(action, data = {}) {
  try { render(await (await ask("/act", { method: "POST", body: JSON.stringify({ action, ...data }) })).json()); }
  catch (e) { if (!e.status) $("gone").hidden = false; else console.warn(action, e.message); }
}
async function poll() {
  try {
    const s = await (await ask("/state")).json();
    misses = 0;
    if (!closed) { $("gone").hidden = true; render(s); }
  } catch { if (++misses >= 4) $("gone").hidden = false; }
  if (!closed) setTimeout(poll, 250);
}
const live = () => state && state.camera.status === "on" && (state.step === "heart" || (state.step === "eye" && state.eye.phase === "scanning" && state.eye.source === "camera"));
async function film() {                                  // the next camera picture is fetched once the last one is shown
  for (let after = -1; !closed;) {
    if (!live()) { after = -1; await new Promise((r) => setTimeout(r, 120)); continue; }
    try {
      const r = await ask(`/frame?after=${after}`);
      if (r.status === 200) {
        after = +r.headers.get("X-Frame");
        const url = URL.createObjectURL(await r.blob());
        if (live()) await show(url, "Live camera picture"); else URL.revokeObjectURL(url);
      }
    } catch { await new Promise((r) => setTimeout(r, 300)); }
    await new Promise(requestAnimationFrame);
  }
}

/* ---- the picture */
let still = "";
async function show(url, alt) {
  const img = $("frame"), old = img.src;
  img.src = url; img.alt = alt;
  await img.decode().catch(() => {});
  if (img.src.endsWith(url) || img.src === url) img.hidden = false;
  if (old.startsWith("blob:")) URL.revokeObjectURL(old);
}
function showStill(name, alt) {
  const want = `/picture?name=${name}&v=${state.eye.version}&k=${encodeURIComponent(key)}`;
  if (still !== want) { still = want; show(want, alt); }
}
function area() {                                        // where the picture sits inside its frame
  const img = $("frame"), b = $("picture").getBoundingClientRect(), f = Math.min(b.width / (img.naturalWidth || 1), b.height / (img.naturalHeight || 1));
  const w = img.naturalWidth * f, h = img.naturalHeight * f;
  return { x: 0, y: 0, w, h, left: b.left, top: b.top };
}
function place(el, [x, y, w, h], mirrored) {
  const a = area();
  Object.assign(el.style, { left: `${a.x + (mirrored ? 1 - x - w : x) * a.w}px`, top: `${a.y + y * a.h}px`, width: `${w * a.w}px`, height: `${h * a.h}px` });
}

/* ---- words and buttons; only touched when they change, so focus is not lost */
function fill(el, list, build) {
  const sign = JSON.stringify(list);
  if (el.dataset.sign === sign) return;
  el.dataset.sign = sign;
  el.replaceChildren(...list.map(build));
}
function say({ head, tone = "", more = [], small = [], main, others = [], links = [], note = "" }) {
  if ($("says").textContent !== head) $("says").textContent = head;
  $("says").className = tone;
  fill($("more"), [...more.map((t) => [t, ""]), ...small.map((t) => [t, "small"])], ([t, c]) => Object.assign(document.createElement("p"), { textContent: t, className: c }));
  const button = ([label, what, cls]) => { const b = Object.assign(document.createElement("button"), { textContent: label, className: cls }); b.dataset.do = what; return b; };
  fill($("buttons"), [...(main ? [[...main, "main"]] : []), ...others.map((b) => [...b, "other"])], button);
  fill($("links"), links.map((b) => [...b, "link"]), button);
  if ($("note").textContent !== note) $("note").textContent = note;
}
const CAMERA_HELP = "Open System Settings, then Privacy & Security, then Camera. Allow Terminal. Close other apps that use the camera.";

/* ---- heart rate */
function heart(s) {
  const h = s.heart, cam = s.camera.status, running = h.phase === "waiting" || h.phase === "measuring";
  $("number").hidden = h.phase !== "done";
  $("progress").hidden = !running;
  if (cam !== "on" && h.phase !== "done") $("frame").hidden = true;
  if (h.phase === "done") {
    $("number").textContent = h.result.bpm;
    return say({ head: "Your heart rate", more: ["beats in one minute", ...(h.result.confidence === "high" ? [] : ["The picture was not very clear. Check again to be sure."])],
      small: [h.reference ? `This is a recorded video. The finger sensor said ${h.reference}.` : "Most adults at rest are between 60 and 100."],
      main: ["Check again", "heart_start"], others: s.replay ? [] : [["Check eyelid", "open-eye"]] });
  }
  if (cam === "unavailable" || cam === "ended") return say({ head: "The camera did not open.", more: [CAMERA_HELP], main: ["Try again", "retry_camera"], links: [["Use another camera", "switch_camera"]] });
  const note = cam === "on" ? "" : "Opening the camera";
  if (h.phase === "failed") return say({ head: "Not done yet.", more: h.why, main: ["Continue", "heart_more"], others: [["Start again", "heart_start"]], note });
  if (running) {
    $("progress").max = h.limit; $("progress").value = h.seconds;
    return say({ head: h.hint || "Hold still.", more: ["It stops by itself when it is done."], others: [["Stop", "heart_stop"]], note });
  }
  say({ head: (cam === "on" && h.hint) || "Look at the camera and sit still.", more: ["It takes up to one minute."], main: ["Start", "heart_start"], links: s.replay ? [] : [["Use another camera", "switch_camera"]], note });
}

/* ---- eyelid */
const ANSWERS = {
  pale: ["Your eyelid looks pale.", "This can be a sign of anemia (low blood). Please get a blood test."],
  unsure: ["Not sure.", "The colour is in between. A blood test will tell you."],
  fine: ["Your eyelid does not look pale.", "That is a good sign. If you often feel weak or tired, still get a blood test."],
};
function eyelid(s) {
  const e = s.eye, cam = s.camera.status;
  $("number").hidden = $("progress").hidden = true;
  if (e.phase === "answer") {
    showStill("outline", "Your eyelid with a line around the red part");
    const [head, advice] = e.mixed ? ["Not sure.", "Your photos do not agree with each other. A blood test will tell you."] : ANSWERS[e.answer], r = s.rates;
    return say({ head, tone: e.answer, more: [advice, ...(e.message ? [e.message] : [])],
      small: [...(r.anemic_fine ? [`This check can be wrong. In our test it missed ${r.anemic_fine} of 100 people with anemia, and called ${r.healthy_pale} of 100 healthy people pale.`] : []),
        ...(e.source === "camera" ? ["Computer cameras can make an eyelid look paler than it is. A phone photo in daylight is better."] : []),
        e.pictures > 1 ? `This answer is from ${e.pictures} photos.` : "Add a second photo for a better answer."],
      main: ["Add another photo", e.source === "camera" ? "eye_more" : "choose-more"], others: [["Start again", "eye_again"]], links: [["The line is in the wrong place", "eye_draw"]] });
  }
  if (e.phase === "draw") {
    showStill("whole", "Your photo. Draw a box around the red part of the eyelid.");
    return say({ head: e.message, main: ["Done", "use-box"], others: [["Use another photo", "choose"], ["Use the camera", "eye_camera"]] });
  }
  still = "";
  const choose = [["Choose a photo", e.pictures ? "choose-more" : "choose"]];
  if (e.source === "photo") {
    $("frame").hidden = true;
    return say({ head: e.message || "Choose a photo of your eyelid.", more: ["Pull the lower eyelid down, look up, and take the photo from close. Daylight is best. No flash."],
      main: choose[0], others: [["Use the camera", "eye_camera"]], note: "You can also drop photos here." });
  }
  if (cam === "unavailable" || cam === "ended") {
    $("frame").hidden = true;
    return say({ head: "The camera did not open.", more: [CAMERA_HELP], main: ["Try again", "retry_camera"], others: choose, links: [["Use another camera", "switch_camera"]] });
  }
  if (cam !== "on") $("frame").hidden = true;
  say({ head: e.hint, more: ["Bring the eye close to the camera. The photo is taken by itself."], main: ["Take photo", "eye_take"], others: choose,
    links: [["Use another camera", "switch_camera"]], note: cam === "on" ? "" : "Opening the camera" });
}

/* ---- everything */
function render(s) {
  state = s;
  if (screen !== s.step) {
    const first = screen === null;
    screen = s.step; still = ""; mark = null;
    $("frame").hidden = true;
    $("home").hidden = s.step !== "home";
    $("check").hidden = s.step === "home";
    scrollTo(0, 0);
    if (!first) document.querySelector("main:not([hidden]) h1").focus({ preventScroll: true });
  }
  $("open-recording").hidden = !s.can.recording;
  $("open-eye").disabled = !s.can.eye;
  $("home-problem").hidden = !s.error && s.can.eye;
  $("home-problem").textContent = s.error || "The eyelid check is not installed. See the README file.";
  if (busy) say({ head: busy });
  else if (s.step === "heart") heart(s);
  else if (s.step === "eye") eyelid(s);
  const drawing = s.step === "eye" && s.eye.phase === "draw" && !busy;
  if (!drawing) mark = null;
  $("picture").classList.toggle("marking", drawing);
  $("drawn").hidden = !mark;
  if (mark) place($("drawn"), mark);
  const done = document.querySelector("[data-do=use-box]");
  if (done) done.disabled = !mark;
  const box = s.step === "eye" && live() && !$("frame").hidden && s.eye.box;
  $("found").hidden = !box;
  if (box) place($("found"), box, true);
}

let adding = false;
const LOCAL = {
  "home": () => act("go", { step: "home" }),
  "open-eye": () => act("go", { step: "eye" }),
  "open-heart": () => act("go", { step: "heart" }),
  "open-recording": () => act("go", { step: "heart", replay: true }),
  "choose": () => { adding = false; $("file").click(); },
  "choose-more": () => { adding = true; $("file").click(); },
  "use-box": useBox,
  "quit": async () => { await act("quit"); closed = true; $("gone").hidden = false; },
};
document.addEventListener("click", (ev) => {
  const b = ev.target.closest("[data-do]");
  if (b && !b.disabled) (LOCAL[b.dataset.do] || (() => act(b.dataset.do)))();
});

/* Photos go only to the app on this same computer, one after another. */
async function send(files, more) {
  if (busy || !files.length) return;
  for (const [i, file] of files.entries()) {
    busy = files.length > 1 ? `Checking photo ${i + 1} of ${files.length}.` : "Checking the photo.";
    render(state);
    try { state = await (await ask(`/photo${more || i ? "?more=1" : ""}`, { method: "POST", body: file })).json(); }
    catch (e) { if (!e.status) { $("gone").hidden = false; break; } }
  }
  busy = "";
  render(state);
}
$("file").addEventListener("change", (ev) => { send([...ev.target.files], adding); ev.target.value = ""; });
const pic = $("picture");
["dragover", "drop"].forEach((n) => addEventListener(n, (ev) => ev.preventDefault()));
pic.addEventListener("dragover", () => pic.classList.toggle("drop", state.step === "eye"));
["dragleave", "drop"].forEach((n) => pic.addEventListener(n, () => pic.classList.remove("drop")));
pic.addEventListener("drop", (ev) => { if (state.step === "eye") send([...ev.dataTransfer.files], state.eye.phase === "answer"); });

/* Drawing the box: drag, or use the keyboard. */
let from = null;
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const drawing = () => state && state.step === "eye" && state.eye.phase === "draw";
function at(ev) { const a = area(); return [clamp((ev.clientX - a.left - a.x) / a.w, 0, 1), clamp((ev.clientY - a.top - a.y) / a.h, 0, 1)]; }
pic.addEventListener("pointerdown", (ev) => { if (drawing()) { ev.preventDefault(); from = at(ev); pic.setPointerCapture(ev.pointerId); } });
pic.addEventListener("pointermove", (ev) => {
  if (!from) return;
  const p = at(ev);
  mark = [Math.min(p[0], from[0]), Math.min(p[1], from[1]), Math.abs(p[0] - from[0]), Math.abs(p[1] - from[1])];
  render(state);
});
pic.addEventListener("pointerup", () => { from = null; if (mark && Math.min(mark[2], mark[3]) < .01) mark = null; render(state); });
function useBox() { if (mark) { const [x, y, w, h] = mark; mark = null; act("eye_box", { x, y, w, h }); } }
document.addEventListener("keydown", (ev) => {
  if (!drawing()) return;
  if (ev.key === "Tab" && !mark) { mark = [.35, .45, .3, .15]; render(state); return; }
  const d = { ArrowLeft: [-.01, 0], ArrowRight: [.01, 0], ArrowUp: [0, -.01], ArrowDown: [0, .01] }[ev.key];
  if (document.activeElement !== $("drawn")) return;
  if (ev.key === "Enter") return useBox();
  if (!d) return;
  ev.preventDefault();
  const [x, y, w, h] = mark;
  mark = ev.shiftKey ? [x, y, clamp(w + d[0], .02, 1 - x), clamp(h + d[1], .02, 1 - y)] : [clamp(x + d[0], 0, 1 - w), clamp(y + d[1], 0, 1 - h), w, h];
  render(state);
});
addEventListener("resize", () => state && render(state));

poll();
film();
