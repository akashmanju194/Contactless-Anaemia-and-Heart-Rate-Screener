"use strict";
const $ = (id) => document.getElementById(id);
const key = new URLSearchParams(location.search).get("k") || "";
const SVG = "http://www.w3.org/2000/svg";
const STEPS = ["consent", "heart", "eye", "result"];
let state = null, study = null, misses = 0, shownStep = null, busy = false;

/* ------------------------------------------------ talking to the app */
async function ask(path, options = {}) {
  const r = await fetch(path, { ...options, headers: { "X-Key": key, ...(options.headers || {}) } });
  if (!r.ok) throw Object.assign(new Error((await r.json().catch(() => ({}))).error || `Error ${r.status}`), { status: r.status });
  return r;
}
async function act(action, data = {}) {
  try {
    render(await (await ask("/act", { method: "POST", body: JSON.stringify({ action, ...data }) })).json());
  } catch (e) { if (!e.status) lost(); else console.warn(e.message); }
}
async function poll() {
  try {
    render(await (await ask("/state")).json());
    misses = 0;
    $("gone").hidden = true;
  } catch (e) { if (++misses >= 4) lost(); }
  setTimeout(poll, 250);
}
function lost() { $("gone").hidden = false; }

/* Each picture is fetched when the last one has been shown, so nothing piles up. */
async function film() {
  let after = -1;
  for (;;) {
    const img = state && state.step === "heart" ? $("heart-frame") : $("eye-frame");
    const live = state && state.camera.status === "on" && (state.step === "heart" || eyeIsLive());
    if (!live) { after = -1; await new Promise((r) => setTimeout(r, 120)); continue; }
    try {
      const r = await ask(`/frame?after=${after}`);
      if (r.status === 200) {
        after = +r.headers.get("X-Frame");
        const url = URL.createObjectURL(await r.blob());
        const old = img.src;
        if (state.step === "heart" || eyeIsLive()) {
          img.src = url;
          await img.decode().catch(() => {});
          img.hidden = false;
          if (old.startsWith("blob:")) URL.revokeObjectURL(old);
        }
      }
    } catch { await new Promise((r) => setTimeout(r, 300)); }
    await new Promise(requestAnimationFrame);
  }
}
const eyeIsLive = () => state.step === "eye" && state.eye.phase === "scanning" && state.eye.source === "camera";

/* ------------------------------------------------ small helpers */
const curl = (t) => String(t).replace(/'/g, "\u2019");
function say(el, text) { text = curl(text); if (el.textContent !== text) el.textContent = text; }
function make(name, attrs = {}, text) {
  const e = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}
/* Rebuild a group of buttons only when it changes, so keyboard focus is not lost on every update. */
function buttons(el, list) {
  const sign = JSON.stringify(list);
  if (el.dataset.sign === sign) return;
  el.dataset.sign = sign;
  el.replaceChildren(...list.map(([label, what, kind = "second"]) => {
    const b = document.createElement("button");
    b.className = kind; b.textContent = label; b.dataset.do = what;
    return b;
  }));
}
function paragraphs(el, list) {
  const sign = JSON.stringify(list);
  if (el.dataset.sign === sign) return;
  el.dataset.sign = sign;
  el.replaceChildren(...list.map((t) => Object.assign(document.createElement("p"), { textContent: curl(t) })));
}

/* ------------------------------------------------ the pulse plot: time across, heart rate up */
const LOW = 42, HIGH = 180;
function pulsePlot(el, { windows, window: span, limit, spectrum, leading, settled, label, wide }) {
  const w = el.clientWidth, h = el.clientHeight;
  if (!w || !h) return;
  const sign = JSON.stringify([w, h, windows, limit, spectrum, leading, settled]);
  if (el.dataset.sign === sign) return;
  el.dataset.sign = sign;
  const pad = wide ? Math.min(56, Math.max(20, w * 0.034)) : 34, right = wide ? 170 : 210, top = 10, bottom = 24;
  const [lo, hi] = wide ? [50, 100] : [LOW, HIGH];
  const x = (s) => pad + (s / limit) * (w - pad - right), y = (b) => top + (1 - (b - lo) / (hi - lo)) * (h - top - bottom);
  const svg = make("svg", { viewBox: `0 0 ${w} ${h}` });
  for (let b = Math.ceil(lo / 20) * 20; b <= hi; b += 20) {
    svg.append(make("line", { class: "rule", x1: wide ? 0 : pad, x2: w, y1: y(b), y2: y(b) }));
    svg.append(make("text", wide ? { x: pad, y: y(b) - 5 } : { x: pad - 8, y: y(b) + 5, "text-anchor": "end" }, b));
  }
  const every = wide ? 10 : 15;
  for (let s = 0; s <= limit; s += every) {
    svg.append(make("line", { class: "axis", x1: x(s), x2: x(s), y1: h - bottom, y2: h - bottom + 5 }));
    svg.append(make("text", { x: x(s), y: h - 3, "text-anchor": s ? "middle" : "start" }, s === limit ? `${s} seconds` : s));
  }
  if (leading) svg.append(make("line", { class: "lead", x1: pad, x2: w - right + 8, y1: y(leading), y2: y(leading) }));
  const step = (w - pad - right) / limit;
  windows.forEach((b, i) => {
    if (b < lo || b > hi) return;
    const end = x(Math.min(limit, span + i)), off = leading && Math.abs(b - leading) > 8;
    svg.append(make("line", { class: off ? "vote off" : "vote", x1: end - Math.max(3, step * 0.86), x2: end, y1: y(b), y2: y(b) }));
  });
  if (spectrum && spectrum.length) {
    const base = w - right + 14, reach = 66, floor = Math.min(...spectrum);
    const pts = spectrum.map((v, i) => `${(base + reach * (v - floor) / (1 - floor + 1e-6)).toFixed(1)},${y(LOW + 2 * i).toFixed(1)}`);
    svg.append(make("path", { class: "ridge", d: `M${base},${y(LOW)}L${pts.join("L")}L${base},${y(LOW + 2 * (spectrum.length - 1))}Z` }));
  }
  if (leading && settled) svg.append(make("text", { class: "now", x: w - (wide ? pad : 0), y: Math.min(h - 26, Math.max(36, y(leading) + 15)), "text-anchor": "end" }, label ?? Math.round(leading)));
  el.replaceChildren(svg);
}

/* ------------------------------------------------ dial: one tick for each second of usable signal */
(function drawDial() {
  for (let i = 0; i < 60; i++) {
    const a = (i * 6 - 90) * Math.PI / 180, r0 = i % 15 ? 50 : 46;
    $("dial-ticks").append(make("line", { x1: r0 * Math.cos(a), y1: r0 * Math.sin(a), x2: 58 * Math.cos(a), y2: 58 * Math.sin(a) }));
  }
})();

/* ------------------------------------------------ heart rate */
const CHECK_WORDS = {
  face: ["seen", "not seen"], light: ["good", "needs changing"], distance: ["good", "too far"], still: ["still", "moving"],
};
const PHONE_TIPS = "For an iPhone: keep it near the Mac and locked, with Wi-Fi and Bluetooth on and the same Apple Account.";
const otherCamera = (cam) => cam.other ? `Use ${cam.other}` : "Use another camera";
function cameraTrouble(cam) {
  if (cam.status === "unavailable") return cam.chosen
    ? "This camera is not answering. " + PHONE_TIPS
    : "The camera did not open. In System Settings, Privacy & Security, Camera, allow Terminal, then try again. Close other apps that use the camera.";
  if (cam.status === "ended") return "The recording has ended.";
  return cam.status === "on" ? "" : cam.chosen && cam.name ? `Opening ${cam.name}. A phone can take a few seconds.` : "Opening the camera";
}
function renderHeart(s) {
  const h = s.heart, trouble = cameraTrouble(s.camera), on = s.camera.status === "on";
  if (!on) $("heart-frame").hidden = true;
  say($("heart-note"), trouble);
  for (const dd of document.querySelectorAll("[data-check]")) {
    const v = on ? h.checks[dd.dataset.check] : null;
    say(dd, v === null || v === undefined ? "waiting" : CHECK_WORDS[dd.dataset.check][v ? 0 : 1]);
    dd.classList.toggle("bad", v === false);
  }
  $("switch-heart").hidden = s.replay;
  say($("switch-heart"), otherCamera(s.camera));
  say($("switch-note"), s.camera.alone && !s.replay ? "No other camera found. " + PHONE_TIPS : "");
  const says = $("heart-says"), detail = $("heart-detail"), running = h.phase === "waiting" || h.phase === "measuring";
  let head, more = "", acts = [], number = false;
  if (s.camera.status === "unavailable" || s.camera.status === "ended") {
    head = s.replay ? "The recording has stopped." : "I can't use the camera.";
    more = s.replay ? "" : "You can still check an eyelid from a photo file.";
    acts = [["Try again", "retry_camera", "key"], ["Go to the eyelid", "to-eye"]];
  } else if (h.phase === "ready") {
    head = h.hint && on ? h.hint : "Sit comfortably and look at the camera.";
    more = "Press Start when you are settled. It takes 15 to 60 seconds and stops as soon as it is sure.";
    acts = [["Skip to the eyelid", "to-eye", "text"]];
  } else if (h.phase === "waiting") {
    head = h.hint || "Good. Hold still.";
    more = "The clock starts when your face is clear.";
  } else if (h.phase === "measuring") {
    head = h.hint || (h.votes > .6 && h.windows.length > 5 ? "That's it. Keep still." : "Hold still and breathe normally.");
    more = h.windows.length ? "" : "Collecting the first eight seconds.";
  } else if (h.phase === "done") {
    number = true;
    head = h.result.bpm;
    more = h.result.confidence === "high"
      ? `The readings agreed after ${h.result.seconds} seconds.`
      : `Approximate. The signal stayed weak for ${h.result.seconds} seconds, so measure again to confirm.`;
    if (h.reference) more += ` The study's finger sensor read ${h.reference}.`;
    acts = [["Continue to the eyelid", "to-eye", "key"], ["Measure again", "heart_start"]];
  } else {
    head = "Not sure yet.";
    more = h.why.join(" ") + " What has been collected so far is kept.";
    acts = [["Keep measuring", "heart_more", "key"], ["Start over", "heart_start"], ["Skip to the eyelid", "to-eye", "text"]];
  }
  if (says.dataset.head !== String(head)) {
    says.dataset.head = head;
    says.classList.toggle("number", number);
    says.replaceChildren(curl(head));
    if (number) says.append(Object.assign(document.createElement("small"), { textContent: "beats a minute" }));
  }
  say(detail, more); detail.hidden = !more;
  buttons($("heart-actions"), acts);

  const dial = $("dial"), used = Math.max(h.seconds, h.seconds ? 0 : Math.min(h.pending, 8));
  dial.hidden = h.phase === "done" || h.phase === "failed" || !(on || s.camera.status === "opening");
  dial.disabled = !on;
  dial.classList.toggle("running", running);
  say($("dial-label"), running ? "Stop" : "Start");
  dial.setAttribute("aria-label", running ? `Stop measuring. ${Math.round(used)} seconds collected` : "Start measuring");
  [...$("dial-ticks").children].forEach((t, i) => t.classList.toggle("on", running && i < (used / h.limit) * 60));

  pulsePlot($("heart-plot"), { windows: h.windows, window: h.window, limit: Math.max(60, h.limit), spectrum: h.spectrum, leading: h.leading,
    settled: h.phase !== "done" && h.votes > .5 && h.windows.length > 3 });
  $("heart-plot").setAttribute("aria-label", h.windows.length ? `${h.windows.length} readings so far. ${Math.round(h.votes * 100)} percent agree on about ${Math.round(h.leading)} beats a minute.` : "No readings yet.");
  say($("heart-caption"), h.windows.length
    ? `Each dash is one 8-second stretch of video. ${Math.round(h.votes * h.windows.length)} of ${h.windows.length} agree on about ${Math.round(h.leading)}${h.votes < 1 ? "; the grey ones don't" : ""}. The curve on the right adds them all up.`
    : "Each dash will be what one 8-second stretch of video suggests. They scatter when the signal is poor and line up at your pulse when it is good.");
}

/* ------------------------------------------------ eyelid */
let mark = null, dragging = null, pictureKey = "";
const PROBLEMS = {
  "eye white not visible": "The eye white isn't visible, so the light can't be judged. Look up more, so that some white shows above the red strip.",
  "light too coloured": "The light is too strongly coloured to correct. Move to daylight or a white lamp.",
  "too dark": "The eyelid is too dark to measure. Turn it towards the light.",
  "too bright": "The eyelid is overexposed, so its true colour is lost. Move out of direct light and don't use a flash.",
  "frames disagree": "The pictures taken a moment apart gave different answers, so there is no reliable one. Try steadier, more even light.",
};
const problemText = (p) => PROBLEMS[p] || (p.includes("too bright") ? PROBLEMS["too bright"] : "The light in this picture is too unusual to judge the colour. Try daylight from a window.");

function showPicture(name, alt) {
  const want = `${name}:${state.eye.version}`, img = $("eye-frame");
  if (pictureKey === want) return;
  pictureKey = want;
  if (img.src.startsWith("blob:")) URL.revokeObjectURL(img.src);
  img.src = `/picture?name=${name}&v=${state.eye.version}&k=${encodeURIComponent(key)}`;
  img.alt = alt;
  img.hidden = false;
}
function imageArea() {
  const img = $("eye-frame"), box = $("eye-picture").getBoundingClientRect(), f = Math.min(box.width / (img.naturalWidth || 1), box.height / (img.naturalHeight || 1));
  const w = img.naturalWidth * f, h = img.naturalHeight * f;
  return { x: (box.width - w) / 2, y: (box.height - h) / 2, w, h, left: box.left, top: box.top };
}
function place(el, b, mirrored) {
  const a = imageArea();
  Object.assign(el.style, { left: `${a.x + (mirrored ? 1 - b[0] - b[2] : b[0]) * a.w}px`, top: `${a.y + b[1] * a.h}px`, width: `${b[2] * a.w}px`, height: `${b[3] * a.h}px` });
}
function renderEye(s) {
  const e = s.eye, o = e.outcome, live = eyeIsLive();
  const trouble = live ? cameraTrouble(s.camera) : "";
  let head, more = "", acts = [], note = "", aside = "";
  $("eye-held").replaceChildren(...(live && !trouble ? Array.from({ length: e.needed }, (_, i) => Object.assign(document.createElement("li"), { className: i < e.good ? "on" : "" })) : []));
  if (!s.can.eye) {
    head = "The eyelid check isn't installed.";
    more = "Its model file is missing. The README explains how to build it.";
    acts = [["Go to the result", "to-result", "key"]];
  } else if (e.phase === "scanning" && e.source === "camera") {
    if (trouble && s.camera.status !== "opening") {
      head = "I can't use the camera."; more = "Choose a photo file instead, or try again.";
      acts = [["Try again", "retry_camera", "key"], [otherCamera(s.camera), "switch_camera"]];
    } else {
      head = trouble ? "Opening the camera." : e.hint;
      more = "The picture is taken by itself once the red inner side is sharp and clear.";
      acts = [["Take it now", "eye_take", "key"], [otherCamera(s.camera), "switch_camera", "text"]];
    }
    note = trouble;
    aside = s.camera.alone ? "No other camera found. " + PHONE_TIPS : "A phone photo usually gives a fairer answer. Laptop cameras wash out colour, and washed-out red looks like a pale eyelid.";
  } else if (e.phase === "scanning") {
    head = e.message || "Choose a close photo of the inner eyelid.";
    more = "Pull the lower lid down, look up, and photograph the eye from close by in daylight without flash. Keep some eye white in view.";
    acts = [["Choose a photo", "choose", "key"]];
    if (s.can.study_photo) acts.push(["Open a study photo", "study_photo", "text"]);
    note = "Or drop a JPG or PNG here.";
  } else if (e.phase === "draw") {
    head = "Show me where it is.";
    more = e.message;
    acts = [["Use this box", "use-box", mark ? "key" : "key off"], ["Take another", "eye_again"]];
    aside = "With the keyboard: Tab to the box, arrow keys to move it, Shift and arrow keys to resize it.";
  } else {
    head = o && o.problem && o.flagged === null ? "No answer from this picture." : "Does the line follow the red inner side?";
    more = o && o.flagged === null ? problemText(o.problem) : "Only accept it if the line surrounds the inner eyelid and not the skin, a finger or the lips.";
    acts = o && o.flagged === null ? [["Take another", "eye_again", "key"], ["Mark it myself", "eye_draw"], ["Finish without it", "eye_accept", "text"]]
      : [["Yes, use it", "eye_accept", "key"], ["Mark it myself", "eye_draw"], ["Take another", "eye_again"]];
    if (o && o.route === "corrected" && o.flagged !== null) aside = "The light here differs from the study's, so the colours were corrected using your eye white. That makes the answer a little weaker.";
  }
  if (e.phase !== "draw" && e.phase !== "confirm") acts.push(["Skip this", "to-result", "text"]);
  say($("eye-says"), head); say($("eye-detail"), more); say($("eye-aside"), aside);
  buttons($("eye-actions"), acts);
  const use = $("eye-actions").querySelector("[data-do=use-box]");
  if (use) { use.className = "key"; use.disabled = !mark; }
  for (const r of document.querySelectorAll("[name=source]")) { r.checked = (r.value === "camera") === (e.source === "camera"); r.disabled = !s.can.eye || (s.replay && r.value === "camera"); }

  if (e.phase === "confirm") showPicture("outline", "Your picture with the measured area outlined");
  else if (e.phase === "draw") showPicture("whole", "Your picture. Mark the inner eyelid on it");
  else {
    if (pictureKey) { pictureKey = ""; $("eye-frame").hidden = true; }
    if (!live || trouble) $("eye-frame").hidden = true;
    $("eye-frame").alt = "Live camera picture";
  }
  say($("eye-note"), note);
  $("eye-found").hidden = !(live && e.box && !$("eye-frame").hidden);
  if (!$("eye-found").hidden) place($("eye-found"), e.box, !s.replay);
  $("eye-picture").classList.toggle("marking", e.phase === "draw");
  if (e.phase !== "draw") mark = null;
  $("eye-drawn").hidden = e.phase !== "draw" || !mark;
  if (mark) place($("eye-drawn"), mark, false);

  $("lamps").hidden = !(e.phase === "confirm" && o);
  if (e.phase !== "confirm") { $("lamps").open = false; $("lamp-row").dataset.sign = ""; }
  if (e.lamps.length && $("lamp-row").dataset.sign !== String(e.version)) {
    $("lamp-row").dataset.sign = e.version;
    $("lamp-row").replaceChildren(...e.lamps.map((l, i) => {
      const f = document.createElement("figure"), c = document.createElement("figcaption");
      f.append(Object.assign(new Image(), { src: `/picture?name=lamp${i}&v=${e.version}&k=${encodeURIComponent(key)}`, alt: "" }), c);
      c.append(Object.assign(document.createElement("b"), { textContent: l.name }), !l.ok ? "Eyelid not found" : l.flagged === null ? "No answer" : l.flagged ? "Flagged" : "Not flagged");
      return f;
    }));
  }
}

/* ------------------------------------------------ result */
function peoplePlot(holder, scores, mine, who) {
  const plot = document.createElement("div"), w = holder.clientWidth || 600, h = 116;
  plot.className = "plot";
  const lo = Math.min(-3, mine - .3), hi = Math.max(3, mine + .3), left = 128, x = (v) => left + (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo) * (w - left - 8);
  const svg = make("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Study participants with and without anemia by score. The two groups overlap widely. The new score is marked." });
  [["With anemia", 1, 26], ["Without", 0, 62]].forEach(([name, group, y]) => {
    svg.append(make("text", { class: "group", x: 0, y: y + 15 }, name));
    scores.filter((s) => s[0] === group).forEach((s) => svg.append(make("line", { class: "person", x1: x(s[1]), x2: x(s[1]), y1: y, y2: y + 22 })));
  });
  svg.append(make("line", { class: "cut", x1: x(0), x2: x(0), y1: 20, y2: 92 }));
  svg.append(make("text", { x: x(0) + 8, y: 110 }, "flagged"), make("text", { x: x(0) - 8, y: 110, "text-anchor": "end" }, "not flagged"));
  const near = x(mine) > w - 60;
  svg.append(make("line", { class: "you", x1: x(mine), x2: x(mine), y1: 14, y2: 92 }), make("text", { class: "you-label", x: x(mine) + (near ? -6 : 6), y: 14, "text-anchor": near ? "end" : "start" }, who));
  plot.append(svg);
  return plot;
}
function renderResult(s) {
  const h = s.heart, e = s.eye, o = e.phase === "done" ? e.outcome : null;
  const sign = JSON.stringify([h.result, o, innerWidth, !!study]);
  if ($("r-eye").dataset.sign === sign) return;
  $("r-eye").dataset.sign = sign;
  const el = (tag, cls, text) => Object.assign(document.createElement(tag), { className: cls, textContent: text });
  const again = (label, what) => { const p = el("p", "actions", ""), b = el("button", "second", label); b.dataset.do = what; p.append(b); return p; };

  const heart = $("r-heart");
  if (h.result) {
    const big = el("p", "big", h.result.bpm);
    big.append(el("small", "", "beats a minute"));
    heart.replaceChildren(big);
    paragraphs($("r-heart-note"), [
      h.result.confidence === "high" ? "Clear reading. In testing, 98 of 100 readings this clear were within 5 beats of a finger sensor."
        : "Approximate reading from a weak signal. In testing, only about two in three readings like this were within 5 beats of a finger sensor. Measure again to confirm.",
      "Resting adults are usually between 60 and 100. The camera is least reliable above 105."]);
  } else {
    heart.replaceChildren(el("p", "verdict", "Not measured."), again("Measure it now", "to-heart"));
    paragraphs($("r-heart-note"), []);
  }

  const eye = $("r-eye");
  if (!o || o.flagged === null) {
    eye.replaceChildren(el("p", "verdict", o ? "No answer." : "Not checked."), again(o ? "Try another picture" : "Check it now", "to-eye"));
    paragraphs($("r-eye-note"), o ? [problemText(o.problem)] : []);
    return;
  }
  eye.replaceChildren(el("p", o.flagged ? "verdict crossed" : "verdict", o.flagged ? "Flagged. Ask for a blood test." : "Not flagged. Anemia is still possible."));
  const rate = study && study.rates[o.route], scores = study && study.scores[o.route];
  if (scores && scores.length) {
    const fig = el("figure", "people", "");
    eye.append(fig);
    fig.append(peoplePlot(fig, scores, o.score, e.source === "study" ? "study photo" : "you"));
  }
  const notes = [];
  if (e.source === "study") notes.push("This is a photo from a public study. It is not the person whose heart rate is shown above.");
  if (rate) notes.push(`In a study of 93 people in India, this check flagged ${rate.found} of every 100 people with anemia. It also flagged ${rate.false_alarm} of every 100 without it, so being flagged alone says little.`);
  if (o.route === "corrected") notes.push("Colours were corrected for the light using your eye white.");
  if (e.source === "camera") notes.push("Laptop cameras wash out colour and tend to flag nearly everyone. A close phone photo is a fairer test.");
  notes.push("Only a blood test can confirm or rule out anemia.");
  paragraphs($("r-eye-note"), notes);
}

/* ------------------------------------------------ everything */
function render(s) {
  state = s;
  const at = STEPS.indexOf(s.step);
  if (shownStep !== s.step) {
    const first = shownStep === null;
    shownStep = s.step;
    $("canvas").style.setProperty("--at", at);
    document.querySelectorAll(".sheet").forEach((el) => { const here = el.dataset.step === s.step; el.classList.toggle("here", here); el.inert = !here; if (here) el.scrollTop = 0; });
    if (!first) document.querySelector(".sheet.here h1").focus({ preventScroll: true });
    moveNeedle();
  }
  document.querySelectorAll("[data-go]").forEach((b) => {
    const i = STEPS.indexOf(b.dataset.go);
    b.disabled = s.step === "consent" || i === 0;
    if (i === at) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current");
  });
  say($("rail-heart"), s.heart.result ? String(s.heart.result.bpm) : "");
  say($("rail-eye"), s.eye.phase === "done" && s.eye.outcome ? (s.eye.outcome.flagged === null ? "no answer" : s.eye.outcome.flagged ? "flagged" : "not flagged") : "");
  $("replay-flag").hidden = !s.replay;
  $("replay-offer").hidden = !s.can.replay;
  $("setup-problem").hidden = !s.error; say($("setup-problem"), s.error);
  if (s.step === "heart") renderHeart(s);
  if (s.step === "eye") renderEye(s);
  if (s.step === "result") renderResult(s);
}
function moveNeedle() {
  const b = document.querySelector(`[data-go=${shownStep}]`);
  if (b) $("needle").style.left = `${b.getBoundingClientRect().left}px`;
}
function drawExample() {
  if (!study || !study.example) return;
  const x = study.example;
  $("example").hidden = false;
  pulsePlot($("example-plot"), { windows: x.windows, window: x.window, limit: x.seconds, leading: x.bpm, settled: true, wide: true });
  say($("example-note"), `One minute of one person from the study. Each dash is what 8 seconds of video suggested; together they say ${x.bpm} beats a minute. The finger sensor said ${x.reference}. The next step draws the same picture of you.`);
}

const LOCAL = {
  "begin": () => act("begin"),
  "begin-replay": () => act("begin", { replay: true }),
  "dial": () => act(["waiting", "measuring"].includes(state.heart.phase) ? "heart_stop" : "heart_start"),
  "to-heart": () => act("go", { step: "heart" }),
  "to-eye": () => act("go", { step: "eye" }),
  "to-result": () => act("go", { step: "result" }),
  "choose": () => $("file").click(),
  "use-box": () => useBox(),
  "quit": async () => { await act("quit"); lost(); },
};
document.addEventListener("click", (ev) => {
  const go = ev.target.closest("[data-go]"), b = ev.target.closest("[data-do]");
  if (go && !go.disabled) act("go", { step: go.dataset.go });
  if (b && !b.disabled) (LOCAL[b.dataset.do] || (() => act(b.dataset.do)))();
});
document.querySelectorAll("[name=source]").forEach((r) => r.addEventListener("change", () => act("eye_source", { source: r.value })));
$("lamps").addEventListener("toggle", () => { if ($("lamps").open && !state.eye.lamps.length) act("eye_lamps"); });

/* A photo is read here only to send it to the app on this same computer. */
async function sendPhoto(file) {
  if (!file || busy) return;
  busy = true;
  say($("eye-says"), "Looking at the photo.");
  let body = file;
  if (/hei[cf]/i.test(file.type + file.name)) {
    try {                                          // Safari can open iPhone HEIC photos; other browsers can't
      const pic = await createImageBitmap(file), c = document.createElement("canvas");
      c.width = pic.width; c.height = pic.height;
      c.getContext("2d").drawImage(pic, 0, 0);
      body = await new Promise((r) => c.toBlob(r, "image/png"));
    } catch {
      busy = false;
      say($("eye-says"), "This iPhone photo is in HEIC format.");
      $("eye-says").dataset.keep = "1";
      say($("eye-detail"), "Open it in Preview, choose Export, pick JPEG, and use that file.");
      return;
    }
  }
  try { render(await (await ask("/photo", { method: "POST", body })).json()); } catch (e) { if (!e.status) lost(); }
  busy = false;
}
$("file").addEventListener("change", (ev) => { sendPhoto(ev.target.files[0]); ev.target.value = ""; });
const pic = $("eye-picture");
["dragover", "dragenter"].forEach((n) => pic.addEventListener(n, (ev) => { ev.preventDefault(); pic.classList.add("drop"); }));
["dragleave", "drop"].forEach((n) => pic.addEventListener(n, (ev) => { ev.preventDefault(); pic.classList.remove("drop"); }));
pic.addEventListener("drop", (ev) => sendPhoto(ev.dataTransfer.files[0]));
["dragover", "drop"].forEach((n) => window.addEventListener(n, (ev) => ev.preventDefault()));

/* Marking the eyelid by hand: drag, or use the keyboard. */
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
function pointAt(ev) { const a = imageArea(); return [clamp((ev.clientX - a.left - a.x) / a.w, 0, 1), clamp((ev.clientY - a.top - a.y) / a.h, 0, 1)]; }
pic.addEventListener("pointerdown", (ev) => { if (state.eye.phase === "draw") { ev.preventDefault(); dragging = pointAt(ev); pic.setPointerCapture(ev.pointerId); } });
pic.addEventListener("pointermove", (ev) => {
  if (!dragging) return;
  const p = pointAt(ev);
  mark = [Math.min(p[0], dragging[0]), Math.min(p[1], dragging[1]), Math.abs(p[0] - dragging[0]), Math.abs(p[1] - dragging[1])];
  renderEye(state);
});
pic.addEventListener("pointerup", () => { dragging = null; if (mark && Math.min(mark[2], mark[3]) < .01) mark = null; renderEye(state); });
function useBox() { if (mark) { const [x, y, w, h] = mark; mark = null; act("eye_box", { x, y, w, h }); } }
document.addEventListener("keydown", (ev) => {
  if (!state || state.step !== "eye" || state.eye.phase !== "draw") return;
  if (ev.key === "Tab" && !mark) { mark = [.35, .45, .3, .15]; renderEye(state); return; }
  if (document.activeElement !== $("eye-drawn")) return;
  const d = { ArrowLeft: [-.01, 0], ArrowRight: [.01, 0], ArrowUp: [0, -.01], ArrowDown: [0, .01] }[ev.key];
  if (ev.key === "Enter") return useBox();
  if (!d) return;
  ev.preventDefault();
  if (ev.shiftKey) mark = [mark[0], mark[1], clamp(mark[2] + d[0], .02, 1 - mark[0]), clamp(mark[3] + d[1], .02, 1 - mark[1])];
  else mark = [clamp(mark[0] + d[0], 0, 1 - mark[2]), clamp(mark[1] + d[1], 0, 1 - mark[3]), mark[2], mark[3]];
  renderEye(state);
});

addEventListener("resize", () => { moveNeedle(); drawExample(); if (state) render(state); });
ask("/study").then((r) => r.json()).then((d) => { study = d; drawExample(); }).catch(() => {});
document.fonts.ready.then(() => { moveNeedle(); drawExample(); });
poll();
film();
