"use strict";

/* ------------------------------------------------------------------ state */
const $ = (sel, el = document) => el.querySelector(sel);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const ACCENTS = ["#e3b341", "#58a6ff", "#2dd4bf", "#a371f7", "#f778ba", "#79c0ff"];
const COL = { plain: "#2f9bff", ok: "#2ee66b", bad: "#ff4d4d", near: "#ff9f1a", miss: "#ffd60a" };
const MAX_ZOOM = 60;

const state = {
  status: null,
  panels: new Map(),      // model id -> panel record
  img: null,              // {el, proxy, proxyScale, w, h, name}
  file: null,             // the uploaded image File (kept so labels can be attached later)
  labelFile: null,        // optional YOLO .txt File attached by the user
  result: null,           // last /api/detect response
  conf: 0.25,
  showScores: false,
  showGT: true,
  showAblation: false,    // SAHI panels on?
  showTiles: false,       // draw the SAHI tile grid
  ablation: null,         // /api/detect response for the ablation group (current image)
  abortAb: null,
  route: "auto",           // MoE routing: "auto" (Gate A, default) | "gate_b" (CLIP gate) | a terrain name (gate skipped); drives MoE and MoE + SAHI
  routeSeq: 0,            // bumped on every change so late answers to an older choice are dropped
  moeSahiStale: false,    // MoE + SAHI was computed under an older routing choice and is hidden
  order: [],              // panel ids in display order (a model, then its SAHI panel, ...)
  view: { z: 1, cx: 0.5, cy: 0.5 },  // shared by every panel
  abort: null,
  raf: 0,
};

/* every result currently held (main + ablation) and the ones that are on screen */
/* Panels in display order: every main model followed by the SAHI panel(s) that wrap it; SAHI panels
   without a base model (the tile-trained one) come last. */
function displayOrder(models) {
  const main = models.filter((m) => m.group !== "ablation"), abl = models.filter((m) => m.group === "ablation");
  const out = [];
  for (const m of main) { out.push(m); out.push(...abl.filter((a) => a.base === m.id)); }
  out.push(...abl.filter((a) => !a.base || !main.some((m) => m.id === a.base)));
  return out;
}
const isSahi = (m) => m.group === "ablation";

const allResults = () => (state.result ? state.result.results.concat(state.ablation ? state.ablation.results : []) : []);
const visibleResults = () => {
  if (!state.result) return [];
  const list = state.result.results.concat(state.showAblation && state.ablation ? state.ablation.results : []);
  const pos = new Map(state.order.map((id, i) => [id, i]));
  return list.slice().sort((a, b) => pos.get(a.id) - pos.get(b.id));      // pairs stay adjacent
};

const failed = (r) => r.status === "error" || r.status === "absent";   // no detections to show
const TERRAIN_LABEL = { maritime: "Maritime (sea)", urban: "Urban", vegetation: "Vegetation" };
const terrainLabel = (c) => TERRAIN_LABEL[c] || c[0].toUpperCase() + c.slice(1);
const routeValue = () => (state.route === "auto" ? "" : state.route);
const gateName = (k) => (k === "b" ? "Gate B" : "Gate A");
const pct = (v, d = 0) => (v * 100).toFixed(d);
const isRouteDependent = (m) => { const b = m.base && state.status.models.find((x) => x.id === m.base); return !!(b && b.type === "moe"); };
/* Gate B (CLIP semantic gate) button: availability and tooltip come from the server's status */
function gateBButton() {
  const gb = state.status.gate_b || { status: "absent", message: "Gate B is not configured" };
  const base = "Gate B: frozen CLIP features, a trained probe blended with zero-shot text prompts. When the two votes disagree or the blend is below τ it adds the runner-up expert (top-2).";
  let tip = base, dis = false;
  if (gb.status === "absent") { tip = "Gate B is unavailable: " + (gb.message || "checkpoint not found") + " (copy the team repo's weights/semantic_gate.pt to ckp/semantic_gate.pt)"; dis = true; }
  else if (gb.status === "error") tip = "Gate B failed to load: " + gb.message;
  else if (gb.status === "synthetic") tip = base + " — checkpoint not found: SYNTHETIC stand-in.";
  if (gb.warning) tip += " ⚠ " + gb.warning;
  return `title="${esc(tip)}"${dis ? " disabled" : ""}`;
}
/* How "Mixture of Experts + SAHI" runs each expert (models.yaml expert_mode): plain terrains vs SAHI terrains */
function moeSahiModes() {
  const m = state.status.models.find((x) => x.expert_set === "tile"), modes = (m && m.expert_mode) || {};
  const classes = state.status.gate.classes;
  const sahiT = classes.filter((c) => (modes[c] || "sahi") === "sahi");
  return { sahiT, plainT: classes.filter((c) => !sahiT.includes(c)), tt: state.status.tile_trained || [] };
}
const f3 = (v) => v.toFixed(3);
const fInt = (v) => String(v);
const font = (w, px) => `${w} ${px}px system-ui, -apple-system, "Segoe UI", sans-serif`;

/* ------------------------------------------------------------------- init */
async function init() {
  let status;
  try {
    const r = await fetch("/api/status");
    if (!r.ok) throw new Error(r.statusText);
    status = await r.json();
  } catch (e) {
    showToast("Cannot reach the demo server: " + e.message);
    return;
  }
  state.status = status;

  const slider = $("#conf");
  slider.min = String(status.slider_min);
  state.conf = Math.max(status.slider_min, 0.25);
  slider.value = String(state.conf);
  $("#conf-out").textContent = state.conf.toFixed(2);

  $("#ver").textContent = `Demo build v${status.version} · ui ${status.build}`;
  renderChips();
  renderBanner();
  renderCkptTable();
  const ordered = displayOrder(status.models);
  state.order = ordered.map((m) => m.id);
  const mainIds = status.models.filter((m) => !isSahi(m)).map((m) => m.id);
  const accentOf = (m) => ACCENTS[(m.base && mainIds.includes(m.base) ? mainIds.indexOf(m.base) : isSahi(m) ? mainIds.length : mainIds.indexOf(m.id)) % ACCENTS.length];
  let soloNoteAdded = false;
  for (const m of ordered) {
    const solo = isSahi(m) && !(m.base && mainIds.includes(m.base));
    if (solo && !soloNoteAdded) {                      // left cell of the last row explains why this one has no partner
      const note = document.createElement("div");
      note.className = "solo-note"; note.hidden = true;
      note.innerHTML = "<b>Tile-trained model</b><br>Trained on 640 px tiles, so it is only evaluated with tiling. " +
        "Compare it with <b>Baseline + SAHI</b> above: same SAHI, different training. " +
        "It is also the vegetation expert of <b>Mixture of Experts + SAHI</b>.";
      $("#grid").appendChild(note); soloNoteAdded = true;
    }
    buildPanel(m, accentOf(m));
  }
  wireControls();
  setAblationVisible(false);
}

/* ------------------------------------------------------- header / status */
function renderChips() {
  const s = state.status;
  const count = (st) => s.slots.filter((x) => x.status === st).length;
  const loaded = count("loaded"), syn = count("synthetic"), err = count("error");
  const chips = [];
  chips.push(chip(`Device: ${s.device}`, s.device.startsWith("none") ? "warn" : "ok"));
  chips.push(chip(`${loaded}/${s.slots.length} checkpoints loaded`, loaded === s.slots.length ? "ok" : "warn"));
  if (syn) chips.push(chip(`${syn} synthetic`, "warn"));
  if (err) chips.push(chip(`${err} failed to load`, "danger"));
  const absent = count("absent");
  if (absent) chips.push(chip(`${absent} optional checkpoint${absent > 1 ? "s" : ""} missing`, ""));
  chips.push(chip(`${s.labels_indexed} label files indexed`, s.labels_indexed ? "ok" : ""));
  $("#chips").innerHTML = chips.join("");
}
const chip = (text, kind) => `<span class="chip ${kind}">${esc(text)}</span>`;

function renderBanner() {
  const s = state.status;
  const syn = s.slots.filter((x) => x.status === "synthetic");
  const err = s.slots.filter((x) => x.status === "error");
  const el = $("#banner");
  const parts = [];
  if (err.length) parts.push(`<b>${err.length} checkpoint(s) failed to load</b> (${err.map((x) => esc(x.key)).join(", ")}) - see "Checkpoint status" below.`);
  if (syn.length) parts.push(`<b>Synthetic preview:</b> ${syn.length} checkpoint file(s) not found in <code>ckp/</code>. Panels using them show <b>generated boxes, not model predictions</b>.`);
  el.hidden = parts.length === 0;
  el.className = "banner" + (err.length ? " danger" : "");
  el.innerHTML = parts.join("<br>");
}

function renderCkptTable() {
  const rows = state.status.slots.map((s) =>
    `<tr><td>${esc(s.key)}</td><td class="st-${s.status}">${esc(s.status)}</td><td class="path">${esc(s.path || "-")}</td><td>${esc(s.message || "")}</td></tr>`);
  $("#ckp-table").innerHTML = `<thead><tr><th>Slot</th><th>Status</th><th>File</th><th>Note</th></tr></thead><tbody>${rows.join("")}</tbody>`;
}

/* ----------------------------------------------------------------- panels */
function buildPanel(m, accent) {
  const el = document.createElement("article");
  el.className = "panel" + (isSahi(m) ? " sahi" : "");
  el.dataset.id = m.id;
  el.hidden = isSahi(m);                                 // SAHI panels appear when the switch is on
  el.style.setProperty("--accent", accent);
  el.innerHTML = `
    <header class="p-head">
      <div class="p-title"><h2>${esc(m.name)}</h2><p>${esc(m.subtitle)}</p></div>
      ${isSahi(m) ? '<span class="badge sahi">SAHI</span>' : ""}
      <span class="badge synthetic" hidden>SYNTHETIC</span>
      <span class="badge error" hidden>ERROR</span>
    </header>
    <div class="stage">
      <canvas aria-label="${esc(m.name)} detections"></canvas>
      <div class="msg">Upload an image to run every model</div>
      <div class="zoom-tag" hidden></div>
    </div>
    <div class="stats"><span class="stat-count">&ndash;</span><span class="stat-ms"></span><span class="stat-gt"></span><span class="stat-delta"></span><span class="stat-note"></span></div>
    ${m.type === "moe" ? `
      <div class="moe">
        <div class="route-ctl">
          <span class="route-label" title="One choice for both Mixture of Experts panels">Routing</span>
          <div class="seg route-seg" role="group" aria-label="MoE routing">
            <button type="button" data-route="auto" class="on" aria-pressed="true" title="Gate A (default): the MobileNetV3 terrain gate from the report looks at the image and picks the expert; top-2 when its top probability is below ${pct(state.status.gate.threshold)}%">Gate A</button>
            <button type="button" data-route="gate_b" aria-pressed="false" ${gateBButton()}>Gate B</button>
            ${state.status.gate.classes.map((c) => `<button type="button" data-route="${esc(c)}" aria-pressed="false" title="Skip the gate and use the ${esc(c)} expert">${esc(terrainLabel(c))}</button>`).join("")}
          </div>
        </div>
        <div class="gate-bars">
          ${state.status.gate.classes.map((c) => `<div class="gbar" data-c="${esc(c)}"><span>${esc(c)}</span><span class="gtrack"><i></i></span><span class="gp">&ndash;</span></div>`).join("")}
        </div>
        <p class="route"><span class="gate-name">Gate A · MobileNetV3 gate</span>: <span class="route-text">&ndash;</span></p>
        <p class="route votes muted" hidden></p>
        <p class="timing"></p>
      </div>` : ""}
    <div style="height:10px"></div>`;
  $("#grid").appendChild(el);

  const stage = $(".stage", el);
  const rec = {
    id: m.id, meta: m, el, stage,
    canvas: $("canvas", stage), msg: $(".msg", stage), zoomTag: $(".zoom-tag", stage),
    count: $(".stat-count", el), ms: $(".stat-ms", el), gtStat: $(".stat-gt", el), delta: $(".stat-delta", el), note: $(".stat-note", el),
    badgeSyn: $(".badge.synthetic", el), badgeErr: $(".badge.error", el),
    w: 0, h: 0, dpr: 1,
  };
  rec.ctx = rec.canvas.getContext("2d");
  state.panels.set(m.id, rec);
  el.querySelectorAll(".route-seg button").forEach((b) => b.addEventListener("click", () => setRoute(b.dataset.route)));

  new ResizeObserver(() => { sizeCanvas(rec); requestRender(); }).observe(stage);
  sizeCanvas(rec);
  attachInteraction(rec);

  if (m.status === "synthetic") rec.badgeSyn.hidden = false;
  if (m.status === "error") rec.badgeErr.hidden = false;
}

function sizeCanvas(rec) {
  const r = rec.stage.getBoundingClientRect();
  rec.dpr = Math.min(window.devicePixelRatio || 1, 2);
  rec.w = r.width; rec.h = r.height;
  rec.canvas.width = Math.max(1, Math.round(r.width * rec.dpr));
  rec.canvas.height = Math.max(1, Math.round(r.height * rec.dpr));
}

/* --------------------------------------------------------------- controls */
const isImage = (f) => f.type.startsWith("image/") || /\.(jpe?g|png|webp|bmp|gif)$/i.test(f.name);
const stemOf = (n) => n.replace(/\.[^.]+$/, "");

function wireControls() {
  const fileInput = $("#file"), drop = $("#drop");
  drop.addEventListener("click", () => fileInput.click());
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });
  fileInput.addEventListener("change", () => { handleFiles(fileInput.files); fileInput.value = ""; });

  window.addEventListener("dragover", (e) => { e.preventDefault(); document.body.classList.add("dragging"); });
  window.addEventListener("dragleave", (e) => { if (!e.relatedTarget) document.body.classList.remove("dragging"); });
  window.addEventListener("drop", (e) => {
    e.preventDefault(); document.body.classList.remove("dragging");
    if (e.dataTransfer && e.dataTransfer.files.length) handleFiles(e.dataTransfer.files);
  });
  window.addEventListener("paste", (e) => { if (e.clipboardData && e.clipboardData.files.length) handleFiles(e.clipboardData.files); });

  const labelsInput = $("#labels-file");
  $("#labels-btn").addEventListener("click", () => labelsInput.click());
  labelsInput.addEventListener("change", () => { if (labelsInput.files[0]) attachLabels(labelsInput.files[0]); labelsInput.value = ""; });

  const conf = $("#conf");
  conf.addEventListener("input", () => {
    state.conf = parseFloat(conf.value);
    $("#conf-out").textContent = state.conf.toFixed(2);
    updateStats(); renderCompare(); requestRender();
  });
  $("#scores").addEventListener("change", (e) => { state.showScores = e.target.checked; requestRender(); });
  $("#show-gt").addEventListener("change", (e) => {
    state.showGT = e.target.checked;
    updateGtLine(); requestRender();
  });

  // only the layout toggle: other segmented controls (the MoE routing buttons) share the .seg look but not this handler
  document.querySelectorAll(".layout-seg button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".layout-seg button").forEach((x) => { const on = x === b; x.classList.toggle("on", on); x.setAttribute("aria-pressed", on); });
    $("#grid").className = "grid cols-" + b.dataset.cols;
  }));

  const abl = state.status.models.filter((m) => m.group === "ablation");
  if (!abl.length) $("#sahi-toggle").closest("label").hidden = true;       // no SAHI models configured
  $("#sahi-toggle").addEventListener("change", (e) => {
    state.showAblation = e.target.checked;
    setAblationVisible(state.showAblation);
    if (state.showAblation && state.result) {
      if (!state.ablation) runAblation();
      else if (state.moeSahiStale) {
        const sahi = state.status.models.find((m) => isRouteDependent(m));
        if (sahi) refreshMoeSahi(++state.routeSeq, state.file, sahi.id);
      }
    }
    updateStats(); renderCompare(); requestRender();
  });
  $("#tiles-toggle").addEventListener("change", (e) => { state.showTiles = e.target.checked; requestRender(); });

  $("#reset").addEventListener("click", resetView);
  $("#export").addEventListener("click", exportPNG);
}

function setAblationVisible(on) {
  document.querySelectorAll(".panel.sahi, .solo-note").forEach((el) => { el.hidden = !on; });
  $("#tiles-label").hidden = !on;
  const d = $("#abl-desc");
  d.hidden = !on;
  if (on) {
    const s = state.status.sahi;
    d.textContent = `SAHI: each model's detector is also run on every ${s.slice_size}×${s.slice_size} tile of the full-resolution image ` +
      `(${Math.round(s.overlap * 100)}% overlap)${s.standard_pred ? " plus one whole-image pass" : ""}, shown next to the same model without SAHI. ` +
      "The report evaluated this only for the baseline and a tile-trained baseline (MoE + SAHI's vegetation expert), on Heridal (large frames where people are a few pixels wide after the usual downscale to 640 px); " +
      "the other SAHI panels are exploratory." +
      (() => { const { plainT, sahiT } = moeSahiModes(); return plainT.length && state.status.models.some((x) => x.expert_set === "tile")
        ? ` In Mixture of Experts + SAHI only the ${sahiT.join(" / ") || "–"} expert runs on tiles; the ${plainT.join(" and ")} expert${plainT.length > 1 ? "s run" : " runs"} plain, as in the team's moe_mixed_sahi variant.` : ""; })();
  }
}

function handleFiles(list) {
  const files = [...list];
  const img = files.find(isImage);
  const txts = files.filter((f) => /\.txt$/i.test(f.name));
  if (img) {
    const lab = txts.find((t) => stemOf(t.name) === stemOf(img.name)) || txts[0] || null;
    loadFile(img, lab);
  } else if (txts[0]) {
    attachLabels(txts[0]);
  } else if (files.length) {
    showToast("Please choose an image (JPG, PNG or WebP), optionally together with its .txt labels.");
  }
}

function resetView() { state.view = { z: 1, cx: 0.5, cy: 0.5 }; requestRender(); }

/* --------------------------------------------------- zoom / pan (shared) */
function attachInteraction(rec) {
  const c = rec.canvas;
  c.addEventListener("wheel", (e) => {
    if (!state.img) return;
    e.preventDefault();
    zoomAt(rec, e.clientX, e.clientY, Math.exp(-e.deltaY * (e.ctrlKey ? 0.012 : 0.0022)));
  }, { passive: false });

  let last = null;
  c.addEventListener("pointerdown", (e) => {
    if (!state.img) return;
    last = { x: e.clientX, y: e.clientY };
    c.setPointerCapture(e.pointerId); c.classList.add("panning");
  });
  c.addEventListener("pointermove", (e) => {
    if (!last || !state.img) return;
    const dx = e.clientX - last.x, dy = e.clientY - last.y;
    last = { x: e.clientX, y: e.clientY };
    const { s } = geom(rec.w, rec.h);
    state.view.cx -= dx / (s * state.img.w);
    state.view.cy -= dy / (s * state.img.h);
    clampView(); requestRender();
  });
  const end = () => { last = null; c.classList.remove("panning"); };
  c.addEventListener("pointerup", end);
  c.addEventListener("pointercancel", end);
  c.addEventListener("dblclick", resetView);
}

function geom(W, H, view = state.view) {
  const img = state.img;
  const s0 = Math.min(W / img.w, H / img.h);
  const s = s0 * view.z;
  return { s0, s, ox: W / 2 - view.cx * img.w * s, oy: H / 2 - view.cy * img.h * s };
}

function zoomAt(rec, clientX, clientY, factor) {
  const r = rec.canvas.getBoundingClientRect();
  const px = clientX - r.left, py = clientY - r.top;
  const v = state.view, img = state.img;
  const { s } = geom(rec.w, rec.h);
  const ix = v.cx * img.w + (px - rec.w / 2) / s;     // image point under the cursor
  const iy = v.cy * img.h + (py - rec.h / 2) / s;
  v.z = Math.min(MAX_ZOOM, Math.max(1, v.z * factor));
  const s2 = Math.min(rec.w / img.w, rec.h / img.h) * v.z;
  v.cx = (ix - (px - rec.w / 2) / s2) / img.w;
  v.cy = (iy - (py - rec.h / 2) / s2) / img.h;
  clampView(); requestRender();
}

function clampView() {
  const v = state.view;
  if (v.z <= 1.0001) { v.z = 1; v.cx = 0.5; v.cy = 0.5; return; }
  v.cx = Math.min(1, Math.max(0, v.cx));
  v.cy = Math.min(1, Math.max(0, v.cy));
}

/* ---------------------------------------------------------------- loading */
async function loadFile(file, labelFile = null) {
  hideToast();
  const url = URL.createObjectURL(file);
  const el = new Image();
  el.src = url;
  try { await el.decode(); }
  catch {
    URL.revokeObjectURL(url);
    showToast("This browser cannot display that file. Please use a JPG, PNG or WebP image.");
    return;
  }
  if (state.img) URL.revokeObjectURL(state.img.el.src);

  const w = el.naturalWidth, h = el.naturalHeight;
  let proxy = null, proxyScale = 1;
  if (Math.max(w, h) > 2600) {               // cheap low-zoom redraws for huge frames
    proxyScale = 2048 / Math.max(w, h);
    proxy = document.createElement("canvas");
    proxy.width = Math.round(w * proxyScale); proxy.height = Math.round(h * proxyScale);
    const pc = proxy.getContext("2d");
    pc.imageSmoothingQuality = "high";
    pc.drawImage(el, 0, 0, proxy.width, proxy.height);
  }
  state.img = { el, proxy, proxyScale, w, h, name: file.name };
  state.file = file;
  state.labelFile = labelFile;
  state.view = { z: 1, cx: 0.5, cy: 0.5 };
  $("#labels-btn").disabled = false;
  beginRun();
  runDetection();
}

function attachLabels(file) {
  if (!state.img || !state.file) { showToast("Choose an image first, then add its labels."); return; }
  hideToast();
  state.labelFile = file;
  beginRun();
  runDetection();
}

/* reset the UI to the "running" state (does not touch zoom) */
function beginRun() {
  state.result = null;
  state.ablation = null;
  state.moeSahiStale = false;
  if (state.abortAb) state.abortAb.abort();
  $("#export").disabled = true;
  $("#show-gt").disabled = true;
  $("#show-gt").closest("label").hidden = true;
  $("#gt-line").hidden = true;
  $("#compare").hidden = true;
  for (const p of state.panels.values()) {
    p.count.innerHTML = "&ndash;"; p.ms.textContent = ""; p.gtStat.textContent = "";
    p.badgeSyn.hidden = p.meta.status !== "synthetic"; p.badgeErr.hidden = p.meta.status !== "error";
    setMsg(p, p.meta.group === "ablation" && !state.showAblation ? "SAHI ablation is off" : "Running…", "busy");
  }
  resetMoe();
  requestRender();
}

async function runDetection() {
  if (state.abort) state.abort.abort();
  const ac = new AbortController();
  state.abort = ac;
  try {
    const fd = new FormData();
    fd.append("file", state.file, state.file.name);
    fd.append("route", routeValue());
    if (state.labelFile) fd.append("labels", state.labelFile, state.labelFile.name);
    const resp = await fetch("/api/detect", { method: "POST", body: fd, signal: ac.signal });
    if (!resp.ok) {
      const body = await resp.json().catch(() => ({}));
      throw new Error(body.detail || resp.statusText);
    }
    applyResult(await resp.json());
    if (state.showAblation) runAblation();
  } catch (e) {
    if (e.name === "AbortError") return;
    for (const p of state.panels.values()) if (p.meta.group !== "ablation") setMsg(p, "No result", "err");
    showToast("Detection failed: " + e.message);
  }
}

/* One request for one model of one group, with the current routing choice. */
async function fetchModel(group, only, signal) {
  const fd = new FormData();
  fd.append("file", state.file, state.file.name);
  fd.append("group", group);
  fd.append("only", only);
  const route = state.route;
  fd.append("route", routeValue());
  if (state.labelFile) fd.append("labels", state.labelFile, state.labelFile.name);
  const resp = await fetch("/api/detect", { method: "POST", body: fd, signal });
  if (!resp.ok) { const b = await resp.json().catch(() => ({})); throw new Error(b.detail || resp.statusText); }
  return { res: await resp.json(), route };
}

/* The SAHI panels run one model at a time (each is ~49 forward passes), so results appear as they finish. */
async function runAblation() {
  if (!state.file || !state.result) return;
  if (state.abortAb) state.abortAb.abort();
  const ac = new AbortController();
  state.abortAb = ac;
  const shown = state.file;
  const ids = state.order.filter((id) => isSahi(state.panels.get(id).meta));
  state.ablation = { results: [] };
  state.moeSahiStale = false;
  for (const id of ids) setMsg(state.panels.get(id), "Waiting…", "busy");
  for (const id of ids) {
    const p = state.panels.get(id);
    setMsg(p, "Running tiles…", "busy");
    try {
      let out, tries = 0;
      do { out = await fetchModel("ablation", id, ac.signal); }
      while (isRouteDependent(p.meta) && out.route !== state.route && !ac.signal.aborted && ++tries < 4);   // routing changed meanwhile
      if (state.file !== shown || ac.signal.aborted) return;       // a newer image replaced this one meanwhile
      state.ablation.results.push(...out.res.results);
      applyPanelResults(out.res.results);
      updateStats(); renderCompare(); requestRender();
    } catch (e) {
      if (e.name === "AbortError") return;
      setMsg(p, "No result", "err");
      showToast(`SAHI failed for ${p.meta.name}: ${e.message}`);
    }
  }
}

/* ---- MoE routing: one choice (the gate, or a terrain) for both Mixture of Experts panels ---- */
function setRoute(v) {
  if (v === state.route) return;
  state.route = v;
  document.querySelectorAll(".route-seg button").forEach((b) => {
    const on = b.dataset.route === v; b.classList.toggle("on", on); b.setAttribute("aria-pressed", on);
  });
  const gb = state.status.gate_b;
  if (v === "gate_b" && gb && gb.warning) showToast(gb.warning);
  if (state.result) rerunMoe();
}

/* Only the two MoE panels depend on the routing: re-run just those, not the whole page. */
async function rerunMoe() {
  if (!state.file || !state.result) return;
  const my = ++state.routeSeq, shown = state.file;
  const moe = state.status.models.find((m) => m.type === "moe");
  if (!moe) return;
  setMsg(state.panels.get(moe.id), "Routing…", "busy");
  try {
    const { res } = await fetchModel("main", moe.id);
    if (my !== state.routeSeq || state.file !== shown || !state.result) return;
    state.result.results = state.result.results.map((r) => (r.id === moe.id ? res.results[0] : r));
    state.result.gate = res.gate;
    applyPanelResults(res.results);
    updateMoe(state.result); updateStats(); renderCompare(); requestRender();
  } catch (e) {
    setMsg(state.panels.get(moe.id), "No result", "err");
    showToast("Routing failed: " + e.message);
    return;
  }
  const sahi = state.status.models.find((m) => m.base === moe.id);
  if (sahi && state.ablation && state.ablation.results.some((r) => r.id === sahi.id)) {
    if (state.showAblation) await refreshMoeSahi(my, shown, sahi.id);
    else state.moeSahiStale = true;                                  // hidden: redo it when it is switched on
  }
}

async function refreshMoeSahi(my, shown, id) {
  const p = state.panels.get(id);
  setMsg(p, "Running tiles…", "busy");
  try {
    const { res } = await fetchModel("ablation", id);
    if (my !== state.routeSeq || state.file !== shown || !state.ablation) return;
    state.ablation.results = state.ablation.results.map((r) => (r.id === id ? res.results[0] : r));
    state.moeSahiStale = false;
    applyPanelResults(res.results);
    updateStats(); renderCompare(); requestRender();
  } catch (e) {
    setMsg(p, "No result", "err");
    showToast(`SAHI failed for ${p.meta.name}: ${e.message}`);
  }
}

/* ---------------------------------------------------------------- results */
function applyPanelResults(results) {
  for (const r of results) {
    const p = state.panels.get(r.id);
    if (!p) continue;
    p.badgeSyn.hidden = !r.synthetic;
    p.badgeErr.hidden = r.status !== "error";
    if (failed(r)) setMsg(p, r.message || "Model failed", r.status === "absent" ? "" : "err");
    else setMsg(p, "", "");
  }
}

function applyResult(res) {
  state.result = res;
  applyPanelResults(res.results);
  updateMoe(res);
  $("#show-gt").disabled = !res.gt;
  $("#show-gt").closest("label").hidden = !res.gt;            // nothing to show for an unlabeled image
  updateGtLine();
  updateStats();
  renderCompare();
  $("#export").disabled = false;
  requestRender();
}

function updateGtLine() {
  const res = state.result;
  const line = $("#gt-line"), info = $("#gt-info"), legend = $("#gt-legend");
  if (!res) { line.hidden = true; return; }
  line.hidden = false;
  if (res.gt) {
    const n = res.gt.n;
    info.textContent = `Ground truth: ${n} ${n === 1 ? "person" : "people"} (${res.gt.source}).`;
    legend.hidden = !state.showGT;
  } else {
    info.textContent = "No ground-truth labels for this image: showing detections only (blue boxes).";
    legend.hidden = true;
  }
}

/* TP / FP / FN at the current confidence threshold (matches were made once, on the server,
   in score order, so filtering by score gives exactly the matches of a run at that threshold). */
function statsFor(r, conf) {
  const gt = state.result && state.result.gt;
  if (!gt || failed(r)) return null;
  let n = 0, tp = 0, near = 0;
  for (const d of r.detections) {
    if (d.score < conf) continue;
    n++;
    if (d.gt >= 0) tp++;
    else if (d.fp === "loc" || d.fp === "dup") near++;     // overlaps a labelled person but does not count
  }
  const fp = n - tp, fn = gt.n - tp, den = 2 * tp + fp + fn;
  return {
    tp, fp, fn, n, near, bg: fp - near,
    precision: n ? tp / n : null,           // undefined when nothing was detected
    recall: gt.n ? tp / gt.n : null,
    f1: den ? (2 * tp) / den : null,
  };
}

function updateStats() {
  if (!state.result) return;
  for (const r of allResults()) {
    const p = state.panels.get(r.id);
    if (!p) continue;
    if (failed(r)) { p.count.innerHTML = "&ndash;"; p.ms.textContent = ""; p.gtStat.textContent = ""; continue; }
    const n = r.detections.filter((d) => d.score >= state.conf).length;
    p.count.textContent = `${n} ${n === 1 ? "person" : "persons"}`;
    p.ms.textContent = r.ms == null ? "" : `${r.sahi ? (r.sahi.n_tiles ? r.sahi.n_tiles + " tiles · " : "whole image · ") : ""}${Math.round(r.ms)} ms${r.synthetic ? " (synthetic)" : ""}`;
    const st = statsFor(r, state.conf);
    p.gtStat.textContent = st ? `TP ${st.tp} · FP ${st.fp}${st.near ? ` (${st.near} near a person)` : ""} · FN ${st.fn}` : "";
    p.delta.textContent = "";
    p.note.textContent = r.moe && isSahi(p.meta) && r.moe.experts            // which weights ran, and who chose them
      ? `${r.moe.manual ? "Manual" : gateName(r.moe.gate)} → ${r.moe.routed.join(" + ")} · ${r.moe.experts.map((e) => `${e.file || "?"} (${e.mode === "plain" ? "plain" : "SAHI"})`).join(", ")}` : "";
    if (isSahi(p.meta)) {                                           // what SAHI changed
      const ref = refFor(p.meta), rr = ref && allResults().find((x) => x.id === ref.id);
      if (rr && !failed(rr)) {
        const sg = (v) => (v > 0 ? "+" : v < 0 ? "−" : "±") + Math.abs(v);
        const rs = statsFor(rr, state.conf);
        const label = p.meta.base ? "vs plain" : `vs ${ref.name}`;
        if (st && rs) p.delta.textContent = `${label}: TP ${sg(st.tp - rs.tp)} · FP ${sg(st.fp - rs.fp)} · FN ${sg(st.fn - rs.fn)}`;
        else p.delta.textContent = `${label}: ${sg(n - rr.detections.filter((d) => d.score >= state.conf).length)} persons`;
      }
    }
  }
}

/* the panel a SAHI panel is compared with: its base model, or (tile-trained) "Baseline + SAHI" */
function refFor(m) {
  if (m.base) return state.status.models.find((x) => x.id === m.base);
  const first = state.status.models.find((x) => !isSahi(x));
  return first && state.status.models.find((x) => x.base === first.id);
}

function resetMoe() {
  const p = [...state.panels.values()].find((x) => x.meta.type === "moe");
  if (!p) return;
  p.el.querySelectorAll(".gbar").forEach((b) => { b.classList.remove("routed"); $("i", b).style.width = "0"; $(".gp", b).innerHTML = "&ndash;"; });
  $(".gate-bars", p.el).classList.remove("bypassed");
  $(".route-text", p.el).innerHTML = "&ndash;";
  $(".votes", p.el).hidden = true;
  $(".timing", p.el).textContent = "";
}

function updateMoe(res) {
  const p = [...state.panels.values()].find((x) => x.meta.type === "moe");
  if (!p) return;
  const g = res.gate, r = res.results.find((x) => x.id === p.id), manual = g.manual;
  const route = $(".route-text", p.el);
  const kind = g.kind || "a", votes = $(".votes", p.el);
  $(".gate-name", p.el).textContent = kind === "b" ? "Gate B · CLIP semantic gate" : "Gate A · MobileNetV3 gate";
  $(".gate-bars", p.el).title = kind === "b" ? "Blend of the linear probe and the zero-shot prompts" : "Softmax of the MobileNetV3 gate";
  votes.hidden = true;
  $(".gate-bars", p.el).classList.toggle("bypassed", !!manual);       // probabilities stay visible but greyed: they were not used
  if (g.probs) {
    g.classes.forEach((c, i) => {
      const bar = p.el.querySelector(`.gbar[data-c="${CSS.escape(c)}"]`);
      if (!bar) return;
      bar.classList.toggle("routed", g.routed.includes(c));
      $("i", bar).style.width = (g.probs[i] * 100).toFixed(1) + "%";
      $(".gp", bar).textContent = (g.probs[i] * 100).toFixed(1) + "%";
    });
  }
  if (manual) {
    const alone = g.gate_choice && g.probs ? `${g.gate_choice} ${(Math.max(...g.probs) * 100).toFixed(0)}%` : "unavailable";
    route.innerHTML = `skipped · manual choice: <b>${esc(manual)} expert</b> <span class="muted">(the gate alone would choose ${esc(alone)})</span>`;
  } else if (!g.probs) {
    route.textContent = "unavailable";
    return;
  } else if (g.top2 || g.uncertain) {
    const top = Math.max(...g.probs);
    const why = kind === "b"
      ? [g.votes_disagree && "probe and zero-shot disagree", g.low_confidence && `blend ${pct(top)}% &lt; ${pct(g.threshold)}%`].filter(Boolean).join(" and ")
      : `max ${pct(top)}% &lt; ${pct(g.threshold)}%`;
    route.innerHTML = g.top2
      ? `unsure (${why}) &rarr; <b>top-2: ${g.routed.map(esc).join(" + ")}</b>, boxes merged with NMS`
      : `unsure (${why}), routed to <b>${esc(g.routed[0])} expert</b> (top-2 disabled)`;
  } else {
    route.innerHTML = `routed to <b>${esc(g.routed[0])} expert</b>`;
  }
  if (kind === "b" && g.probe && g.zeroshot && !manual) {         // the two votes the blend is made of
    const top = (v) => { const i = v.indexOf(Math.max(...v)); return `${g.classes[i]} ${pct(v[i])}%`; };
    votes.textContent = `votes: probe ${top(g.probe)} · zero-shot ${top(g.zeroshot)}`;
    votes.hidden = false;
  }
  const t = r && r.moe;
  $(".timing", p.el).textContent = t
    ? `${manual ? "gate skipped" : `gate ${t.gate_ms.toFixed(0)} ms`} + ${Object.entries(t.expert_ms).map(([k, v]) => `${k} expert ${v.toFixed(0)} ms`).join(" + ")}`
    : "";
}

function setMsg(p, text, kind) {
  p.msg.textContent = text;
  p.msg.className = "msg" + (kind ? " " + kind : "");
  p.msg.style.display = text ? "flex" : "none";
}

/* ------------------------------------------------------ comparison table */
/* One structure feeds both the on-page table and the exported PNG. */
function buildCompare() {
  const res = state.result, status = state.status;
  if (!res) return null;
  const vis = visibleResults();
  const ablOn = state.showAblation && !!state.ablation;
  const metaOf = (id) => state.panels.get(id).meta;
  const models = vis.map((r) => {
    const m = metaOf(r.id), base = m.base && state.panels.get(m.base);
    return {
      id: r.id, name: r.name, synthetic: r.synthetic, status: r.status,
      accent: state.panels.get(r.id).el.style.getPropertyValue("--accent") || "#58a6ff",
      family: base ? base.meta.name : (isSahi(m) ? m.name.replace(/\s*\+\s*SAHI$/, "") : m.name),                    // "Baseline" over [standard | + SAHI]
      sub: isSahi(m) ? "+ SAHI" : "standard",
    };
  });
  const grouped = models.some((m) => m.sub === "+ SAHI");
  const groups = [];                                              // header cells spanning a family's columns
  models.forEach((m) => { const g = groups[groups.length - 1]; if (g && g.name === m.family && grouped) g.span++; else groups.push({ name: m.family, span: 1 }); });
  const bench = (id) => (status.models.find((m) => m.id === id) || {}).benchmark || {};

  const row = (label, vals, better, fmt, tip) => {
    const nums = vals.filter((v) => typeof v === "number");
    const best = new Set();
    if (better && nums.length >= 2 && Math.max(...nums) - Math.min(...nums) > 1e-9) {   // no "winner" when all tie
      const target = better === "low" ? Math.min(...nums) : Math.max(...nums);
      vals.forEach((v, i) => { if (typeof v === "number" && Math.abs(v - target) < 1e-9) best.add(i); });
    }
    return { label, tip: tip || "", cells: vals.map((v, i) => ({ text: typeof v === "number" ? fmt(v) : "–", best: best.has(i), na: typeof v !== "number" })) };
  };

  const sections = [];
  const gt = res.gt;
  if (gt) {
    const st = vis.map((r) => statsFor(r, state.conf));
    const mt = vis.map((r) => r.metrics || {});
    const pick = (arr, k) => arr.map((x) => (x ? x[k] : null));
    sections.push({
      title: `This image · ${gt.n} ${gt.n === 1 ? "person" : "people"} in the ground truth`,
      rows: [
        row("mAP@50", pick(mt, "ap50"), "high", f3, "Average precision at IoU 0.5 over all confidence levels (does not depend on the slider)"),
        row("mAP@50:95", pick(mt, "ap5095"), "high", f3, "Average of the AP at IoU 0.50, 0.55 … 0.95 (does not depend on the slider)"),
        row(`Precision (conf ≥ ${state.conf.toFixed(2)})`, pick(st, "precision"), "high", f3, "TP / (TP + FP)"),
        row("Recall", pick(st, "recall"), "high", f3, "TP / people in the ground truth"),
        row("F1", pick(st, "f1"), "high", f3, "2·TP / (2·TP + FP + FN)"),
        row("Correct detections (TP)", pick(st, "tp"), "high", fInt, "Detections that overlap a labelled person with IoU ≥ 0.5"),
        row("False alarms (FP)", pick(st, "fp"), null, fInt, "Detections that do not count as correct (not highlighted: a model that finds nothing has none)"),
        row("↳ nothing there", pick(st, "bg"), null, fInt, "Box overlaps no labelled person (IoU < 0.1): a genuinely wrong detection"),
        row("↳ near a person", pick(st, "near"), null, fInt, "Box overlaps a labelled person but not enough (IoU < 0.5, right place / box off) or duplicates one already found. A box off by too much also counts as one missed person."),
        row("Missed people (FN)", pick(st, "fn"), null, fInt, "Labelled people no detection found"),
      ],
    });
  } else {
    const meanConf = (r) => {
      if (failed(r)) return null;
      const d = r.detections.filter((x) => x.score >= state.conf);
      return d.length ? d.reduce((a, x) => a + x.score, 0) / d.length : null;
    };
    sections.push({
      title: "This image · no ground-truth labels, so detections only",
      rows: [
        row(`Persons detected (conf ≥ ${state.conf.toFixed(2)})`, vis.map((r) => (failed(r) ? null : r.detections.filter((x) => x.score >= state.conf).length)), null, fInt,
          "Boxes with a score at or above the confidence slider. More is not better: without labels there is no way to tell correct detections from false alarms."),
        row("Mean confidence of those", vis.map(meanConf), null, f3, "Average score of the detections counted above"),
        row("Inference time (ms)", vis.map((r) => (failed(r) || r.ms == null ? null : Math.round(r.ms))), null, fInt, "Server time for this model on this image"),
      ],
    });
  }
  const terr = res.gate && res.gate.predicted;
  const dom = (t) => status.domains[t];
  const rep = (key, t) => vis.map((r) => { const b = bench(r.id)[key]; return b ? b[t] : null; });
  const repRows = [];
  if (terr && dom(terr)) {
    repRows.push(row(`mAP@50 · ${dom(terr)} test set`, rep("map50", terr), "high", f3, `Full ${dom(terr)} test set, from the report`));
    repRows.push(row(`mAP@50:95 · ${dom(terr)} test set`, rep("map5095", terr), "high", f3));
  }
  if (ablOn && terr !== "vegetation" && dom("vegetation")) {
    repRows.push(row(`mAP@50 · ${dom("vegetation")} test set`, rep("map50", "vegetation"), "high", f3, "Baseline + SAHI was only evaluated on Heridal"));
    repRows.push(row(`mAP@50:95 · ${dom("vegetation")} test set`, rep("map5095", "vegetation"), "high", f3));
  }
  repRows.push(row("mAP@50 · mean of the 3 test sets", rep("map50", "mean"), "high", f3));
  repRows.push(row("mAP@50:95 · mean of the 3 test sets", rep("map5095", "mean"), "high", f3));
  sections.push({ title: "Reported on the full test sets (from the report)", rows: repRows });

  const notes = [];
  if (gt) {
    notes.push(`Per-image mAP uses every detection down to confidence ${res.detect_floor} (COCO-style AP). With only a few people it moves in big steps, so read it together with TP / FP / FN.`);
    const anyNear = vis.some((r) => { const st = statsFor(r, state.conf); return st && st.near > 0; });
    if (anyNear) notes.push("“Near a person” = orange boxes: they overlap a labelled person by less than half (IoU < 0.5) or duplicate one already found. For people only a few pixels wide, a few pixels of offset between the predicted and the labelled box is enough, and the person then counts as both a false alarm and a miss. Zoom in to compare the two boxes.");
    notes.push(`Precision, recall, F1, TP, FP and FN follow the confidence slider (≥ ${state.conf.toFixed(2)}). A detection is correct when it overlaps a labelled person with IoU ≥ 0.5.`);
  }
  if (!gt) notes.push(`No ground-truth labels for this image: the table shows what each model detected, not how correct it is. Detections follow the confidence slider (≥ ${state.conf.toFixed(2)}).`);
  notes.push((gt ? "Per-image numbers are not comparable with the full-test-set numbers from the report."
                  : "The reported rows are full-test-set numbers from the report, not results for this image.") +
    (terr && dom(terr) ? ` “${dom(terr)} test set” is the terrain the gate predicted for this image (${terr}).` : ""));
  if (status.reported_note) notes.push(status.reported_note);
  if (ablOn) {
    const sh = status.sahi;
    const merge = sh.postprocess === "greedynmm" ? `greedy NMM (${sh.match_metric.toUpperCase()} ≥ ${sh.match_threshold})` : `NMS (${sh.match_metric.toUpperCase()} ≥ ${sh.match_threshold})`;
    notes.push(`SAHI: ${sh.slice_size}×${sh.slice_size} tiles, ${Math.round(sh.overlap * 100)}% overlap${sh.standard_pred ? ", plus one whole-image pass" : ""}; each pass keeps boxes with NMS IoU ${sh.tile_nms_iou} (up to ${sh.tile_max_det}); all passes merged with ${merge}. Settings mirror the team repo's baselines/sahi run.`);
    (status.ablation_note || "").split(/\n+/).filter(Boolean).forEach((t) => notes.push(t));   // one bullet per paragraph
  }
  const manualRoute = vis.find((r) => r.moe && r.moe.manual);
  const viaB = !manualRoute && vis.some((r) => r.moe && r.moe.gate === "b");
  if (viaB) notes.push(`Mixture of Experts${ablOn ? " (and + SAHI)" : ""} was routed by Gate B, the CLIP semantic gate (frozen CLIP features, a trained probe blended with zero-shot text prompts). It adds the runner-up expert when the two votes disagree or the blend is below τ; Gate A, the report's MobileNetV3 gate, is the default.`);
  if (manualRoute) notes.push(`Mixture of Experts${ablOn ? " (and + SAHI)" : ""} was routed manually to the ${manualRoute.moe.manual} expert: the gate was skipped, so those columns show that expert whatever the image is.`);
  if (ablOn && vis.some((r) => r.moe && r.moe.expert_set === "tile")) {
    const { plainT, sahiT, tt } = moeSahiModes(), list = (a) => a.join(" and ");
    const parts = [];
    if (plainT.length) parts.push(`${list(plainT)}: plain, one pass over the whole image with the same checkpoint${plainT.length > 1 ? "s" : ""} as the MoE panel`);
    if (sahiT.length) parts.push(`${list(sahiT)}: on tiles with SAHI` + (sahiT.some((c) => tt.includes(c)) ? ", using the tile-trained model" : ""));
    let txt = `Mixture of Experts + SAHI runs the routed expert like this: ${parts.join("; ")}.`;
    if (plainT.length) txt += ` For an image routed to ${plainT.join(" or ")} the two MoE panels therefore give the same boxes (no tiles).`;
    if (tt.length) txt += ` Routed to ${list(tt)} they also differ in training, so a gain or loss there cannot be credited to SAHI alone.` +
      (tt.includes("vegetation") && sahiT.includes("vegetation") ? " (On a vegetation image MoE + SAHI runs exactly the tile-trained baseline: compare it with Baseline + SAHI to see the effect of the training.)" : "");
    notes.push(txt);
  }
  if (ablOn && vis.some((r) => r.sahi && !Object.keys(bench(r.id)).length))
    notes.push("SAHI columns without reported numbers (the multi-domain models) are new exploratory runs: the team's SAHI study did not cover them.");
  if (vis.some((r) => r.synthetic)) notes.push("SYNTHETIC columns use generated boxes (checkpoint missing): their per-image numbers are not model results.");
  return { models, groups, grouped, sections, notes };
}

function renderCompare() {
  const cmp = buildCompare();
  const sec = $("#compare");
  if (!cmp) { sec.hidden = true; return; }
  sec.hidden = false;
  const n = cmp.models.length;
  const syn = (m) => (m.synthetic ? '<span class="syn">SYNTHETIC</span>' : "");
  const head = cmp.grouped
    ? `<thead><tr class="fam"><th></th>${cmp.groups.map((g) => `<th colspan="${g.span}">${esc(g.name)}</th>`).join("")}</tr>` +
      `<tr class="sub"><th></th>${cmp.models.map((m) => `<th style="--accent:${esc(m.accent)}">${esc(m.sub)}${syn(m)}</th>`).join("")}</tr></thead>`
    : `<thead><tr><th></th>${cmp.models.map((m) => `<th style="--accent:${esc(m.accent)}">${esc(m.name)}${syn(m)}</th>`).join("")}</tr></thead>`;
  const body = cmp.sections.map((s) => {
    if (s.notice) return `<tr class="notice"><td colspan="${n + 1}">${esc(s.notice)}</td></tr>`;
    return `<tr class="sec"><th colspan="${n + 1}">${esc(s.title)}</th></tr>` + s.rows.map((r) =>
      `<tr><th scope="row" title="${esc(r.tip)}">${esc(r.label)}</th>${r.cells.map((c) =>
        `<td class="${c.best ? "best" : ""} ${c.na ? "na" : ""}">${esc(c.text)}</td>`).join("")}</tr>`).join("");
  }).join("");
  $("#cmp").innerHTML = head + `<tbody>${body}</tbody>`;
  $("#cmp-notes").innerHTML = cmp.notes.map((t) => `<li>${esc(t)}</li>`).join("");
}

/* ----------------------------------------------------------------- render */
function requestRender() {
  if (state.raf) return;
  state.raf = requestAnimationFrame(() => { state.raf = 0; renderAll(); });
}

function renderAll() {
  for (const p of state.panels.values()) {
    if (p.w < 2 || p.h < 2) continue;                       // hidden (e.g. SAHI section off)
    const ctx = p.ctx;
    ctx.setTransform(p.dpr, 0, 0, p.dpr, 0, 0);
    drawScene(ctx, p.w, p.h, p.id, { u: 1 });
    const z = state.view.z;
    p.zoomTag.hidden = !(state.img && z > 1.01);
    if (!p.zoomTag.hidden) p.zoomTag.textContent = "×" + z.toFixed(z < 10 ? 1 : 0);
  }
}

/* outline with a dark halo so boxes read on water, forest and roofs alike; tiny ones get a ring */
function strokeBox(ctx, x1, y1, x2, y2, color, u) {
  ctx.strokeStyle = "rgba(0,0,0,.75)"; ctx.lineWidth = 4 * u; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  ctx.strokeStyle = color;             ctx.lineWidth = 2 * u; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  if (Math.max(x2 - x1, y2 - y1) < 14 * u) {       // people can be a few px wide: add a ring so they are findable
    const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
    ctx.beginPath(); ctx.arc(cx, cy, 11 * u, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(0,0,0,.6)"; ctx.lineWidth = 3.5 * u; ctx.stroke();
    ctx.strokeStyle = color; ctx.lineWidth = 1.5 * u; ctx.stroke();
  }
}

/* Draws one panel (image + boxes) into ctx within a W x H box.
   `u` scales line widths / fonts (1 on screen; larger when exporting). */
function drawScene(ctx, W, H, id, { u }) {
  ctx.fillStyle = "#0a0d12";
  ctx.fillRect(0, 0, W, H);
  const img = state.img;
  if (!img) return;

  const { s, ox, oy } = geom(W, H);
  const sx0 = Math.max(0, -ox / s), sy0 = Math.max(0, -oy / s);
  const sx1 = Math.min(img.w, (W - ox) / s), sy1 = Math.min(img.h, (H - oy) / s);
  if (sx1 > sx0 && sy1 > sy0) {
    const useProxy = img.proxy && s <= img.proxyScale;
    const src = useProxy ? img.proxy : img.el;
    const kx = useProxy ? img.proxy.width / img.w : 1, ky = useProxy ? img.proxy.height / img.h : 1;
    ctx.imageSmoothingEnabled = s < 3;               // show real pixels when zoomed right in
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(src, sx0 * kx, sy0 * ky, (sx1 - sx0) * kx, (sy1 - sy0) * ky,
      ox + sx0 * s, oy + sy0 * s, (sx1 - sx0) * s, (sy1 - sy0) * s);
  }

  const res = allResults().find((r) => r.id === id);
  if (!res || failed(res)) return;
  const fx = img.w / state.result.image.width, fy = img.h / state.result.image.height;
  const gt = state.result.gt;
  const useGT = !!(gt && state.showGT);
  const shown = res.detections.filter((d) => d.score >= state.conf);

  ctx.lineJoin = "round";
  ctx.textBaseline = "alphabetic";

  if (state.showTiles && res.sahi) {                 // the grid SAHI cuts the image into
    ctx.lineWidth = Math.max(1, u); ctx.strokeStyle = "rgba(255,255,255,.4)";   // white, so it is not mistaken for a (blue) detection
    for (const t of res.sahi.tiles) {
      const x1 = ox + t[0] * fx * s, y1 = oy + t[1] * fy * s, x2 = ox + t[2] * fx * s, y2 = oy + t[3] * fy * s;
      if (x2 < 0 || y2 < 0 || x1 > W || y1 > H) continue;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    }
  }

  if (useGT) {                                       // people this model missed: dashed yellow
    const hit = new Set(shown.filter((d) => d.gt >= 0).map((d) => d.gt));
    ctx.setLineDash([6 * u, 4 * u]);
    gt.boxes.forEach((b, i) => {
      if (hit.has(i)) return;
      const x1 = ox + b[0] * fx * s, y1 = oy + b[1] * fy * s, x2 = ox + b[2] * fx * s, y2 = oy + b[3] * fy * s;
      if (x2 < 0 || y2 < 0 || x1 > W || y1 > H) return;
      strokeBox(ctx, x1, y1, x2, y2, COL.miss, u);
    });
    ctx.setLineDash([]);
  }

  ctx.font = `600 ${11 * u}px system-ui, sans-serif`;
  for (const d of shown) {
    const x1 = ox + d.box[0] * fx * s, y1 = oy + d.box[1] * fy * s;
    const x2 = ox + d.box[2] * fx * s, y2 = oy + d.box[3] * fy * s;
    if (x2 < 0 || y2 < 0 || x1 > W || y1 > H) continue;
    strokeBox(ctx, x1, y1, x2, y2, useGT ? (d.gt >= 0 ? COL.ok : (d.fp === "loc" || d.fp === "dup") ? COL.near : COL.bad) : COL.plain, u);
    if (state.showScores) {
      const label = d.score.toFixed(2);
      const ty = y1 - 14 * u < 0 ? y2 + 12 * u : y1 - 4 * u;
      ctx.lineWidth = 3 * u; ctx.strokeStyle = "rgba(0,0,0,.85)"; ctx.strokeText(label, x1, ty);
      ctx.fillStyle = "#fff"; ctx.fillText(label, x1, ty);
    }
  }
}

/* ----------------------------------------------------------------- export */
function wrapText(ctx, text, maxW) {
  const words = text.split(/\s+/), lines = [];
  let cur = "";
  for (const w of words) {
    const t = cur ? cur + " " + w : w;
    if (cur && ctx.measureText(t).width > maxW) { lines.push(cur); cur = w; } else cur = t;
  }
  if (cur) lines.push(cur);
  return lines;
}

/* Draws (or only measures, when draw=false) the comparison table; returns its height. */
function drawTable(ctx, cmp, x, y, width, draw) {
  const n = cmp.models.length;
  const labelW = Math.min(440, width * 0.3), colW = (width - labelW) / n;
  let cy = y;

  if (draw) { ctx.fillStyle = "#e6edf3"; ctx.font = font(700, 30); ctx.textAlign = "left"; ctx.fillText("Comparison", x, cy + 30); }
  cy += 52;

  if (cmp.grouped) {                                 // model family over [standard | + SAHI]
    if (draw) {
      ctx.textAlign = "center"; let col = 0;
      for (const g of cmp.groups) {
        ctx.font = font(700, 20); ctx.fillStyle = "#e6edf3";
        ctx.fillText(g.name, x + labelW + colW * (col + g.span / 2), cy + 22, colW * g.span - 12);
        col += g.span;
      }
      ctx.font = font(500, 17);
      cmp.models.forEach((m, i) => {
        const cx = x + labelW + colW * (i + 0.5);
        ctx.fillStyle = "#c9d3df"; ctx.fillText(m.sub + (m.synthetic ? " (synth.)" : ""), cx, cy + 50, colW - 10);
        ctx.fillStyle = m.accent; ctx.fillRect(x + labelW + colW * i + 6, cy + 60, colW - 12, 4);
      });
    }
    cy += 78;
  } else {
    if (draw) {
      ctx.font = font(700, 21); ctx.textAlign = "center";
      cmp.models.forEach((m, i) => {
        const cx = x + labelW + colW * (i + 0.5);
        ctx.fillStyle = "#e6edf3"; ctx.fillText(m.name + (m.synthetic ? " (synthetic)" : ""), cx, cy + 22, colW - 12);
        ctx.fillStyle = m.accent; ctx.fillRect(x + labelW + colW * i + 6, cy + 34, colW - 12, 4);
      });
    }
    cy += 50;
  }

  for (const s of cmp.sections) {
    if (s.notice) {
      ctx.font = font(400, 18);
      const lines = wrapText(ctx, s.notice, width);
      if (draw) { ctx.fillStyle = "#8b98a8"; ctx.textAlign = "left"; lines.forEach((l, k) => ctx.fillText(l, x, cy + 22 + k * 26)); }
      cy += lines.length * 26 + 14;
      continue;
    }
    if (draw) { ctx.fillStyle = "#e6edf3"; ctx.font = font(700, 17); ctx.textAlign = "left"; ctx.fillText(s.title.toUpperCase(), x, cy + 28); }
    cy += 44;
    for (const r of s.rows) {
      if (draw) {
        ctx.fillStyle = "#2a3340"; ctx.fillRect(x, cy, width, 1);
        ctx.fillStyle = "#8b98a8"; ctx.font = font(400, 19); ctx.textAlign = "left"; ctx.fillText(r.label, x + 8, cy + 26, labelW - 16);
        r.cells.forEach((c, i) => {
          const cx0 = x + labelW + colW * i;
          if (c.best) { ctx.fillStyle = "rgba(88,166,255,.18)"; ctx.fillRect(cx0 + 4, cy + 3, colW - 8, 34); }
          ctx.fillStyle = c.na ? "#5d6b7c" : (c.best ? "#ffffff" : "#c9d3df");
          ctx.font = font(c.best ? 700 : 500, 21); ctx.textAlign = "center";
          ctx.fillText(c.text, cx0 + colW / 2, cy + 27);
        });
      }
      cy += 40;
    }
  }

  ctx.font = font(400, 16);
  cy += 6;
  for (const t of cmp.notes) {
    const lines = wrapText(ctx, t, width - 20);
    if (draw) { ctx.fillStyle = "#8b98a8"; ctx.textAlign = "left"; ctx.fillText("•", x + 2, cy + 18); lines.forEach((l, k) => ctx.fillText(l, x + 20, cy + 18 + k * 22)); }
    cy += lines.length * 22 + 6;
  }
  return cy - y;
}

function exportPNG() {
  if (!state.img || !state.result) return;
  const res = state.result, status = state.status;
  const first = state.panels.values().next().value;
  const cellW = 1000, cellH = Math.round(cellW * first.h / first.w), u = cellW / first.w;
  const vis = visibleResults();
  const pad = 28, headH = 84, footH = 104, cols = 2, rows = Math.ceil(vis.length / cols);
  const topH = 138;
  const W = pad + cols * (cellW + pad);

  const cmp = buildCompare();
  const scratch = document.createElement("canvas").getContext("2d");
  const tableH = cmp ? drawTable(scratch, cmp, 0, 0, W - 2 * pad, false) : 0;
  const H = topH + rows * (headH + cellH + footH + pad) + (tableH ? tableH + 30 : 0) + 10;

  const cv = document.createElement("canvas");
  cv.width = W; cv.height = H;
  const ctx = cv.getContext("2d");
  const fit = (text, maxW) => {            // ellipsize to a width
    if (ctx.measureText(text).width <= maxW) return text;
    while (text.length > 1 && ctx.measureText(text + "…").width > maxW) text = text.slice(0, -1);
    return text + "…";
  };

  ctx.fillStyle = "#0d1117"; ctx.fillRect(0, 0, W, H);

  // title block
  ctx.fillStyle = "#e6edf3"; ctx.font = font(700, 34); ctx.textBaseline = "alphabetic"; ctx.textAlign = "left";
  ctx.fillText("Human detection in cross-environments", pad, 52);
  ctx.fillStyle = "#8b98a8"; ctx.font = font(400, 20);
  const z = state.view.z;
  const gtTxt = res.gt ? ` · ground truth: ${res.gt.n} ${res.gt.n === 1 ? "person" : "people"}` : "";
  ctx.fillText(fit(`${res.image.name} · ${res.image.width}×${res.image.height} px · confidence ≥ ${state.conf.toFixed(2)}${gtTxt}${z > 1.01 ? ` · zoom ×${z.toFixed(1)}` : ""}`, W - 2 * pad), pad, 84);
  if (vis.some((r) => r.synthetic)) {
    ctx.fillStyle = "#ffd36a"; ctx.font = font(700, 20);
    ctx.fillText("SYNTHETIC OUTPUT - missing checkpoints; boxes are generated, not model predictions", pad, 110);
  }

  vis.forEach((r, i) => {
    const m = state.panels.get(r.id).meta;
    const x = pad + (i % cols) * (cellW + pad);
    const y = topH + Math.floor(i / cols) * (headH + cellH + footH + pad);
    const accent = state.panels.get(m.id).el.style.getPropertyValue("--accent") || "#58a6ff";

    ctx.fillStyle = "#151b23"; ctx.fillRect(x, y, cellW, headH + cellH + footH);
    ctx.fillStyle = accent; ctx.fillRect(x, y, cellW, 6);

    ctx.fillStyle = "#e6edf3"; ctx.font = font(700, 28);
    ctx.fillText(fit(m.name, cellW - 200), x + 16, y + 40);
    if (r && r.synthetic) {
      ctx.font = font(700, 16); const t = "SYNTHETIC"; const tw = ctx.measureText(t).width + 20;
      ctx.fillStyle = "#3b2a00"; ctx.fillRect(x + cellW - tw - 14, y + 18, tw, 28);
      ctx.fillStyle = "#ffd36a"; ctx.fillText(t, x + cellW - tw - 4, y + 38);
    }
    ctx.fillStyle = "#8b98a8"; ctx.font = font(400, 18);
    ctx.fillText(fit(m.subtitle, cellW - 32), x + 16, y + 68);

    ctx.save();
    ctx.translate(x, y + headH);
    ctx.beginPath(); ctx.rect(0, 0, cellW, cellH); ctx.clip();
    drawScene(ctx, cellW, cellH, m.id, { u });
    ctx.restore();

    const fy = y + headH + cellH;
    ctx.fillStyle = "#e6edf3"; ctx.font = font(700, 24);
    if (r && !failed(r)) {
      const n = r.detections.filter((d) => d.score >= state.conf).length;
      const label = `${n} ${n === 1 ? "person" : "persons"}`;
      ctx.fillText(label, x + 16, fy + 34);
      const cw = ctx.measureText(label).width;
      ctx.fillStyle = "#8b98a8"; ctx.font = font(400, 20);
      ctx.fillText(`${Math.round(r.ms)} ms`, x + 16 + cw + 16, fy + 34);
      const st = statsFor(r, state.conf);
      if (st) {
        ctx.fillStyle = "#c9d3df"; ctx.font = font(500, 19);
        ctx.fillText(`TP ${st.tp} · FP ${st.fp}${st.near ? ` (${st.near} near a person)` : ""} · FN ${st.fn}` + (st.f1 != null ? ` · F1 ${st.f1.toFixed(2)}` : ""), x + 16, fy + 64);
      }
    } else {
      ctx.fillStyle = "#ff9a94"; ctx.fillText("error", x + 16, fy + 34);
    }
    if (r && r.moe) {                                  // who chose the expert(s): the gate, or the user
      const g = res.gate, mo = r.moe;
      let line = null;
      if (mo.manual) line = `Routing: manual → ${mo.manual} expert (gate skipped)` + (mo.experts ? ` · ${mo.experts.map((e) => e.file).join(", ")}` : "");
      else if (m.type === "moe" && g.probs) line = `${gateName(g.kind)}: ${g.classes.map((c, k) => `${c} ${(g.probs[k] * 100).toFixed(0)}%`).join(" · ")}  →  ${g.top2 ? "top-2: " + g.routed.join(" + ") : g.routed[0] + " expert"}`;
      else if (mo.experts) line = `${gateName(mo.gate)} → ${mo.routed.join(" + ")} · ${mo.experts.map((e) => e.file).join(", ")}`;
      if (line) { ctx.fillStyle = "#e6edf3"; ctx.font = font(600, 17); ctx.fillText(fit(line, cellW - 32), x + 16, fy + 92); }
    }
  });

  if (cmp) drawTable(ctx, cmp, pad, topH + rows * (headH + cellH + footH + pad) + 6, W - 2 * pad, true);

  cv.toBlob((blob) => {
    if (!blob) { showToast("Export failed (image too large for this browser)."); return; }
    const a = document.createElement("a");
    const base = res.image.name.replace(/\.[^.]+$/, "").replace(/[^\w.-]+/g, "_");
    a.href = URL.createObjectURL(blob);
    a.download = `comparison_${base}_conf${state.conf.toFixed(2)}.png`;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }, "image/png");
}

/* ------------------------------------------------------------------ toast */
function showToast(msg) { const t = $("#toast"); t.textContent = msg; t.hidden = false; }
function hideToast() { $("#toast").hidden = true; }

init();
