// "Drawing memory" page: a recurrent network (simple RNN or LSTM) learns the gestures of an
// archive of drawings – after Sougwen Chung's D.O.U.G._2 "MEMORY" (2017).

import { $, api, h, setRichText, fmt, denorm, nextFrame } from "../common.js";
import { Cancelled } from "../animator.js";
import { DrawView, INK } from "./view.js";
import { DrawAnimator } from "./animator.js";

const state = {
  limits: null,
  archives: [],
  selected: new Set(["loops"]),
  built: false,
  meta: null,
  history: [],
  training: false,
  busy: false,
  paper: [], // strokes on the paper in drawing order: {who: "human" | "robot", pts: [[x, y]]}
  drawingStroke: null,
  answering: false,
  lastSketch: 0,
};

let nextResolver = null;
const ui = {
  setPhase(name, finished = false) {
    const order = ["input", "forward", "loss", "backward", "update"];
    const idx = order.indexOf(name);
    document.querySelectorAll(".phases span").forEach((el, i) => {
      el.classList.toggle("on", i === idx);
      el.classList.toggle("done", finished || (idx >= 0 && i < idx));
    });
  },
  explain: (html) => setRichText($("explain"), html),
  speed: () => Number($("speed").value),
  pauseEnabled: () => $("pause-phases").checked,
  waitNext() {
    $("next-phase").classList.remove("hidden");
    return new Promise((resolve) => {
      nextResolver = () => {
        $("next-phase").classList.add("hidden");
        nextResolver = null;
        resolve();
      };
    });
  },
};

const view = new DrawView($("net"));
const anim = new DrawAnimator(view, ui);

const temperature = () => Number($("temperature").value);
const lrValue = () => Math.pow(10, Number($("lr").value));
const strokesOf = (who) => state.paper.filter((s) => !who || s.who === who).map((s) => s.pts);

// ------------------------------------------------------------------ small canvases
function setupCanvas(canvas, height) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 260;
  canvas.style.height = `${height}px`;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h: height };
}

function drawStrokes(canvas, strokes, color = INK.human, size = null) {
  const s = size || canvas.clientWidth || 60;
  const { ctx } = setupCanvas(canvas, s);
  ctx.fillStyle = INK.paper;
  ctx.fillRect(0, 0, s, s);
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(1, s / 90);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (const st of strokes) {
    if (!st.length) continue;
    ctx.beginPath();
    ctx.moveTo(st[0][0] * s, st[0][1] * s);
    for (const p of st.slice(1)) ctx.lineTo(p[0] * s, p[1] * s);
    ctx.stroke();
  }
}

/** split a generated sequence (anchor + points with lift flags) into strokes */
function toStrokes(anchor, pos, lifted) {
  const out = [];
  let cur = [anchor];
  pos.forEach((p, i) => {
    if (lifted[i]) {
      if (cur.length > 1) out.push(cur);
      cur = [p];
    } else cur.push(p);
  });
  if (cur.length > 1) out.push(cur);
  return out;
}

function drawChart() {
  const canvas = $("chart");
  const { ctx, w, h: H } = setupCanvas(canvas, 150);
  ctx.clearRect(0, 0, w, H);
  const hist = state.history.filter((r) => Number.isFinite(r.loss) || Number.isFinite(r.val_loss));
  const pad = { l: 34, r: 8, t: 8, b: 18 };
  ctx.font = "10px ui-sans-serif";
  if (hist.length < 2) {
    ctx.fillStyle = "#8b97a8";
    ctx.fillText("the loss curve appears once training starts", pad.l, H / 2);
    return;
  }
  // the first records (random network) are far above the rest: keep the scale on the interesting part
  const recent = hist.slice(Math.floor(hist.length * 0.1));
  const vals = recent.flatMap((r) => [r.loss, r.val_loss]).filter(Number.isFinite);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (hi - lo < 0.2) hi = lo + 0.2;
  const x0 = hist[0].points, x1 = Math.max(hist.at(-1).points, x0 + 1);
  const X = (p) => pad.l + ((p - x0) / (x1 - x0)) * (w - pad.l - pad.r);
  const Y = (v) => pad.t + Math.max(-0.02, Math.min(1, 1 - (v - lo) / (hi - lo))) * (H - pad.t - pad.b);
  ctx.strokeStyle = "#2a3342";
  ctx.fillStyle = "#8b97a8";
  ctx.lineWidth = 1;
  for (let k = 0; k <= 4; k++) {
    const v = lo + ((hi - lo) * k) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.l, Y(v));
    ctx.lineTo(w - pad.r, Y(v));
    ctx.stroke();
    ctx.fillText(v.toFixed(1), 2, Y(v) + 3);
  }
  if (lo < 0 && hi > 0) {
    ctx.strokeStyle = "#556";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(pad.l, Y(0));
    ctx.lineTo(w - pad.r, Y(0));
    ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.fillText(`${x1.toLocaleString()} pen steps`, w - pad.r - 90, H - 4);
  for (const [key, color] of [["loss", "#ff6b6b"], ["val_loss", "#3ddc97"]]) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    let started = false;
    for (const r of hist) {
      if (!Number.isFinite(r[key])) continue;
      if (started) ctx.lineTo(X(r.points), Y(r[key]));
      else ctx.moveTo(X(r.points), Y(r[key]));
      started = true;
    }
    ctx.stroke();
  }
}

function drawWh() {
  const canvas = $("weights");
  const Wh = denorm(state.meta?.weights?.Wh);
  if (!Wh) return;
  const H = Wh.length, cols = Wh[0].length;
  const blocks = cols / H;
  const names = blocks === 4 ? ["write i", "keep f", "show o", "new g"] : ["new memory h(t)"];
  const w = canvas.clientWidth || 280;
  const cell = Math.max(1, Math.floor((w - (blocks - 1) * 4) / cols));
  const gw = cell * H;
  const height = Math.max(40, cell * H) + 16;
  const { ctx } = setupCanvas(canvas, height);
  ctx.clearRect(0, 0, w, height);
  const m = Math.max(...Wh.flat().map(Math.abs)) || 1;
  for (let b = 0; b < blocks; b++) {
    const ox = b * (gw + 4);
    for (let i = 0; i < H; i++) {
      for (let j = 0; j < H; j++) {
        const v = Wh[i][b * H + j] / m;
        const a = Math.min(1, Math.abs(v) * 1.6);
        ctx.fillStyle = v >= 0 ? `rgba(255,159,28,${a})` : `rgba(76,201,240,${a})`;
        ctx.fillRect(ox + j * cell, 14 + i * cell, cell, cell);
      }
    }
    ctx.fillStyle = "#8b97a8";
    ctx.font = "10px ui-sans-serif";
    ctx.fillText(names[b], ox, 10);
  }
}

// ------------------------------------------------------------------ panels
function updatePanels() {
  const m = state.meta;
  if (!m) return;
  const c = m.counters;
  $("st-step").textContent = c.step.toLocaleString();
  $("st-points").textContent = c.points.toLocaleString();
  $("st-params").textContent = m.n_params.toLocaleString();
  const last = state.history.at(-1) || {};
  $("st-loss").textContent = fmt(last.loss, 2);
  $("st-val").textContent = fmt(m.val_loss, 2);
  const names = m.config.archives.map((k) => state.archives.find((a) => a.key === k)?.name || k);
  $("st-archive").textContent = names.join(" + ");
  $("st-archive").title = `${c.train_drawings} drawings for training, ${c.val_drawings} kept aside`;
  drawChart();
  drawWh();
}

function absorb(res) {
  state.meta = { ...state.meta, ...res };
  if (res.history) state.history = res.history;
  if (res.history_tail) state.history.push(...res.history_tail);
}

async function refreshSketchbook() {
  if (!state.built) return;
  const box = $("sketchbook");
  const n = 4;
  if (box.children.length !== n) box.replaceChildren(...Array.from({ length: n }, () => h("canvas")));
  try {
    const results = await Promise.all(
      Array.from({ length: n }, () => api("/api/drawing/generate", { steps: 260, temperature: temperature() }))
    );
    results.forEach((res, i) => {
      drawStrokes(box.children[i], toStrokes(res.start, res.pos, res.lifted), INK.robot);
    });
    $("sketch-hint").textContent =
      `after ${state.meta.counters.points.toLocaleString()} pen steps of training · temperature ${temperature().toFixed(2)} · ` +
      `each starts at a random point on the paper`;
  } catch {
    /* ignore while rebuilding */
  }
}

// ------------------------------------------------------------------ archives
async function loadArchives() {
  const res = await api("/api/drawing/archives");
  state.archives = res.archives;
  const box = $("archives");
  box.replaceChildren(
    ...res.archives.map((a) => {
      const check = h("input", { type: "checkbox" });
      check.checked = state.selected.has(a.key);
      check.onchange = () => {
        if (check.checked) state.selected.add(a.key);
        else state.selected.delete(a.key);
        markDirty();
      };
      const thumbs = h("div", { class: "thumbs" });
      a.thumbs.forEach((t, i) => {
        const c = h("canvas", { title: "click: how surprised is the network by this drawing?" });
        c.onclick = () => inspect({ source: a.key, index: i }, `${a.name} · drawing #${i + 1}`);
        thumbs.append(c);
        requestAnimationFrame(() => drawStrokes(c, t, INK.human, 34));
      });
      if (a.key === "mine" && !a.count) thumbs.append(h("span", { class: "hint" }, "empty – draw on the paper and press 💾"));
      return h("div", { class: "archive" },
        h("label", { class: "check" }, check, h("b", {}, a.name), h("span", { class: "count" }, ` · ${a.count}`)),
        h("div", { class: "hint" }, a.about),
        thumbs);
    })
  );
}

// ------------------------------------------------------------------ build
function paramCount() {
  const H = Number($("hidden").value), M = Number($("mixtures").value);
  const G = $("cell").value === "lstm" ? 4 : 1;
  const out = 6 * M + 2;
  return G * H * (5 + H + 1) + H * out + out;
}

function updateArchHint() {
  const lstm = $("cell").value === "lstm";
  $("arch-hint").textContent =
    `≈ ${paramCount().toLocaleString()} weights · ` +
    (lstm ? "memory with gates (keep / write / show)" : "memory is overwritten at every step");
}

function markDirty() {
  $("build-btn").textContent = "Rebuild network with these settings";
  $("build-btn").style.boxShadow = "0 0 0 3px rgba(124,92,255,.4)";
  updateArchHint();
}

async function build() {
  stopTraining();
  anim.cancel();
  if (nextResolver) nextResolver();
  if (!state.selected.size) {
    ui.explain("⚠️ Choose at least one archive (left).");
    return;
  }
  try {
    await adopt(await api("/api/drawing/build", {
      cell: $("cell").value, hidden: Number($("hidden").value), mixtures: Number($("mixtures").value),
      archives: [...state.selected], lr: lrValue(), batch_size: Number($("batch").value), window: Number($("window").value),
    }), true);
  } catch (e) {
    ui.explain(`⚠️ ${e.message}`);
  }
}

async function adopt(res, fresh) {
  state.meta = null;
  absorb(res);
  state.built = true;
  $("build-btn").textContent = "Build new network (random weights)";
  $("build-btn").style.boxShadow = "";
  const c = res.config;
  view.cell = c.cell;
  view.H = c.hidden;
  view.reset();
  state.paper = [];
  updatePanels();
  ui.setPhase(null);
  const kind = c.cell === "lstm" ? "LSTM" : "simple RNN";
  if (fresh) {
    ui.explain(
      `A fresh <b>${kind}</b> with a memory of ${c.hidden} numbers and ${res.n_params.toLocaleString()} weights – all random. ` +
        `It has not seen a single drawing yet: its sketchbook (right) is scribble. ` +
        `Press <b>▶ Animate one training step</b> to watch it learn from one stretch of drawing in slow motion, ` +
        `or <b>⏵ Train continuously</b> for a minute. Or just draw on the paper – it will answer (badly, for now).`
    );
  } else {
    ui.explain(
      `Welcome back – this is the ${kind} you were training (${res.counters.points.toLocaleString()} pen steps read, ` +
        `validation loss ${fmt(res.val_loss, 2)}). Draw on the paper, or let it draw.`
    );
  }
  view.draw();
  refreshSketchbook();
}

// ------------------------------------------------------------------ actions
function setBusy() {
  $("anim-step").disabled = state.busy;
}

async function animateStep() {
  if (!state.built || state.busy) return;
  stopTraining();
  state.busy = true;
  setBusy();
  try {
    const res = await api("/api/drawing/step", {});
    absorb(res);
    updatePanels();
    state.paper = [];
    await anim.trainStep(res, state.meta);
  } catch (e) {
    if (!(e instanceof Cancelled)) ui.explain(`⚠️ ${e.message}`);
  } finally {
    state.busy = false;
    setBusy();
  }
}

async function trainLoop() {
  ui.setPhase(null);
  const c = state.meta.config;
  ui.explain(
    `<b>Training continuously</b>: each batch is ${c.batch_size} random stretches of ${c.window} pen steps from the archive. ` +
      `Watch the surprise (loss, right) fall, and the sketchbook turn from scribble into marks in the style of the archive. ` +
      `The green line measures drawings the network never trained on – if it stays close to the red one, the network ` +
      `has learned the <i>hand</i>, not memorised individual drawings.`
  );
  while (state.training) {
    try {
      const res = await api("/api/drawing/train", { steps: Number($("steps-per-frame").value) });
      absorb(res);
      if (!state.training) break;
      updatePanels();
      if (performance.now() - state.lastSketch > 3000) {
        state.lastSketch = performance.now();
        refreshSketchbook();
      }
    } catch (e) {
      ui.explain(`⚠️ ${e.message}`);
      stopTraining();
    }
    await nextFrame();
  }
  updatePanels();
  refreshSketchbook();
}

function startTraining() {
  if (!state.built) return;
  anim.cancel();
  if (nextResolver) nextResolver();
  state.training = true;
  state.busy = false;
  setBusy();
  $("train-toggle").textContent = "⏸ Stop training";
  $("train-toggle").classList.add("active");
  trainLoop();
}

function toggleTraining() {
  if (state.training) stopTraining();
  else startTraining();
}

function stopTraining() {
  if (state.training) {
    ui.explain(
      "Training paused. Press <b>🤖 Let it draw</b>, draw a stroke on the paper and see how it answers, " +
        "or click a small drawing on the left to see how surprised the network is by it."
    );
  }
  state.training = false;
  $("train-toggle").textContent = "⏵ Train continuously";
  $("train-toggle").classList.remove("active");
}

async function generate() {
  if (!state.built) return;
  stopTraining();
  try {
    const res = await api("/api/drawing/generate", { steps: Number($("gen-steps").value), temperature: temperature() });
    state.paper = [];
    view.reset();
    const lifts = res.lifted.filter(Boolean).length;
    await anim.generate(res, res.start, {
      caption: `drawn by the network · temperature ${res.temperature}`,
      explain:
        `<b>Drawing on its own.</b> The pen starts at a random point. At every step the network looks at its memory, ` +
        `forms its cloud of possible next moves (zoom, right), <b>rolls the dice</b>, moves the pen, and feeds that move ` +
        `back in as its next input – its own marks become its memory. ${res.pos.length} steps, ${lifts} pen lift${lifts === 1 ? "" : "s"}. ` +
        `Lower the temperature for safer, more repetitive marks; raise it for wilder ones.`,
    });
    state.paper = toStrokes(res.start, res.pos, res.lifted).map((pts) => ({ who: "robot", pts }));
  } catch (e) {
    if (!(e instanceof Cancelled)) ui.explain(`⚠️ ${e.message}`);
  }
}

async function answer() {
  // duet: the network reads everything on the paper (both hands, in order) and continues with one stroke
  if (!state.built || state.answering) return;
  const human = state.paper.filter((s) => s.who === "human");
  if (!human.length) return;
  state.answering = true;
  try {
    const prime = strokesOf();
    const anchor = human.at(-1).pts.at(-1);
    const res = await api("/api/drawing/generate", {
      prime, until_lift: true, steps: 220, temperature: temperature(),
    });
    syncPaper();
    await anim.generate(res, anchor, {
      duet: true,
      caption: "duet · graphite = you, blue = the network",
      explain:
        `<b>Duet.</b> The network first <i>read</i> everything on the paper, stroke by stroke and in the order it was drawn – ` +
        `so its memory now holds your gesture. Then it continued with one stroke of its own (it stops when it wants to lift ` +
        `the pen). Its answer is <b>conditioned on you</b>: draw something different and it will answer differently. ` +
        `This back-and-forth is the core of Chung's performances with D.O.U.G._2.`,
    });
    for (const pts of toStrokes(anchor, res.pos, res.lifted)) state.paper.push({ who: "robot", pts });
    syncPaper(true);
  } catch (e) {
    if (!(e instanceof Cancelled)) ui.explain(`⚠️ ${e.message}`);
  } finally {
    state.answering = false;
  }
}

async function inspect(body, caption) {
  if (!state.built) {
    ui.explain("Build a network first.");
    return;
  }
  stopTraining();
  try {
    const res = await api("/api/drawing/inspect", body);
    state.paper = [];
    const typical = state.meta.val_loss;
    await anim.inspect(res, caption, Number.isFinite(typical) ? [typical - 2, typical + 8] : null);
    const loss = res.trace.loss;
    ui.explain(
      `<b>Reading a whole drawing.</b> The network reads it pen step by pen step and guesses each next step. ` +
        `Green = as expected (or better than a typical drawing), red = much more surprising. Average surprise <b>${fmt(loss, 2)}</b> ` +
        `(drawings it never trained on score about ${fmt(state.meta.val_loss, 2)}). ` +
        `A network trained on one archive is typically much more surprised by drawings of another “hand” – ` +
        `it has learned a style. Hover the memory tape to step through time.`
    );
  } catch (e) {
    if (!(e instanceof Cancelled)) ui.explain(`⚠️ ${e.message}`);
  }
}

// ------------------------------------------------------------------ drawing on the paper
/** show the paper's strokes; `keepTrace` keeps the last animation's memory tape visible */
function syncPaper(keepTrace = false) {
  const v = view.v;
  if (!keepTrace && !["duet", "idle"].includes(v.mode)) {
    view.reset();
    view.set({ mode: "duet" });
  }
  const patch = { human: strokesOf("human"), robot: strokesOf("robot") };
  if (keepTrace) patch.pos = null;
  if (state.drawingStroke) patch.human = [...patch.human, state.drawingStroke];
  view.set(patch);
  if (!anim.running) view.draw();
}

function canvasXY(e) {
  const r = $("net").getBoundingClientRect();
  return [e.clientX - r.left, e.clientY - r.top];
}

function wireDrawing() {
  const c = $("net");
  c.addEventListener("pointerdown", (e) => {
    const [x, y] = canvasXY(e);
    if (!view.inPaper(x, y) || state.answering) return;
    $("tooltip").classList.add("hidden");
    stopTraining();
    if (anim.running) anim.cancel();
    if (nextResolver) nextResolver();
    ui.setPhase(null);
    if (!["duet", "idle"].includes(view.v.mode) && view.v.mode !== "generate") state.paper = [];
    if (view.v.mode === "generate") {
      // keep what the network drew on its own and draw next to it
      state.paper = state.paper.filter((s) => s.who === "robot");
    }
    view.reset();
    view.set({ mode: "duet" });
    state.drawingStroke = [view.fromPaper(x, y)];
    c.setPointerCapture(e.pointerId);
    syncPaper();
  });
  c.addEventListener("pointermove", (e) => {
    const [x, y] = canvasXY(e);
    if (state.drawingStroke) {
      const p = view.fromPaper(x, y).map((v) => Math.max(0.01, Math.min(0.99, v)));
      const last = state.drawingStroke.at(-1);
      if (Math.hypot(p[0] - last[0], p[1] - last[1]) > 0.003) {
        state.drawingStroke.push(p);
        syncPaper();
      }
      return;
    }
    hoverTape(e, x, y);
  });
  const finish = () => {
    if (!state.drawingStroke) return;
    const s = state.drawingStroke;
    state.drawingStroke = null;
    if (s.length > 1) state.paper.push({ who: "human", pts: s });
    syncPaper();
    if ($("duet").checked && state.built && s.length > 1) answer();
    else if (!state.built) ui.explain("Build a network first – then it can answer your strokes.");
  };
  c.addEventListener("pointerup", finish);
  c.addEventListener("pointercancel", finish);
  c.addEventListener("mouseleave", () => {
    $("tooltip").classList.add("hidden");
  });
  c.addEventListener("click", (e) => {
    const [x, y] = canvasXY(e);
    const hit = view.hitTape(x, y);
    if (!hit || hit.neuron == null) return;
    view.set({ colorBy: view.v.colorBy === hit.neuron ? (view.v.loss ? "surprise" : null) : hit.neuron });
    if (!anim.running) view.draw();
  });
}

function hoverTape(e, x, y) {
  const tip = $("tooltip");
  const hit = view.hitTape(x, y);
  moveCursor(hit);
  if (!hit) {
    tip.classList.add("hidden");
    return;
  }
  const v = view.v;
  const rows = [h("div", { class: "t" }, `Pen step ${hit.step + 1} of ${v.steps}`)];
  if (v.loss) rows.push(h("div", {}, "surprise: ", h("code", {}, fmt(v.loss[hit.step], 2))));
  const lifted = v.target ? v.target[hit.step]?.[2] : v.sampled?.[hit.step]?.[2];
  if (lifted) rows.push(h("div", {}, "next move: pen lifted"));
  if (hit.neuron != null && v.h) {
    rows.push(h("div", {}, `neuron ${hit.neuron + 1}: `, h("code", {}, fmt(v.h[hit.step][hit.neuron], 2))));
    rows.push(h("div", { class: "hint" }, "click: colour the drawing by this neuron (click again to undo)"));
  }
  tip.replaceChildren(...rows);
  tip.classList.remove("hidden");
  tip.style.left = `${Math.min(e.clientX + 16, window.innerWidth - tip.offsetWidth - 8)}px`;
  tip.style.top = `${Math.min(e.clientY + 16, window.innerHeight - tip.offsetHeight - 8)}px`;
}

function moveCursor(hit) {
  if (anim.running || !hit) return;
  if (view.v.cursor !== hit.step) {
    view.set({ cursor: hit.step });
    view.draw();
  }
}

async function saveMine() {
  const human = strokesOf("human");
  if (!human.length) {
    ui.explain("Draw something on the paper first (your strokes, not the robot's, are saved).");
    return;
  }
  try {
    const res = await api("/api/drawing/mine", { strokes: human });
    ui.explain(
      `Saved – “My drawings” now holds <b>${res.count}</b> drawing${res.count === 1 ? "" : "s"}. ` +
        `With 10–20 of them, tick only “My drawings”, rebuild and train: the network learns <i>your</i> hand ` +
        `– just as D.O.U.G._2 learned Chung's.`
    );
    state.paper = [];
    view.reset();
    view.draw();
    await loadArchives();
  } catch (e) {
    ui.explain(`⚠️ ${e.message}`);
  }
}

// ------------------------------------------------------------------ wiring
function wire() {
  $("next-phase").onclick = () => nextResolver && nextResolver();
  $("pause-phases").onchange = () => {
    if (!$("pause-phases").checked && nextResolver) nextResolver();
  };
  for (const id of ["cell", "hidden", "mixtures"]) $(id).onchange = markDirty;
  $("build-btn").onclick = build;
  const sendHyper = () => {
    if (state.built) {
      api("/api/drawing/hyper", { lr: lrValue(), batch_size: Number($("batch").value), window: Number($("window").value) })
        .then((r) => { state.meta.config = r.config; })
        .catch(() => {});
    }
  };
  $("lr").oninput = () => { $("lr-label").textContent = lrValue().toPrecision(2); };
  $("lr").onchange = sendHyper;
  $("batch").onchange = sendHyper;
  $("window").onchange = sendHyper;
  $("anim-step").onclick = animateStep;
  $("train-toggle").onclick = toggleTraining;
  $("steps-per-frame").oninput = () => { $("spf-label").textContent = $("steps-per-frame").value; };
  $("temperature").oninput = () => { $("temp-label").textContent = temperature().toFixed(2); };
  $("generate").onclick = generate;
  $("more-sketches").onclick = refreshSketchbook;
  $("clear-paper").onclick = () => {
    anim.cancel();
    state.paper = [];
    view.reset();
    ui.setPhase(null);
    view.draw();
  };
  $("save-mine").onclick = saveMine;
  $("story-btn").onclick = () => $("story").classList.remove("hidden");
  $("story-close").onclick = () => $("story").classList.add("hidden");
  $("story").onclick = (e) => { if (e.target === $("story")) $("story").classList.add("hidden"); };
  wireDrawing();
  document.addEventListener("keydown", (e) => {
    if (["INPUT", "SELECT"].includes(e.target.tagName)) return;
    if (e.key === "Escape") $("story").classList.add("hidden");
    else if (e.key === " " && nextResolver) { e.preventDefault(); nextResolver(); }
    else if (e.key === "s") animateStep();
    else if (e.key === "d") generate();
    else if (e.key === "t") toggleTraining();
  });
  window.addEventListener("resize", () => {
    updatePanels();
    view.draw();
  });
}

async function init() {
  wire();
  $("lr").dispatchEvent(new Event("input"));
  $("temperature").dispatchEvent(new Event("input"));
  updateArchHint();
  view.draw();
  const lim = await api("/api/drawing/limits");
  state.limits = lim.limits;
  view.unit = lim.limits.unit;
  view.jump = lim.limits.jump;
  const existing = await api("/api/drawing/state");
  if (existing.built) {
    const c = existing.config;
    state.selected = new Set(c.archives);
    $("cell").value = c.cell;
    $("hidden").value = String(c.hidden);
    $("mixtures").value = String(c.mixtures);
    $("lr").value = Math.log10(c.lr);
    $("lr").dispatchEvent(new Event("input"));
    $("batch").value = String(c.batch_size);
    $("window").value = String(c.window);
    updateArchHint();
  }
  await loadArchives();
  if (existing.built) await adopt(existing, false);
  else {
    if (!localStorage.getItem("drawing-story-seen")) {
      $("story").classList.remove("hidden");
      localStorage.setItem("drawing-story-seen", "1");
    }
    await build();
  }
}

init();
