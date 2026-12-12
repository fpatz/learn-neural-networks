import { $, api, h, setRichText, fmt, sleep, nextFrame } from "../common.js";
import { Cancelled } from "../animator.js";
import { TextView } from "./view.js";
import { TextAnimator } from "./animator.js";
import { drawLossChart, drawAttentionMaps, drawEmbeddingMap, drawWeights } from "./panels.js";

const showChar = (c) => (c === "." ? "·" : c);

const state = {
  limits: null,
  built: false,
  meta: null,
  weights: null,
  prevWeights: null,
  grads: null,
  history: [],
  training: false,
  busy: false,
  trace: null, // trace currently shown
  attFocus: null,
  lastSamples: 0,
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

const view = new TextView($("net"));
const anim = new TextAnimator(view, ui, {
  onWeights: (opts) => redrawWeights(opts),
  onAttention: (trace, focus) => {
    state.trace = trace;
    state.attFocus = focus;
    drawAttentionMaps($("attmaps"), trace.att, trace.tokens, state.meta.chars, focus);
  },
});

// ------------------------------------------------------------------ panels
function redrawWeights(opts = {}) {
  if (!state.weights) return;
  const { gradMix = 0, t = 1 } = opts;
  drawWeights($("weights"), state.weights, state.meta.config.layers, {
    grads: state.grads, gradMix, prev: state.prevWeights, t,
  });
}

function updatePanels() {
  const m = state.meta;
  if (!m) return;
  const c = m.counters;
  $("st-step").textContent = c.step.toLocaleString();
  $("st-epoch").textContent = `${c.epoch} (${Math.round((100 * (c.samples % c.train_size)) / c.train_size)}%)`;
  $("st-samples").textContent = c.samples.toLocaleString();
  const last = state.history.at(-1) || {};
  $("st-loss").textContent = fmt(last.loss);
  $("st-val").textContent = fmt(m.val_loss);
  $("st-params").textContent = m.n_params.toLocaleString();
  drawLossChart($("chart"), state.history);
  drawEmbeddingMap($("embmap"), state.weights.E.v, m.chars, null);
  if (!anim.running) redrawWeights();
}

function absorb(res) {
  state.meta = { ...state.meta, ...res };
  if (res.weights) {
    state.prevWeights = state.weights;
    state.weights = res.weights;
  }
  if (res.grads) state.grads = res.grads;
  if (res.history) state.history = res.history;
  if (res.history_tail) state.history.push(...res.history_tail);
}

function showStatic(trace) {
  const v = view.view, L = state.meta.config.layers;
  anim.load(trace);
  Object.assign(v, {
    tokReveal: trace.tokens.length, embReveal: 1, outReveal: 1, showTargets: !!trace.targets, lossReveal: 1,
    attReveal: new Array(L).fill(1), attResReveal: new Array(L).fill(1), mlpReveal: new Array(L).fill(1),
  });
  if ($("show-grads").checked && trace.g_x0) {
    v.gRows = { emb: 1 };
    for (let l = 0; l < L; l++) Object.assign(v.gRows, { [`att${l}`]: 1, [`mlp${l}`]: 1 });
    v.gAttMix = new Array(L).fill(1);
  }
  view.draw();
}

async function refreshSamples() {
  if (!state.built) return;
  try {
    const res = await api("/api/text/generate", { n: 14, temperature: temperature() });
    const box = $("samples");
    box.replaceChildren(
      ...res.names.map((x) =>
        h("span", { class: x.known ? "name known" : "name", title: x.known ? "in the training data" : "new name" }, x.name)
      )
    );
    const known = res.names.filter((x) => x.known).length;
    $("samples-hint").textContent =
      `after ${state.meta.counters.samples.toLocaleString()} names · ${res.names.length - known} new, ` +
      `${known} copied from the training data · temperature ${temperature()}`;
  } catch {
    /* ignore while rebuilding */
  }
}

// ------------------------------------------------------------------ build
function temperature() {
  return Number($("temperature").value);
}
function lrValue() {
  return Math.pow(10, Number($("lr").value));
}

function updateArchHint() {
  const d = Number($("width").value), H = Number($("heads").value), L = Number($("layers").value);
  const params = 27 * d + 16 * d + L * (12 * d * d + 13 * d) + 2 * d + 27 * d + 27;
  $("arch-hint").textContent = `${d / H} numbers per head · ≈ ${params.toLocaleString()} parameters`;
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
  try {
    await adopt(await api("/api/text/build", {
      d: Number($("width").value), heads: Number($("heads").value), layers: Number($("layers").value),
      lr: lrValue(), batch_size: Number($("batch").value),
    }), true);
  } catch (e) {
    ui.explain(`⚠️ ${e.message}`);
  }
}

async function adopt(res, fresh) {
  state.meta = null;
  state.weights = null;
  state.grads = null;
  absorb(res);
  state.prevWeights = null;
  state.built = true;
  $("build-btn").textContent = "Build new network (random weights)";
  $("build-btn").style.boxShadow = "";
  $("overlay").classList.add("hidden");
  const c = res.config;
  view.setModel({ d: c.d, heads: c.heads, layers: c.layers, context: res.context, chars: res.chars });
  updatePanels();
  ui.setPhase(null);
  if (!fresh) {
    ui.explain(
      `Welcome back – this is the transformer you were training (${res.counters.samples.toLocaleString()} names ` +
        `seen, validation loss ${fmt(res.val_loss)}).`
    );
  } else ui.explain(
    `A fresh transformer: width ${c.d}, ${c.heads} attention heads, ${c.layers} layer${c.layers > 1 ? "s" : ""}, ` +
      `${res.n_params.toLocaleString()} parameters, all random. It predicts every next character with ≈ 1/27 ` +
      `probability (loss ${fmt(res.val_loss)} ≈ ln 27) – so its "names" are random letters (right panel). ` +
      `Press <b>▶ Animate one training step</b> or <b>⏵ Train continuously</b>.`
  );
  const s = await api("/api/text/sample", { split: "val" });
  showStatic(s.trace);
  anim.hooks.onAttention(s.trace, null);
  refreshSamples();
}

// ------------------------------------------------------------------ actions
async function animateStep() {
  if (!state.built || state.busy) return;
  stopTraining();
  state.busy = true;
  setBusy();
  try {
    const res = await api("/api/text/step", {});
    absorb(res);
    updatePanelsExceptWeights();
    await anim.trainStep(res);
    updatePanels();
  } catch (e) {
    if (!(e instanceof Cancelled)) ui.explain(`⚠️ ${e.message}`);
  } finally {
    state.busy = false;
    setBusy();
  }
}

function updatePanelsExceptWeights() {
  const keep = anim.running;
  anim.running = true; // suppress the weights redraw; the animation interpolates it
  updatePanels();
  anim.running = keep;
}

function setBusy() {
  $("anim-step").disabled = state.busy;
}

async function trainLoop() {
  ui.setPhase(null);
  ui.explain(
    `<b>Training continuously</b> on mini-batches of ${$("batch").value} names with Adam. Watch the loss drop below the ` +
      `"bigram" line (= what you get from letter-pair statistics alone), the generated names on the right turn from ` +
      `letter soup into plausible names, and the embedding map sort itself (vowels cluster together).`
  );
  while (state.training) {
    try {
      const res = await api("/api/text/train", { steps: Number($("steps-per-frame").value) });
      absorb(res);
      if (!state.training) break;
      state.prevWeights = null;
      showStatic(res.showcase.trace);
      updatePanels();
      if (performance.now() - state.lastSamples > 2500) {
        state.lastSamples = performance.now();
        refreshSamples();
      }
    } catch (e) {
      ui.explain(`⚠️ ${e.message}`);
      stopTraining();
    }
    await nextFrame();
  }
  updatePanels();
  refreshSamples();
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

function stopTraining() {
  if (state.training) {
    ui.explain(
      "Training paused. Try <b>✨ Generate</b> (with a prefix, e.g. your own initials), <b>inspect</b> how surprised " +
        "the model is by your own name, or hover a column to see what that position attends to."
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
    const res = await api("/api/text/generate", {
      n: 1, temperature: temperature(), prefix: $("prefix").value.trim(), trace: true,
    });
    await anim.generate(res.first, res.names[0], res.temperature);
  } catch (e) {
    if (!(e instanceof Cancelled)) ui.explain(`⚠️ ${e.message}`);
  }
}

async function inspect(word) {
  if (!state.built) return;
  stopTraining();
  try {
    const res = await api("/api/text/sample", word ? { word } : { split: "val" });
    await anim.inspect(res.trace);
    ui.explain(
      `<b>"${res.word}"</b>: average loss ${fmt(res.trace.loss)} per character ` +
        `(a typical name from the validation set scores about ${fmt(state.meta.val_loss)}). ` +
        `Green = the model's top guess was right. ` +
        (word ? "" : "This name was <b>not</b> used for training. ") +
        `Hover a column to see what that position attends to.`
    );
  } catch (e) {
    if (!(e instanceof Cancelled)) ui.explain(`⚠️ ${e.message}`);
  }
}

// ------------------------------------------------------------------ tooltip / hover
function tooltip(hit) {
  const v = view.view, chars = state.meta.chars;
  const i = hit.pos;
  const rows = [h("div", { class: "t" }, `Position ${i}: "${showChar(chars[v.tokens[i]])}"`)];
  const ctxStr = v.tokens.slice(0, i + 1).map((t) => showChar(chars[t])).join("");
  rows.push(h("div", {}, `sees "${ctxStr}" (positions 0–${i}), predicts the next character`));
  const p = v.probs?.[i];
  if (p && v.outReveal > 0) {
    const top = p.map((x, k) => [x, k]).sort((a, b) => b[0] - a[0]).slice(0, 6);
    rows.push(h("div", {}, "top guesses: ", ...top.map(([x, k]) => h("code", {}, `${showChar(chars[k])} ${(x * 100).toFixed(1)}%  `))));
  }
  if (v.targets && v.showTargets && v.targets[i] != null) {
    const t = v.targets[i];
    rows.push(h("div", {}, `correct: "${showChar(chars[t])}" with p = `, h("code", {}, `${(p[t] * 100).toFixed(1)}%`),
      " → loss ", h("code", {}, fmt(v.lossPos?.[i]))));
  }
  const L = state.meta.config.layers;
  for (let l = 0; l < L; l++) {
    const A = v.att[l];
    if (!A || !(v.attReveal[l] > 0)) continue;
    const parts = A.map((head, hd) => {
      const row = head[i];
      const j = row.indexOf(Math.max(...row));
      return `h${hd + 1}→"${showChar(chars[v.tokens[j]])}"${j} ${(row[j] * 100).toFixed(0)}%`;
    });
    rows.push(h("div", { class: "hint" }, `L${l + 1} attends most to: ${parts.join(", ")}`));
  }
  return rows;
}

$("net").addEventListener("mousemove", (e) => {
  if (!state.built) return;
  const r = $("net").getBoundingClientRect();
  const hit = view.hit(e.clientX - r.left, e.clientY - r.top);
  const tip = $("tooltip");
  const key = (x) => (x ? `${x.pos}:${x.row}` : "");
  if (key(hit) !== key(view.hover)) {
    view.hover = hit;
    if (!anim.running) view.draw();
    if (state.trace && !anim.running) drawAttentionMaps($("attmaps"), state.trace.att, state.trace.tokens, state.meta.chars, hit ? hit.pos : null);
    if (hit) drawEmbeddingMap($("embmap"), state.weights.E.v, state.meta.chars, view.view.tokens[hit.pos]);
  }
  if (!hit) { tip.classList.add("hidden"); return; }
  tip.replaceChildren(...tooltip(hit));
  tip.classList.remove("hidden");
  tip.style.left = `${Math.min(e.clientX + 16, window.innerWidth - tip.offsetWidth - 8)}px`;
  tip.style.top = `${Math.min(e.clientY + 16, window.innerHeight - tip.offsetHeight - 8)}px`;
});
$("net").addEventListener("mouseleave", () => {
  view.hover = null;
  $("tooltip").classList.add("hidden");
  if (!anim.running) view.draw();
  if (state.weights) drawEmbeddingMap($("embmap"), state.weights.E.v, state.meta.chars, null);
});

// ------------------------------------------------------------------ data download
async function ensureData() {
  let res = await api("/api/text/limits");
  state.limits = res.limits;
  if (res.status.state === "ready") return true;
  const o = $("overlay");
  o.classList.remove("hidden");
  const btn = h("button", { class: "primary" }, "Download baby names (0.2 MB)");
  const msg = h("div", { class: "hint" });
  o.replaceChildren(h("div", {}, "The ", h("b", {}, "names dataset"), " needs to be downloaded once."), btn, msg);
  await new Promise((resolve) => {
    btn.onclick = resolve;
  });
  btn.disabled = true;
  await api("/api/datasets/names/download", {});
  for (;;) {
    res = await api("/api/text/limits");
    msg.textContent = res.status.message;
    if (res.status.state === "error") { msg.textContent = `Error: ${res.status.message}`; return false; }
    if (res.status.state === "ready") break;
    await sleep(500);
  }
  o.classList.add("hidden");
  return true;
}

// ------------------------------------------------------------------ wiring
function wire() {
  $("next-phase").onclick = () => nextResolver && nextResolver();
  $("pause-phases").onchange = () => {
    if (!$("pause-phases").checked && nextResolver) nextResolver();
  };
  for (const id of ["width", "heads", "layers"]) $(id).onchange = markDirty;
  $("build-btn").onclick = build;
  const sendHyper = () => { if (state.built) api("/api/text/hyper", { lr: lrValue(), batch_size: Number($("batch").value) }).catch(() => {}); };
  $("lr").oninput = () => { $("lr-label").textContent = lrValue().toPrecision(2); };
  $("lr").onchange = sendHyper;
  $("batch").onchange = sendHyper;
  $("anim-step").onclick = animateStep;
  $("train-toggle").onclick = () => {
    if (state.training) stopTraining();
    else startTraining();
  };
  $("steps-per-frame").oninput = () => { $("spf-label").textContent = $("steps-per-frame").value; };
  $("temperature").oninput = () => { $("temp-label").textContent = temperature().toFixed(2); };
  $("generate").onclick = generate;
  $("more-samples").onclick = refreshSamples;
  $("inspect-form").onsubmit = (e) => {
    e.preventDefault();
    inspect($("inspect-word").value.trim());
  };
  $("random-val").onclick = () => inspect(null);
  $("show-grads").onchange = () => { if (state.trace && !anim.running) showStatic(state.trace); };
  document.addEventListener("keydown", (e) => {
    if (["INPUT", "SELECT"].includes(e.target.tagName)) return;
    if (e.key === " " && nextResolver) { e.preventDefault(); nextResolver(); }
    else if (e.key === "s") animateStep();
    else if (e.key === "g") generate();
    else if (e.key === "t") {
      if (state.training) stopTraining();
      else startTraining();
    }
  });
  window.addEventListener("resize", () => updatePanels());
}

async function init() {
  wire();
  $("lr").dispatchEvent(new Event("input"));
  $("temperature").dispatchEvent(new Event("input"));
  updateArchHint();
  ui.explain("Build a network to start.");
  if (!(await ensureData())) return;
  const existing = await api("/api/text/state");
  if (existing.built) {
    const c = existing.config;
    $("width").value = String(c.d);
    $("heads").value = String(c.heads);
    $("layers").value = String(c.layers);
    $("lr").value = Math.log10(c.lr);
    $("lr").dispatchEvent(new Event("input"));
    $("batch").value = String(c.batch_size);
    updateArchHint();
    await adopt(existing, false);
  } else await build();
}

init();
