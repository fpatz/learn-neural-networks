import { NetView } from "./netview.js";
import { Animator, Cancelled } from "./animator.js";
import { CnnView, kernelCanvas, heat, signedDelta } from "./cnnview.js";
import { CnnAnimator } from "./cnnanimator.js";
import { drawChart, FieldsPanel, fieldCanvas, renderConfusion, DrawPad, imageToGrey } from "./panels.js";

const $ = (id) => document.getElementById(id);

// ------------------------------------------------------------------ helpers
async function api(path, body) {
  const opts = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const r = await fetch(path, opts);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}

/** tiny DOM builder: h("div", {class: "x"}, "text", child, …) */
function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") el.className = v;
    else if (k === "style") el.style.cssText = v;
    else el.setAttribute(k, v);
  }
  el.append(...children.flat().filter((c) => c != null && c !== false));
  return el;
}

/** explanation texts are generated locally from numbers + fixed class names */
function setRichText(el, html) {
  const doc = new DOMParser().parseFromString(`<div>${html}</div>`, "text/html");
  el.replaceChildren(...doc.body.firstChild.childNodes);
}

const fmt = (v, d = 3) => (v == null || !Number.isFinite(v) ? "–" : v.toFixed(d));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const nextFrame = () => new Promise((r) => requestAnimationFrame(r));

// recommended learning settings per network type
const DEFAULTS = {
  mlp: { lr: -0.3, batch: "16", momentum: "0", res: 6, spf: 5, activation: "sigmoid" },
  // photos: sigmoid + a large learning rate barely moves away from 50%
  "mlp:cats_dogs": { lr: -2, batch: "32", momentum: "0.9", res: 8, spf: 5, activation: "relu" },
  cnn: { lr: -2, batch: "32", momentum: "0.9", res: 32, spf: 3 },
};
const defaultsFor = (model) => DEFAULTS[`${model}:${currentDataset()}`] ?? DEFAULTS[model];

// ------------------------------------------------------------------ state
const state = {
  datasets: {},
  limits: null,
  model: "mlp",
  hidden: [16, 12], // MLP hidden layers
  filters: [8, 16, 16], // CNN conv layers
  cnnHidden: [16], // CNN dense layers
  res: { mlp: 6, cnn: 32 },
  built: false,
  meta: null, // last server state (sizes, classes, config, …)
  W: null,
  b: null,
  K: null,
  history: [],
  training: false,
  busy: false,
  lastShown: null, // {trace, label}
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
  explain(html) {
    setRichText($("explain"), html);
  },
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

// the active renderer + animator (swapped when the network type changes)
let nv = new NetView($("net"));
let anim = new Animator(nv, ui);
const isCnn = () => state.meta?.kind === "cnn";

function useView(kind) {
  const want = kind === "cnn" ? CnnView : NetView;
  if (nv instanceof want && nv.constructor === want) return;
  anim.cancel();
  nv.destroy();
  nv = new want($("net"));
  anim = kind === "cnn" ? new CnnAnimator(nv, ui) : new Animator(nv, ui);
}

$("next-phase").onclick = () => nextResolver && nextResolver();
$("pause-phases").onchange = () => {
  if (!$("pause-phases").checked && nextResolver) nextResolver();
};

// ------------------------------------------------------------------ panels
const fields = new FieldsPanel($("fields"), (j) => {
  if (!state.built) return;
  if (isCnn()) nv.hover = j == null ? null : { map: true, type: "conv", i: 0, f: j };
  else if (state.meta.sizes.length >= 3) nv.hover = j == null ? null : { layer: 1, index: j };
  else return;
  nv.draw();
});

function updateFields() {
  const m = state.meta;
  if (isCnn()) {
    $("fields-title").textContent = "Filters of the first convolution";
    $("fields-hint").textContent =
      `The ${m.kernel}×${m.kernel} kernels of conv 1 (orange = positive, blue = negative weight). ` +
      "They start as noise and typically turn into edge and blob detectors.";
    // FieldsPanel expects [pixel][neuron]
    const k = m.kernel;
    const mat = [];
    for (let y = 0; y < k; y++) for (let x = 0; x < k; x++) mat.push(state.K[0].map((filt) => filt[0][y][x]));
    fields.update(mat, k, state.K[0].length);
    return;
  }
  $("fields-title").textContent = 'What the first hidden layer "looks for"';
  $("fields-hint").textContent =
    "Incoming weights of each neuron in hidden layer 1, drawn as an image (orange = wants brightness here, blue = wants darkness).";
  if (m.sizes.length >= 3) {
    fields.update(state.W[0], m.config.resolution, m.sizes[1]);
  } else {
    // no hidden layer: show each output neuron's weight template instead
    fields.canvases = [];
    $("fields").replaceChildren(
      h("p", { class: "hint", style: "grid-column: 1 / -1; margin: 0" }, "No hidden layer – these are the weight templates of the output neurons:"),
      ...m.classes.map((c, j) => h("div", { class: "hint", style: "text-align:center" }, fieldCanvas(state.W[0], m.config.resolution, j, 40), h("div", {}, c)))
    );
  }
}

function updatePanels({ confusion = true } = {}) {
  const m = state.meta;
  if (!m) return;
  const c = m.counters;
  $("st-step").textContent = c.step.toLocaleString();
  $("st-epoch").textContent = `${c.epoch} (${Math.min(100, Math.round((100 * (c.samples % c.train_size)) / c.train_size))}%)`;
  $("st-samples").textContent = c.samples.toLocaleString();
  const last = state.history[state.history.length - 1] || {};
  $("st-loss").textContent = fmt(last.loss);
  $("st-train").textContent = Number.isFinite(last.train_acc) ? `${(last.train_acc * 100).toFixed(1)}%` : "–";
  $("st-test").textContent = m.test_acc != null ? `${(m.test_acc * 100).toFixed(1)}%` : "–";
  drawChart($("chart"), state.history);
  updateFields();
  if (confusion) renderConfusion($("confusion"), m.confusion, m.classes);
}

function absorbState(res) {
  state.meta = { ...state.meta, ...res };
  if (res.W) state.W = res.W;
  if (res.b) state.b = res.b;
  if (res.K) state.K = res.K;
  if (res.history) state.history = res.history;
  if (res.history_tail) state.history.push(...res.history_tail);
}

// ------------------------------------------------------------------ datasets
function currentDataset() {
  return $("dataset").value;
}

function renderDatasetInfo() {
  const d = state.datasets[currentDataset()];
  if (!d) return;
  $("dataset-desc").textContent = d.description;
  const st = d.status;
  const box = $("download-box");
  box.classList.toggle("hidden", st.state === "ready");
  $("download-btn").textContent = st.state === "downloading" ? "Downloading…" : `Download (${d.download_size})`;
  $("download-btn").disabled = st.state === "downloading";
  $("download-bar").style.width = `${Math.round(st.progress * 100)}%`;
  $("download-msg").textContent = st.state === "error" ? `Error: ${st.message}` : st.message;
  $("try-draw").classList.toggle("hidden", d.key !== "mnist");
  $("try-upload").classList.toggle("hidden", d.key === "mnist");
  if (!state.built || state.meta?.config.dataset !== d.key) {
    showOverlay(st.state === "ready" ? null : d);
  }
}

function showOverlay(d) {
  const o = $("overlay");
  if (!d) { o.classList.add("hidden"); return; }
  o.classList.remove("hidden");
  const btn = h("button", { class: "primary" }, d.status.state === "downloading" ? "Downloading…" : `Download ${d.name} (${d.download_size})`);
  btn.disabled = d.status.state === "downloading";
  btn.onclick = startDownload;
  o.replaceChildren(
    h("div", {}, h("b", {}, d.name), " needs to be downloaded once."),
    h("div", { class: "hint" }, d.description),
    btn,
    d.status.state === "downloading" ? h("div", { class: "hint" }, `${Math.round(d.status.progress * 100)}% · ${d.status.message}`) : null
  );
}

async function refreshDatasets() {
  const res = await api("/api/datasets");
  state.limits = res.limits;
  for (const d of res.datasets) state.datasets[d.key] = d;
}

async function startDownload() {
  const key = currentDataset();
  await api(`/api/datasets/${key}/download`, {});
  for (;;) {
    await refreshDatasets();
    renderDatasetInfo();
    const st = state.datasets[key].status.state;
    if (st !== "downloading") break;
    await sleep(800);
  }
  if (state.datasets[key].status.state === "ready" && currentDataset() === key) build();
}

// ------------------------------------------------------------------ architecture editor
function layerEditor(box, list, { label, max, step, onChange }) {
  box.replaceChildren();
  list.forEach((n, i) => {
    const minus = h("button", { title: "fewer" }, "−");
    const plus = h("button", { title: "more" }, "+");
    const del = h("button", { title: "remove layer" }, "×");
    minus.onclick = () => { list[i] = Math.max(1, n - step(n, -1)); onChange(); };
    plus.onclick = () => { list[i] = Math.min(max, n + step(n, 1)); onChange(); };
    del.onclick = () => { list.splice(i, 1); onChange(); };
    box.append(h("div", { class: "layer-row" }, h("span", {}, `${label} ${i + 1}`), minus, h("b", {}, String(n)), plus, del));
  });
}

function renderLayers() {
  const L = state.limits;
  const cnn = state.model === "cnn";
  const hidden = cnn ? state.cnnHidden : state.hidden;
  const changed = () => { renderLayers(); markDirty(); };
  layerEditor($("layers"), hidden, {
    label: cnn ? "dense" : "hidden",
    max: L.max_neurons,
    step: (n, dir) => (n > 8 || (dir > 0 && n >= 8) ? 2 : 1),
    onChange: changed,
  });
  if (!hidden.length) {
    $("layers").append(h("p", { class: "hint" }, cnn
      ? "No dense hidden layer: the final maps connect straight to the outputs."
      : "No hidden layer: inputs connect straight to the outputs (= logistic regression)."));
  }
  $("add-layer").disabled = hidden.length >= (cnn ? L.max_dense_cnn : L.max_layers);
  $("add-layer").textContent = cnn ? "＋ add dense layer" : "＋ add hidden layer";
  layerEditor($("conv-layers"), state.filters, {
    label: "conv",
    max: L.max_filters,
    step: () => 1,
    onChange: changed,
  });
  $("add-conv").disabled = state.filters.length >= L.max_conv_layers;
  // resolution must be divisible by 2^(number of conv layers)
  if (cnn) {
    const div = 2 ** state.filters.length;
    const ok = L.cnn_res.filter((r) => r % div === 0);
    if (!ok.includes(state.res.cnn)) state.res.cnn = ok.at(-1);
  }
  updateResLabel();
}

function setModelType(kind, { applyDefaults = true } = {}) {
  state.model = kind;
  $("model").value = kind;
  const cnn = kind === "cnn";
  $("cnn-block").classList.toggle("hidden", !cnn);
  $("mlp-presets").classList.toggle("hidden", cnn);
  $("activation-label").classList.toggle("hidden", cnn);
  document.querySelectorAll(".cnn-only").forEach((el) => el.classList.toggle("hidden", !cnn));
  $("model-hint").textContent = cnn
    ? "Small filters slide over the image and share their weights across all positions. Uses ReLU."
    : "Every pixel is connected to every neuron of the first hidden layer.";
  const L = state.limits;
  const r = $("resolution");
  if (cnn) { r.min = 16; r.max = 32; r.step = 8; } else { r.min = L.min_res; r.max = L.max_res; r.step = 1; }
  r.value = state.res[kind];
  if (applyDefaults) {
    const d = defaultsFor(kind);
    if (d.activation) $("activation").value = d.activation;
    if (kind === "mlp") r.value = state.res.mlp = d.res;
    $("lr").value = d.lr;
    $("batch").value = d.batch;
    $("momentum").value = d.momentum;
    $("steps-per-frame").value = d.spf;
    $("lr").dispatchEvent(new Event("input"));
    $("steps-per-frame").dispatchEvent(new Event("input"));
  }
  renderLayers();
  markDirty();
}

function markDirty() {
  const b = $("build-btn");
  b.textContent = "Rebuild network with these settings";
  b.style.boxShadow = "0 0 0 3px rgba(124,92,255,.4)";
}

function updateResLabel() {
  const cnn = state.model === "cnn";
  if (cnn) {
    const div = 2 ** state.filters.length;
    let r = Number($("resolution").value);
    if (r % div) r = state.limits.cnn_res.filter((x) => x % div === 0).at(-1);
    $("resolution").value = r;
  }
  const r = Number($("resolution").value);
  state.res[state.model] = r;
  $("res-label").textContent = `${r}×${r}`;
  $("res-hint").textContent = cnn
    ? `→ a ${r}×${r} image (${r * r} pixels); the CNN needs it divisible by ${2 ** state.filters.length}`
    : `→ ${r * r} input neurons`;
}

function lrValue() {
  return Math.pow(10, Number($("lr").value));
}

function hyper() {
  return { lr: lrValue(), batch_size: Number($("batch").value), momentum: Number($("momentum").value) };
}

function countParams(res) {
  let n = 0;
  if (res.kind === "cnn") {
    let c = 1;
    for (const f of res.filters) { n += f * c * res.kernel * res.kernel + f; c = f; }
    const dense = [res.flat, ...res.sizes.slice(1)];
    for (let i = 0; i < dense.length - 1; i++) n += dense[i] * dense[i + 1] + dense[i + 1];
    return n;
  }
  const s = res.sizes;
  for (let i = 0; i < s.length - 1; i++) n += s[i] * s[i + 1] + s[i + 1];
  return n;
}

function architectureText(res) {
  if (res.kind !== "cnn") return `${res.sizes.join(" → ")} neurons`;
  const r = res.config.resolution;
  const conv = res.filters.map((f, i) => `conv ${f}×${res.kernel}² → pool ${res.map_res[i][1]}²`).join(" → ");
  return `${r}×${r} image → ${conv} → ${res.flat} values → ${res.sizes.slice(1).join(" → ")}`;
}

async function build() {
  stopTraining();
  anim.cancel();
  if (nextResolver) nextResolver();
  const cnn = state.model === "cnn";
  const cfg = {
    dataset: currentDataset(),
    model: state.model,
    resolution: Number($("resolution").value),
    hidden: cnn ? state.cnnHidden : state.hidden,
    filters: state.filters,
    kernel: Number($("kernel").value),
    activation: $("activation").value,
    ...hyper(),
  };
  try {
    await adopt(await api("/api/build", cfg), true);
  } catch (e) {
    ui.explain(`⚠️ ${e.message}`);
  }
}

/** show a network returned by the server (freshly built, or restored after a page reload) */
async function adopt(res, fresh) {
  state.meta = null;
  state.K = null;
  absorbState(res);
  state.built = true;
  $("build-btn").textContent = "Build new network (random weights)";
  $("build-btn").style.boxShadow = "";
  useView(res.kind);
  const model = { sizes: res.sizes, classes: res.classes, res: res.config.resolution, activation: res.config.activation };
  if (res.kind === "cnn") Object.assign(model, { filters: res.filters, kernel: res.kernel, mapRes: res.map_res });
  nv.setModel(model);
  nv.setWeights(res.W);
  if (res.K) nv.setKernels(res.K);
  showOverlay(null);
  updatePanels();
  ui.setPhase(null);
  ui.explain(
    fresh
      ? `A fresh ${res.kind === "cnn" ? "convolutional" : "fully-connected"} network with <b>random weights</b>: ` +
          `${architectureText(res)}, ${countParams(res).toLocaleString()} trainable parameters. It is just guessing ` +
          `right now (test accuracy ${(res.test_acc * 100).toFixed(1)}%). Press <b>▶ Animate one training step</b> to ` +
          `watch it learn from a single image, or <b>⏵ Train continuously</b> to let it learn fast.`
      : `Welcome back – this is the network you were training (${architectureText(res)}, ` +
          `${res.counters.samples.toLocaleString()} images seen, test accuracy ${(res.test_acc * 100).toFixed(1)}%).`
  );
  const s = await api("/api/sample", { split: "train" });
  state.lastShown = { trace: s.trace, label: s.label };
  anim.showStatic(s.trace, s.label, state.W, null, "weights", { K: state.K });
  nv.view.deltaReveal = nv.view.deltaReveal.map(() => 0);
  nv.draw();
}

/** put the controls back to the configuration of a restored network */
function restoreControls(cfg) {
  $("dataset").value = cfg.dataset;
  state.res[cfg.model] = cfg.resolution;
  if (cfg.model === "cnn") {
    state.filters = [...cfg.filters];
    state.cnnHidden = [...cfg.hidden];
    $("kernel").value = String(cfg.kernel);
  } else {
    state.hidden = [...cfg.hidden];
    $("activation").value = cfg.activation;
  }
  setModelType(cfg.model, { applyDefaults: false });
  $("lr").value = Math.log10(cfg.lr);
  $("lr").dispatchEvent(new Event("input"));
  $("batch").value = String(cfg.batch_size);
  $("momentum").value = String(cfg.momentum);
}

// ------------------------------------------------------------------ actions
async function animateStep() {
  if (!state.built || state.busy) return;
  stopTraining();
  state.busy = true;
  setBusyButtons();
  try {
    const Wbefore = state.W, Kbefore = state.K;
    const res = await api("/api/step", {});
    await anim.trainStep(res, Wbefore, Kbefore);
    absorbState(res);
    state.lastShown = { trace: res.after.trace, label: res.label };
    updatePanels();
  } catch (e) {
    if (!(e instanceof Cancelled)) ui.explain(`⚠️ ${e.message}`);
  } finally {
    state.busy = false;
    setBusyButtons();
  }
}

function setBusyButtons() {
  $("anim-step").disabled = state.busy;
  $("show-sample").disabled = state.busy && !state.training;
}

async function trainLoop() {
  let lastConf = 0;
  ui.setPhase(null);
  ui.explain(
    `<b>Training continuously.</b> Each update runs mini-batches of ${$("batch").value} images: forward pass → loss → ` +
      `backprop → weight update, averaged over the batch. Shown: one random training image passing through the ` +
      `current network. Watch the loss fall and the ${isCnn() ? "filters" : "receptive fields"} take shape. ` +
      `Switch <i>edges</i> to "last gradient" to see where the latest corrections happened` +
      (isCnn() ? " (and the error maps of the shown image)." : ".") +
      (state.meta?.config.dataset === "cats_dogs" ? " Training images are randomly mirrored (a mirrored cat is still a cat)." : "")
  );
  while (state.training) {
    try {
      const res = await api("/api/train", { steps: Number($("steps-per-frame").value) });
      absorbState(res);
      if (!state.training) break;
      anim.showStatic(res.showcase.trace, res.showcase.label, res.W, res.grad_w, $("edge-mode").value, { K: res.K, gradK: res.grad_k });
      state.lastShown = { trace: res.showcase.trace, label: res.showcase.label };
      const now = performance.now();
      updatePanels({ confusion: now - lastConf > 600 });
      if (now - lastConf > 600) lastConf = now;
    } catch (e) {
      ui.explain(`⚠️ ${e.message}`);
      stopTraining();
    }
    await nextFrame();
  }
  updatePanels();
}

function startTraining() {
  if (!state.built) return;
  anim.cancel();
  if (nextResolver) nextResolver();
  state.training = true;
  state.busy = false;
  $("train-toggle").textContent = "⏸ Stop training";
  $("train-toggle").classList.add("active");
  setBusyButtons();
  trainLoop();
}

function stopTraining() {
  if (state.training) {
    ui.explain(
      `Training paused. Hover ${isCnn() ? "feature maps and neurons" : "neurons"} to inspect them, press ` +
        `<b>🔍 Test image</b> to see how the network handles images it has never trained on, or draw/upload your own on the right.`
    );
  }
  state.training = false;
  $("train-toggle").textContent = "⏵ Train continuously";
  $("train-toggle").classList.remove("active");
}

async function showTestSample() {
  if (!state.built) return;
  stopTraining();
  try {
    const res = await api("/api/sample", { split: "test" });
    state.lastShown = { trace: res.trace, label: res.label };
    await anim.forward(res.trace, res.label);
  } catch (e) {
    if (!(e instanceof Cancelled)) ui.explain(`⚠️ ${e.message}`);
  }
}

async function predictPixels(pixels) {
  if (!state.built || !pixels) return;
  stopTraining();
  try {
    const res = await api("/api/predict", { pixels });
    state.lastShown = { trace: res.trace, label: null };
    await anim.forward(res.trace, null);
  } catch (e) {
    if (!(e instanceof Cancelled)) ui.explain(`⚠️ ${e.message}`);
  }
}

// ------------------------------------------------------------------ tooltip
function neuronTooltip(hit) {
  const m = state.meta, v = nv.view;
  const L = m.sizes.length, l = hit.layer, i = hit.index;
  const a = v.acts[l]?.[i];
  const rows = [];
  if (l === 0) {
    const res = m.config.resolution;
    rows.push(h("div", { class: "t" }, `Input neuron ${i}`), h("div", {}, `pixel row ${Math.floor(i / res)}, col ${i % res}`));
    if (a != null) rows.push(h("div", {}, "brightness a = ", h("code", {}, fmt(a))));
    const out = state.W[0][i];
    rows.push(h("div", { class: "hint" }, `${out.length} outgoing weights, range ${fmt(Math.min(...out), 2)} … ${fmt(Math.max(...out), 2)}`));
    return rows;
  }
  const title = l === L - 1 ? `Output neuron "${m.classes[i]}"` : `${isCnn() ? "Dense" : "Hidden"} layer ${l}, neuron ${i}`;
  rows.push(h("div", { class: "t" }, title));
  const z = state.lastShown?.trace?.zs?.[l - 1]?.[i];
  if (z != null && !anim.running) rows.push(h("div", {}, "z = Σ a·w + b = ", h("code", {}, fmt(z))));
  if (a != null) rows.push(h("div", {}, l === L - 1 ? "probability p = " : "activation a = ", h("code", {}, fmt(a))));
  const d = v.deltas[l - 1]?.[i];
  if (d != null && (v.deltaReveal[l - 1] ?? 0) > 0) {
    rows.push(h("div", {}, "error signal δ = ∂L/∂z = ", h("code", {}, d.toExponential(2)), d > 0 ? " (wants to go down)" : " (wants to go up)"));
  }
  rows.push(h("div", {}, "bias b = ", h("code", {}, fmt(state.b[l - 1][i]))));
  const nIn = isCnn() && l === 1 ? m.flat : m.sizes[l - 1];
  rows.push(h("div", { class: "hint" }, `${nIn} incoming weights`));
  if (l === 1 && !isCnn()) rows.push(fieldCanvas(state.W[0], m.config.resolution, i, 84));
  return rows;
}

function scaledCanvas(values, colorFn, size) {
  const hh = values.length, ww = values[0].length;
  const c = h("canvas", { width: String(ww), height: String(hh) });
  c.style.width = `${size}px`;
  c.style.height = `${size}px`;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(ww, hh);
  values.forEach((row, y) => row.forEach((val, x) => img.data.set(colorFn(val), (y * ww + x) * 4)));
  ctx.putImageData(img, 0, 0);
  return c;
}

function mapTooltip(hit) {
  const m = state.meta, v = nv.view;
  const { type, i, f } = hit;
  const rows = [];
  const [res, pres] = m.map_res[i];
  if (type === "conv") {
    const C = i === 0 ? 1 : m.filters[i - 1];
    rows.push(h("div", { class: "t" }, `Convolution ${i + 1}, filter ${f}`));
    rows.push(h("div", {}, `${res}×${res} feature map · kernel ${C}×${m.kernel}×${m.kernel} = ${C * m.kernel ** 2} weights + bias `, h("code", {}, fmt(m.kb?.[i]?.[f]))));
    const K = (state.training ? state.K : v.K)?.[i] ?? state.K[i];
    let scale = 1e-9;
    for (const fl of K) for (const ch of fl) for (const r of ch) for (const x of r) scale = Math.max(scale, Math.abs(x));
    const tiles = h("div", { style: "display:flex;flex-wrap:wrap;gap:2px;margin-top:4px;max-width:260px" });
    const tileSize = C === 1 ? 54 : Math.max(14, Math.min(28, 230 / C));
    K[f].forEach((slice) => {
      const c = kernelCanvas(slice, scale);
      c.style.width = c.style.height = `${tileSize}px`;
      tiles.append(c);
    });
    rows.push(h("div", { class: "hint" }, C === 1 ? "kernel (slides over the image):" : `kernel: one ${m.kernel}×${m.kernel} slice per input map`), tiles);
  } else {
    rows.push(h("div", { class: "t" }, `Max-pool ${i + 1}, map ${f}`));
    rows.push(h("div", {}, `${res}×${res} → ${pres}×${pres}: the max of every 2×2 block of conv ${i + 1} / filter ${f}`));
  }
  const act = type === "conv" ? v.conv[i] : v.pool[i];
  const delta = type === "conv" ? v.convDelta[i] : v.poolGrad[i];
  const mix = type === "conv" ? v.convDeltaMix[i] : v.poolDeltaMix[i];
  const pics = h("div", { style: "display:flex;gap:8px;margin-top:6px" });
  if (act) {
    const mx = Math.max(...act.v[f].flat()) * act.s;
    pics.append(h("div", { class: "hint" }, scaledCanvas(act.v[f], heat, 96), h("div", {}, `activation (max ${fmt(mx, 2)})`)));
  }
  if (delta && mix > 0) pics.append(h("div", { class: "hint" }, scaledCanvas(delta.v[f], signedDelta, 96), h("div", {}, "error δ")));
  rows.push(pics);
  return rows;
}

$("net").addEventListener("mousemove", (e) => {
  if (!state.built) return;
  const r = $("net").getBoundingClientRect();
  const hit = nv.hit(e.clientX - r.left, e.clientY - r.top);
  const tip = $("tooltip");
  const key = (x) => (x ? JSON.stringify(x) : "");
  if (key(hit) !== key(nv.hover)) {
    nv.hover = hit;
    if (isCnn()) fields.highlight(hit && hit.map && hit.type === "conv" && hit.i === 0 ? hit.f : -1);
    else fields.highlight(hit && hit.layer === 1 ? hit.index : -1);
    if (!anim.running) nv.draw();
  }
  if (!hit) { tip.classList.add("hidden"); return; }
  tip.replaceChildren(...(hit.map ? mapTooltip(hit) : neuronTooltip(hit)));
  tip.classList.remove("hidden");
  const x = Math.min(e.clientX + 16, window.innerWidth - tip.offsetWidth - 8);
  const y = Math.min(e.clientY + 16, window.innerHeight - tip.offsetHeight - 8);
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
});
$("net").addEventListener("mouseleave", () => {
  nv.hover = null;
  $("tooltip").classList.add("hidden");
  fields.highlight(-1);
  if (!anim.running) nv.draw();
});

// ------------------------------------------------------------------ wiring
function wire() {
  $("dataset").onchange = () => {
    setModelType(state.model); // recommended settings for this dataset
    renderDatasetInfo();
    if (state.datasets[currentDataset()].status.state === "ready") build();
  };
  $("download-btn").onclick = startDownload;
  $("model").onchange = () => setModelType($("model").value);
  $("resolution").oninput = () => { updateResLabel(); markDirty(); };
  $("activation").onchange = markDirty;
  $("kernel").onchange = markDirty;
  $("add-layer").onclick = () => {
    (state.model === "cnn" ? state.cnnHidden : state.hidden).push(state.model === "cnn" ? 16 : 8);
    renderLayers();
    markDirty();
  };
  $("add-conv").onclick = () => { state.filters.push(state.filters.at(-1) ?? 8); renderLayers(); markDirty(); };
  document.querySelectorAll("[data-preset]").forEach((b) => {
    b.onclick = () => {
      const p = b.dataset.preset;
      state.hidden = p ? p.split(",").map(Number) : [];
      renderLayers();
      markDirty();
    };
  });
  document.querySelectorAll("[data-cnn-preset]").forEach((b) => {
    b.onclick = () => {
      state.filters = b.dataset.cnnPreset.split(",").map(Number);
      renderLayers();
      markDirty();
    };
  });
  $("build-btn").onclick = build;

  const sendHyper = () => { if (state.built) api("/api/hyper", hyper()).catch(() => {}); };
  $("lr").oninput = () => { $("lr-label").textContent = lrValue().toPrecision(2); };
  $("lr").onchange = sendHyper;
  $("batch").onchange = sendHyper;
  $("momentum").onchange = sendHyper;

  $("anim-step").onclick = animateStep;
  $("train-toggle").onclick = () => {
    if (state.training) stopTraining();
    else startTraining();
  };
  $("show-sample").onclick = showTestSample;
  $("steps-per-frame").oninput = () => { $("spf-label").textContent = $("steps-per-frame").value; };
  $("edge-mode").onchange = () => {
    if (anim.running || state.training) return; // training applies it on the next frame
    const v = nv.view, on = $("edge-mode").value === "grads";
    const mix = (arr, src) => arr.map((_, k) => (on && src?.[k] ? 1 : 0));
    v.gradMix = mix(v.gradMix, v.grads);
    if (isCnn()) {
      v.convDeltaMix = mix(v.convDeltaMix, v.convDelta);
      v.poolDeltaMix = mix(v.poolDeltaMix, v.poolGrad);
      v.kGradMix = mix(v.kGradMix, v.Kgrad);
    }
    nv.draw();
  };

  const pad = new DrawPad($("pad"), predictPixels);
  $("pad-clear").onclick = () => pad.clear();
  $("upload").onchange = async () => {
    const file = $("upload").files[0];
    if (!file) return;
    const d = state.datasets[currentDataset()];
    predictPixels(await imageToGrey(file, d.raw_size, $("upload-preview")));
  };

  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.key === " " && nextResolver) { e.preventDefault(); nextResolver(); }
    else if (e.key === "s") animateStep();
    else if (e.key === "t") {
      if (state.training) stopTraining();
      else startTraining();
    }
  });
  window.addEventListener("resize", () => drawChart($("chart"), state.history));
}

async function init() {
  await refreshDatasets();
  for (const d of Object.values(state.datasets)) $("dataset").append(h("option", { value: d.key }, d.name));
  for (const a of state.limits.activations) $("activation").append(h("option", { value: a }, a));
  wire();
  setModelType("mlp");
  renderDatasetInfo();
  ui.explain("Pick a dataset and an architecture on the left, then build the network.");
  const existing = await api("/api/state");
  if (existing.built) {
    restoreControls(existing.config);
    renderDatasetInfo();
    await adopt(existing, false);
    $("build-btn").textContent = "Build new network (random weights)";
    $("build-btn").style.boxShadow = "";
  } else if (state.datasets[currentDataset()].status.state === "ready") {
    await build();
  }
}

init();
