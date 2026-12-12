// "Your library" mode: train a small MLX GPT on the corpus and look at it token by token.

import { $, api, h, fmt, sleep } from "../common.js";

const state = {
  status: null,
  vocab: null, // token id → text
  passages: [], // [{ids, texts}]
  prompts: [],
  run: null, // selected run id
  settings: null,
  runStatus: null,
  metrics: [],
  evals: [],
  passage: 0,
  ckpt: 0,
  followLatest: true,
  playing: false,
  gen: null, // {promptIds, tokens: [...], selected, history: [...]}
  mode: "passage",
  own: null,
};

// ------------------------------------------------------------------ colours
/** surprise (nats) → background colour: green (expected) → yellow → red (surprising) */
function heat(loss) {
  if (loss == null) return "transparent";
  const t = Math.max(0, Math.min(1, loss / 9));
  const hue = 140 * (1 - t);
  return `hsla(${hue}, 75%, 42%, ${0.25 + 0.55 * t})`;
}
const showText = (s) => s.replace(/\n/g, "↵\n");

function tokenSpan(text, loss, extra = {}) {
  const span = h("span", { class: `tok${extra.class ? ` ${extra.class}` : ""}` }, showText(text));
  span.style.background = heat(loss);
  if (extra.title) span.title = extra.title;
  return span;
}

// ------------------------------------------------------------------ tooltip
const tip = $("tooltip");
function showTip(e, nodes) {
  tip.replaceChildren(...nodes);
  tip.classList.remove("hidden");
  tip.style.left = `${Math.min(e.clientX + 14, window.innerWidth - tip.offsetWidth - 8)}px`;
  tip.style.top = `${Math.min(e.clientY + 14, window.innerHeight - tip.offsetHeight - 8)}px`;
}
const hideTip = () => tip.classList.add("hidden");
const quote = (s) => `"${s.replace(/\n/g, "↵")}"`;

// ------------------------------------------------------------------ data / status
async function refreshStatus() {
  const s = await api("/api/corpus/status");
  state.status = s;
  const info = $("data-info");
  if (!s.mlx) {
    info.textContent = "MLX is not available – this mode needs a Mac with Apple silicon.";
  } else if (s.prepared) {
    const m = s.meta, st = m.stats;
    info.replaceChildren(
      h("div", {}, h("b", {}, `${(m.train_tokens / 1e6).toFixed(1)}M`), " training tokens from ",
        h("b", {}, `${m.train_docs.toLocaleString()}`), " English papers & books of your Zotero library"),
      h("div", {}, `${(st.chars_raw / 1e6).toFixed(0)} MB raw PDF text → ${(st.chars_clean / 1e6).toFixed(0)} MB after cleaning ` +
        `(${st.files_not_english ?? 0} non-English and ${st.files_duplicate ?? 0} duplicate files skipped)`),
      h("div", {}, `${m.val_docs} documents held out · tokenizer: ${m.vocab_size.toLocaleString()} tokens, ` +
        `${m.chars_per_token.toFixed(1)} characters per token`)
    );
  } else {
    info.textContent = s.source_exists
      ? `Not prepared yet. Source: ${s.source}`
      : `Corpus folder not found: ${s.source} (set LNN_CORPUS_SOURCE)`;
  }
  const preparing = s.prepare && !s.prepare.finished;
  $("prepare-box").classList.toggle("hidden", s.prepared && !preparing);
  $("prepare-btn").disabled = preparing || !s.source_exists || !s.mlx;
  if (s.prepare) {
    const p = s.prepare;
    $("prepare-bar").style.width = `${Math.round(100 * (p.done ?? 0) / (p.total || 1))}%`;
    $("prepare-msg").textContent = p.finished
      ? (p.exit_code === 0 ? "done" : `failed (exit ${p.exit_code}) – see data/prepare.log`)
      : `${p.stage ?? "starting"} ${p.done ?? ""}/${p.total ?? ""}`;
  }
  $("start-btn").disabled = !s.prepared || !!s.active || !s.mlx;
  $("stop-btn").classList.toggle("hidden", !s.active);
  // runs list
  const sel = $("run-select");
  const cur = state.run;
  const label = (r) => {
    const m = r.id.match(/^\d{4}(\d\d)(\d\d)-(\d\d)(\d\d)/);
    const when = m ? `${m[2]}.${m[1]}. ${m[3]}:${m[4]}` : r.id;
    return `${when} · ${r.size}, ${r.minutes} min · ${r.status.state}` + (r.val_loss != null ? ` · loss ${r.val_loss.toFixed(2)}` : "");
  };
  sel.replaceChildren(...s.runs.map((r) => h("option", { value: r.id }, label(r))));
  if (cur && s.runs.some((r) => r.id === cur)) sel.value = cur;
  return s;
}

async function loadCorpusStatics() {
  if (state.vocab || !state.status?.prepared) return;
  const [v, p] = await Promise.all([api("/api/corpus/vocab"), api("/api/corpus/passages", {})]);
  state.vocab = v.tokens;
  state.passages = p.passages;
  state.prompts = p.prompts;
  $("passage-btns").replaceChildren(...p.passages.map((_, i) => {
    const b = h("button", { class: i === 0 ? "small on" : "small" }, String(i + 1));
    b.onclick = () => { state.passage = i; [...$("passage-btns").children].forEach((x, k) => x.classList.toggle("on", k === i)); renderHeat(); };
    return b;
  }));
  $("prompt-presets").replaceChildren(...p.prompts.map((t) => {
    const b = h("button", { class: "small" }, t);
    b.onclick = () => { $("prompt").value = t; generate(); };
    return b;
  }));
  $("tl-prompt").replaceChildren(...p.prompts.map((t, i) => h("option", { value: String(i) }, t)));
  tokenize();
}

async function prepare() {
  await api("/api/corpus/prepare", {});
  for (;;) {
    const s = await refreshStatus();
    if (!s.prepare || s.prepare.finished) break;
    await sleep(700);
  }
  await loadCorpusStatics();
}

// ------------------------------------------------------------------ training runs
async function selectRun(id) {
  state.run = id;
  state.metrics = [];
  state.evals = [];
  state.metricsNext = 0;
  state.evalsNext = 0;
  state.followLatest = true;
  state.gen = null;
  renderGen();
  await pollRun();
}

async function pollRun() {
  if (!state.run) return;
  const r = await api(`/api/corpus/runs/${state.run}?metrics_since=${state.metricsNext}&evals_since=${state.evalsNext}`);
  state.metricsNext = r.metrics_next;
  state.evalsNext = r.evals_next;
  // a brand-new run only appears in the list once its trainer has written its settings
  if (r.settings && ![...$("run-select").options].some((o) => o.value === state.run)) {
    await refreshStatus();
    $("run-select").value = state.run;
  }
  state.settings = r.settings;
  state.runStatus = r.status;
  state.metrics.push(...r.metrics);
  const newEvals = r.evals.length > 0;
  state.evals.push(...r.evals);
  renderProgress();
  if (newEvals) {
    const max = Math.max(0, state.evals.length - 1);
    $("ckpt").max = String(max);
    if (state.followLatest && !state.playing) state.ckpt = max;
    $("ckpt").value = String(state.ckpt);
    renderHeat();
    renderTimeline();
  }
}

async function startTraining() {
  try {
    const r = await api("/api/corpus/train", { size: $("size").value, minutes: Number($("minutes").value) });
    await refreshStatus();
    $("run-select").value = r.id;
    await selectRun(r.id);
  } catch (e) {
    $("train-info").textContent = `⚠️ ${e.message}`;
  }
}

function renderProgress() {
  const st = state.runStatus, s = state.settings;
  if (!st || !s) return;
  const pct = Math.min(100, (100 * (st.elapsed ?? 0)) / s.budget_s);
  $("train-bar").style.width = `${pct}%`;
  const tps = st.elapsed ? st.tokens / st.elapsed : 0;
  const left = Math.max(0, s.budget_s - (st.elapsed ?? 0));
  $("train-info").textContent =
    `${st.state} · step ${(st.step ?? 0).toLocaleString()} · ${((st.tokens ?? 0) / 1e6).toFixed(1)}M tokens · ` +
    `${(tps / 1e3).toFixed(0)}k tokens/s` + (st.state === "running" ? ` · ${Math.ceil(left)} s left` : "") +
    (st.error ? ` · ${st.error}` : "");
  $("st-params").textContent = `${(s.params / 1e6).toFixed(1)}M`;
  $("st-tokens").textContent = `${((st.tokens ?? 0) / 1e6).toFixed(1)}M`;
  const last = state.evals.at(-1);
  $("st-val").textContent = last ? fmt(last.val_loss, 2) : "–";
  drawChart();
}

function drawChart() {
  const canvas = $("chart");
  const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, hh = 160;
  canvas.style.height = `${hh}px`;
  canvas.width = w * dpr;
  canvas.height = hh * dpr;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const pad = { l: 26, r: 8, t: 8, b: 16 }, pw = w - pad.l - pad.r, ph = hh - pad.t - pad.b;
  const lo = 2, hi = 9.5;
  const maxX = Math.max(state.settings?.budget_s ? (state.runStatus?.tokens || 1) : 1, ...state.metrics.map((m) => m.tokens), 1);
  const X = (t) => pad.l + (t / maxX) * pw;
  const Y = (v) => pad.t + ph - ((Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo)) * ph;
  ctx.font = "9.5px ui-sans-serif";
  ctx.fillStyle = "#8b97a8";
  ctx.textAlign = "right";
  for (const v of [3, 5, 7, 9]) {
    ctx.strokeStyle = "#232b38";
    ctx.beginPath();
    ctx.moveTo(pad.l, Y(v));
    ctx.lineTo(pad.l + pw, Y(v));
    ctx.stroke();
    ctx.fillText(String(v), pad.l - 4, Y(v) + 3);
  }
  ctx.strokeStyle = "#ff6b6b";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  state.metrics.forEach((m, i) => (i ? ctx.lineTo(X(m.tokens), Y(m.loss)) : ctx.moveTo(X(m.tokens), Y(m.loss))));
  ctx.stroke();
  ctx.fillStyle = "#3ddc97";
  for (const e of state.evals) {
    ctx.beginPath();
    ctx.arc(X(e.tokens), Y(e.val_loss), 3, 0, 7);
    ctx.fill();
  }
  const sel = state.evals[state.ckpt];
  if (sel) {
    ctx.strokeStyle = "rgba(255,255,255,0.5)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(X(sel.tokens), pad.t);
    ctx.lineTo(X(sel.tokens), pad.t + ph);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.textAlign = "center";
  ctx.fillStyle = "#8b97a8";
  ctx.fillText(`${(maxX / 1e6).toFixed(1)}M tokens`, pad.l + pw / 2, hh - 3);
  ctx.lineWidth = 1;
}

function fmtTime(s) {
  return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
}

function renderTimeline() {
  const k = Number($("tl-prompt").value || 0);
  const prompt = state.prompts[k] ?? "";
  $("timeline").replaceChildren(...state.evals.map((e, i) => {
    const row = h("div", { class: `tl-row${i === state.ckpt ? " on" : ""}` },
      h("div", { class: "tl-head" }, `${fmtTime(e.elapsed)} · ${(e.tokens / 1e6).toFixed(1)}M tokens · loss ${e.val_loss.toFixed(2)}`),
      h("div", { class: "tl-text" }, h("b", {}, prompt), e.samples[k]));
    row.onclick = () => setCheckpoint(i);
    return row;
  }));
  // keep the selected checkpoint visible without scrolling the whole page
  const box = $("timeline"), row = box.children[state.ckpt];
  if (row) {
    const top = row.offsetTop - box.offsetTop;
    if (top < box.scrollTop || top + row.offsetHeight > box.scrollTop + box.clientHeight) box.scrollTop = top - 8;
  }
}

// ------------------------------------------------------------------ surprise heat map
function setCheckpoint(i) {
  state.ckpt = i;
  state.followLatest = i === state.evals.length - 1;
  $("ckpt").value = String(i);
  renderHeat();
  renderTimeline();
  drawChart();
}

function renderHeat() {
  if (state.mode === "own") return renderOwn();
  const p = state.passages[state.passage], e = state.evals[state.ckpt];
  if (!p) return;
  const box = $("heat");
  if (!e) {
    box.replaceChildren(h("span", { class: "hint" }, "No checkpoints yet."));
    return;
  }
  $("ckpt-label").textContent =
    `${state.ckpt + 1} / ${state.evals.length} · after ${fmtTime(e.elapsed)} and ${(e.tokens / 1e6).toFixed(1)}M tokens`;
  const sur = e.surprise[state.passage];
  const spans = p.texts.map((t, i) => {
    const loss = i === 0 ? null : sur.loss[i - 1];
    const span = tokenSpan(t, loss);
    if (i > 0) {
      span.onmousemove = (ev) => showTip(ev, [
        h("div", { class: "t" }, quote(t)),
        h("div", {}, `surprise −ln p = `, h("code", {}, loss.toFixed(2)), ` (p = ${(Math.exp(-loss) * 100).toFixed(1)}%)`),
        h("div", {}, "model's top guess here: ", h("code", {}, quote(state.vocab?.[sur.top[i - 1]] ?? "?"))),
      ]);
      span.onmouseleave = hideTip;
    }
    return span;
  });
  box.replaceChildren(...spans);
  const mean = sur.loss.reduce((a, b) => a + b, 0) / sur.loss.length;
  const first = state.evals[0].surprise[state.passage].loss;
  const mean0 = first.reduce((a, b) => a + b, 0) / first.length;
  const easy = sur.loss.filter((l) => l < 1).length;
  $("heat-info").textContent =
    `Average surprise ${mean.toFixed(2)} nats per token (untrained: ${mean0.toFixed(2)}). ` +
    `${easy} of ${sur.loss.length} tokens are predicted with more than 37% probability. ` +
    `This document was never used for training.`;
  drawChart();
}

async function play() {
  if (state.playing || !state.evals.length) return;
  state.playing = true;
  $("play-btn").textContent = "⏸ replaying…";
  for (let i = 0; i < state.evals.length && state.playing; i++) {
    setCheckpoint(i);
    await sleep(Math.max(250, 4000 / state.evals.length));
  }
  state.playing = false;
  $("play-btn").textContent = "▶ replay training";
}

async function scoreOwn() {
  if (!state.run) return;
  try {
    state.own = await api("/api/corpus/score", { run: state.run, text: $("own-text").value });
    renderOwn();
  } catch (e) {
    $("heat-info").textContent = `⚠️ ${e.message}`;
  }
}

function renderOwn() {
  const r = state.own;
  if (!r) { $("heat").replaceChildren(); $("heat-info").textContent = ""; return; }
  $("heat").replaceChildren(...r.tokens.map((t) => {
    const span = tokenSpan(t.text, t.loss);
    if (t.loss != null) {
      span.onmousemove = (ev) => showTip(ev, [
        h("div", { class: "t" }, quote(t.text)),
        h("div", {}, "surprise ", h("code", {}, t.loss.toFixed(2)), ` (p = ${(Math.exp(-t.loss) * 100).toFixed(1)}%)`),
        h("div", {}, "model's top guess: ", h("code", {}, quote(t.top))),
      ]);
      span.onmouseleave = hideTip;
    }
    return span;
  }));
  $("heat-info").textContent = `Average surprise ${r.mean.toFixed(2)} nats per token (latest checkpoint; first 256 tokens).`;
}

// ------------------------------------------------------------------ generation with branching
async function generate() {
  if (!state.run) return;
  try {
    const r = await api("/api/corpus/generate", {
      run: state.run, prompt: $("prompt").value, n: Number($("ntok").value), temperature: Number($("temp").value),
    });
    state.gen = { prompt: r.prompt, tokens: r.tokens, selected: null, history: [], branches: new Set() };
    renderGen();
  } catch (e) {
    $("gen-info").textContent = `⚠️ ${e.message}`;
  }
}

async function continueFrom(ids, keep, extra, n) {
  const r = await api("/api/corpus/generate", { run: state.run, ids, n, temperature: Number($("temp").value) });
  const g = state.gen;
  g.history.push(g.tokens);
  g.tokens = [...keep, ...extra, ...r.tokens];
  renderGen();
}

async function branch(pos, alt) {
  const g = state.gen;
  const before = g.tokens.slice(0, pos);
  const old = g.tokens[pos];
  const replaced = { ...old, id: alt.id, text: alt.text, p: alt.p };
  const ids = [...g.prompt.map((t) => t.id), ...before.map((t) => t.id), alt.id];
  const remaining = Math.max(15, g.tokens.length - pos - 1);
  g.branches.add(pos);
  g.selected = null;
  await continueFrom(ids, before, [replaced], remaining);
  $("undo-btn").disabled = false;
}

async function stepOne() {
  if (!state.run) return;
  if (!state.gen) {
    const r = await api("/api/corpus/generate", { run: state.run, prompt: $("prompt").value, n: 1, temperature: Number($("temp").value) });
    state.gen = { prompt: r.prompt, tokens: r.tokens, selected: 0, history: [], branches: new Set() };
  } else {
    const g = state.gen;
    const ids = [...g.prompt.map((t) => t.id), ...g.tokens.map((t) => t.id)];
    const r = await api("/api/corpus/generate", { run: state.run, ids, n: 1, temperature: Number($("temp").value) });
    g.tokens.push(...r.tokens);
    g.selected = g.tokens.length - 1;
  }
  renderGen();
}

function renderGen() {
  const out = $("gen-out"), g = state.gen;
  out.classList.toggle("plain", !$("boundaries").checked);
  if (!g) {
    out.replaceChildren(h("span", { class: "hint" }, state.run ? "Pick a prompt above or type one, then ✨ Generate." : "Train a model first."));
    $("alts").classList.add("hidden");
    $("gen-info").textContent = "";
    return;
  }
  const spans = [h("span", { class: "prompt-text" }, g.prompt.map((t) => t.text).join(""))];
  g.tokens.forEach((t, i) => {
    const surprise = -Math.log(Math.max(t.p, 1e-9));
    const cls = [i === g.selected ? "sel" : "", g.branches.has(i) ? "branch" : ""].filter(Boolean).join(" ");
    const span = tokenSpan(t.text, surprise, { class: cls });
    span.onclick = () => { g.selected = i; renderGen(); };
    span.onmousemove = (ev) => showTip(ev, [
      h("div", { class: "t" }, quote(t.text)),
      h("div", {}, `chosen with p = ${(t.p * 100).toFixed(1)}% · uncertainty (entropy) ${t.entropy.toFixed(2)} nats`),
      h("div", { class: "hint" }, "click to see the alternatives and branch"),
    ]);
    span.onmouseleave = hideTip;
    spans.push(span);
  });
  out.replaceChildren(...spans);
  // alternatives of the selected token
  const alts = $("alts");
  if (g.selected == null || !g.tokens[g.selected]) {
    alts.classList.add("hidden");
  } else {
    const t = g.tokens[g.selected];
    const context = g.tokens.slice(Math.max(0, g.selected - 6), g.selected).map((x) => x.text).join("");
    alts.classList.remove("hidden");
    alts.replaceChildren(
      h("div", { class: "hint" }, `After “…${context.replace(/\n/g, " ")}” the model considered:`),
      ...t.alts.map((a) => {
        const row = h("div", { class: `alt${a.id === t.id ? " chosen" : ""}` },
          h("code", {}, quote(a.text)),
          h("span", { class: "bar" }, h("span", { style: `width:${Math.max(1, a.p * 100)}%` })),
          h("span", {}, `${(a.p * 100).toFixed(1)}%`),
          a.id === t.id ? h("span", { class: "hint" }, "← sampled") : h("span", { class: "hint" }, "click to branch"));
        if (a.id !== t.id) row.onclick = () => branch(g.selected, a);
        return row;
      })
    );
  }
  const avgP = g.tokens.reduce((a, t) => a + t.p, 0) / g.tokens.length;
  const settings = state.settings, ev = state.evals.at(-1);
  $("gen-info").textContent =
    `${g.tokens.length} tokens · average probability of the chosen token ${(avgP * 100).toFixed(0)}% · ` +
    `temperature ${$("temp").value}` + (ev && settings ? ` · model after ${fmtTime(ev.elapsed)} of training` : "");
}

// ------------------------------------------------------------------ tokenizer explorer
async function tokenize() {
  if (!state.status?.prepared) return;
  const text = $("tok-input").value;
  const r = await api("/api/corpus/tokenize", { text });
  $("tok-out").replaceChildren(...r.tokens.map((t, i) => {
    const span = h("span", { class: `tok alt${i % 2}` }, showText(t.text));
    span.title = `token #${t.id}`;
    return span;
  }));
  $("tok-info").textContent = `${text.length} characters → ${r.tokens.length} tokens. Common words are single tokens; rare ones are split into pieces.`;
}

// ------------------------------------------------------------------ wiring
function wire() {
  $("prepare-btn").onclick = prepare;
  $("start-btn").onclick = startTraining;
  $("stop-btn").onclick = () => api("/api/corpus/stop", {});
  $("run-select").onchange = () => selectRun($("run-select").value);
  $("minutes").oninput = () => { $("minutes-label").textContent = `${$("minutes").value} min`; };
  $("ntok").oninput = () => { $("ntok-label").textContent = $("ntok").value; };
  $("temp").oninput = () => { $("temp-label").textContent = Number($("temp").value).toFixed(2); };
  for (const id of ["minutes", "ntok", "temp"]) $(id).dispatchEvent(new Event("input"));
  $("gen-btn").onclick = generate;
  $("step-btn").onclick = stepOne;
  $("prompt").onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); generate(); } };
  $("prompt").oninput = () => { state.gen = null; renderGen(); };
  $("undo-btn").onclick = () => {
    const g = state.gen;
    if (!g?.history.length) return;
    g.tokens = g.history.pop();
    g.selected = null;
    $("undo-btn").disabled = !g.history.length;
    renderGen();
  };
  $("boundaries").onchange = renderGen;
  $("ckpt").oninput = () => setCheckpoint(Number($("ckpt").value));
  $("play-btn").onclick = () => { if (state.playing) state.playing = false; else play(); };
  $("tl-prompt").onchange = renderTimeline;
  $("tok-input").oninput = () => { clearTimeout(state.tokTimer); state.tokTimer = setTimeout(tokenize, 200); };
  $("mode-passage").onclick = () => setMode("passage");
  $("mode-own").onclick = () => setMode("own");
  $("score-btn").onclick = scoreOwn;
  window.addEventListener("resize", drawChart);
}

function setMode(m) {
  state.mode = m;
  $("mode-passage").classList.toggle("on", m === "passage");
  $("mode-own").classList.toggle("on", m === "own");
  $("passage-controls").classList.toggle("hidden", m !== "passage");
  $("own-controls").classList.toggle("hidden", m !== "own");
  renderHeat();
}

async function loop() {
  for (;;) {
    try {
      const running = state.runStatus?.state === "running" || state.runStatus?.state === "starting";
      if (running || state.status?.active) {
        await pollRun();
        if (!(state.runStatus?.state === "running")) await refreshStatus();
      }
      if (state.status?.active && !running) await refreshStatus();
    } catch {
      /* server restarting – try again */
    }
    await sleep(1000);
  }
}

async function init() {
  wire();
  const s = await refreshStatus();
  await loadCorpusStatics();
  const first = s.active ?? s.runs[0]?.id;
  if (first) {
    $("run-select").value = first;
    await selectRun(first);
  } else {
    renderGen();
  }
  loop();
}

init();
