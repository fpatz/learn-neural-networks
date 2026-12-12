// Side panels of the text mode.

import { COLORS, rgba } from "../netview.js";
import { HEAD_COLORS } from "./view.js";

const showChar = (c) => (c === "." ? "·" : c);

function setupCanvas(canvas, height) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  canvas.style.height = `${height}px`;
  canvas.width = w * dpr;
  canvas.height = height * dpr;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, height);
  return { ctx, w };
}

// ------------------------------------------------------------------ loss chart
export function drawLossChart(canvas, history) {
  const { ctx, w } = setupCanvas(canvas, 150);
  const h = 150, pad = { l: 30, r: 8, t: 8, b: 16 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const lo = 1.8, hi = 3.5;
  const Y = (v) => pad.t + ph - ((Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo)) * ph;
  ctx.font = "9.5px ui-sans-serif";
  ctx.fillStyle = COLORS.muted;
  ctx.textAlign = "right";
  for (const v of [2.0, 2.5, 3.0, 3.5]) {
    ctx.strokeStyle = "#232b38";
    ctx.beginPath();
    ctx.moveTo(pad.l, Y(v));
    ctx.lineTo(pad.l + pw, Y(v));
    ctx.stroke();
    ctx.fillText(v.toFixed(1), pad.l - 4, Y(v) + 3);
  }
  // reference lines
  ctx.setLineDash([4, 3]);
  ctx.textAlign = "left";
  for (const [v, label] of [[Math.log(27), "random guessing"], [2.46, "bigram (letter pairs)"]]) {
    ctx.strokeStyle = "rgba(139,151,168,0.6)";
    ctx.beginPath();
    ctx.moveTo(pad.l, Y(v));
    ctx.lineTo(pad.l + pw, Y(v));
    ctx.stroke();
    ctx.fillText(label, pad.l + 4, Y(v) - 4);
  }
  ctx.setLineDash([]);
  if (!history?.length) return;
  const maxX = Math.max(history.at(-1).samples, 1);
  const X = (s) => pad.l + (s / maxX) * pw;
  const line = (key, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    let started = false;
    for (const p of history) {
      if (!Number.isFinite(p[key])) continue;
      if (!started) { ctx.moveTo(X(p.samples), Y(p[key])); started = true; } else ctx.lineTo(X(p.samples), Y(p[key]));
    }
    ctx.stroke();
    ctx.lineWidth = 1;
  };
  line("loss", "#ff6b6b");
  line("val_loss", "#3ddc97");
  ctx.textAlign = "center";
  ctx.fillStyle = COLORS.muted;
  ctx.fillText(`${maxX.toLocaleString()} names`, pad.l + pw / 2, h - 3);
}

// ------------------------------------------------------------------ attention maps
export function drawAttentionMaps(canvas, att, tokens, chars, focus) {
  const L = att?.length ?? 0;
  if (!L) { setupCanvas(canvas, 20); return; }
  const H = att[0].length, n = tokens.length;
  const w = canvas.clientWidth;
  const gap = 8, labelW = 12;
  const size = Math.min((w - labelW - gap * (H - 1)) / H, 120);
  const height = L * (size + 26);
  const { ctx } = setupCanvas(canvas, height);
  const cell = size / n;
  ctx.font = `${Math.min(10, cell * 0.9)}px ui-monospace, Menlo, monospace`;
  for (let l = 0; l < L; l++) {
    for (let hd = 0; hd < H; hd++) {
      const x0 = labelW + hd * (size + gap), y0 = l * (size + 26) + 16;
      const c = HEAD_COLORS[hd % 4];
      ctx.fillStyle = COLORS.muted;
      ctx.textAlign = "left";
      ctx.fillText(`L${l + 1} head ${hd + 1}`, x0, y0 - 5);
      ctx.fillStyle = "#0b0e14";
      ctx.fillRect(x0, y0, size, size);
      for (let i = 0; i < n; i++) {
        for (let j = 0; j <= i; j++) {
          ctx.fillStyle = rgba(c, att[l][hd][i][j]);
          ctx.fillRect(x0 + j * cell, y0 + i * cell, cell - 0.3, cell - 0.3);
        }
      }
      if (focus != null && focus < n) {
        ctx.strokeStyle = "white";
        ctx.strokeRect(x0, y0 + focus * cell, size, cell);
      }
      if (hd === 0 && cell >= 6) {
        ctx.fillStyle = COLORS.muted;
        ctx.textAlign = "right";
        tokens.forEach((t, i) => ctx.fillText(showChar(chars[t]), x0 - 2, y0 + (i + 0.75) * cell));
      }
    }
  }
}

// ------------------------------------------------------------------ embedding map (PCA)
function topComponents(X, k = 2) {
  const n = X.length, d = X[0].length;
  const mean = new Array(d).fill(0);
  X.forEach((r) => r.forEach((v, j) => (mean[j] += v / n)));
  const Z = X.map((r) => r.map((v, j) => v - mean[j]));
  const comps = [];
  for (let c = 0; c < k; c++) {
    let v = Array.from({ length: d }, (_, j) => Math.sin(j * 1.7 + c * 0.9 + 1));
    for (let it = 0; it < 60; it++) {
      const proj = Z.map((r) => r.reduce((a, x, j) => a + x * v[j], 0));
      let nv = new Array(d).fill(0);
      Z.forEach((r, i) => r.forEach((x, j) => (nv[j] += x * proj[i])));
      for (const u of comps) {
        const dot = nv.reduce((a, x, j) => a + x * u[j], 0);
        nv = nv.map((x, j) => x - dot * u[j]);
      }
      const norm = Math.hypot(...nv) || 1;
      v = nv.map((x) => x / norm);
    }
    comps.push(v);
  }
  return Z.map((r) => comps.map((u) => r.reduce((a, x, j) => a + x * u[j], 0)));
}

export function drawEmbeddingMap(canvas, E, chars, highlight) {
  const { ctx, w } = setupCanvas(canvas, 210);
  if (!E) return;
  const pts = topComponents(E);
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const pad = 16, h = 210;
  ctx.font = "bold 13px ui-monospace, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  pts.forEach(([x, y], i) => {
    const px = pad + ((x - x0) / (x1 - x0 || 1)) * (w - 2 * pad);
    const py = pad + ((y - y0) / (y1 - y0 || 1)) * (h - 2 * pad);
    const ch = chars[i];
    ctx.fillStyle = ch === "." ? "#c77dff" : "aeiouy".includes(ch) ? "#ff9f1c" : "#8fd3f4";
    if (highlight != null && highlight !== i) ctx.globalAlpha = 0.35;
    ctx.fillText(showChar(ch), px, py);
    ctx.globalAlpha = 1;
  });
  ctx.textBaseline = "alphabetic";
}

// ------------------------------------------------------------------ weight matrices
const LABELS = {
  E: "E – token embedding (27 × d)",
  P: "P – position embedding (16 × d)",
  Wqkv: "W_qkv – queries | keys | values",
  Wo: "W_o – attention output",
  W1: "W_1 – MLP in (d × 4d)",
  W2: "W_2 – MLP out (4d × d), transposed",
  Wout: "W_out – unembedding (d × 27)",
};

export function weightOrder(layers) {
  const keys = ["E", "P"];
  for (let l = 0; l < layers; l++) keys.push(`${l}.Wqkv`, `${l}.Wo`, `${l}.W1`, `${l}.W2`);
  keys.push("Wout");
  return keys;
}

/**
 * weights: {name: {s, v}} (values in [-1, 1]); grads: {name: [[…]]} normalised; gradMix 0..1
 * prev: optional weights to interpolate from (t = 0..1)
 */
export function drawWeights(canvas, weights, layers, { grads = null, gradMix = 0, prev = null, t = 1 } = {}) {
  if (!weights) return;
  const keys = weightOrder(layers);
  const w = canvas.clientWidth;
  const mats = keys.map((k) => {
    let M = weights[k].v;
    if (k.endsWith("W2")) M = M[0].map((_, j) => M.map((row) => row[j])); // show as d × 4d
    let G = grads?.[k] ?? null;
    if (G && k.endsWith("W2")) G = G[0].map((_, j) => G.map((row) => row[j]));
    let Pm = prev?.[k]?.v ?? null;
    if (Pm && k.endsWith("W2")) Pm = Pm[0].map((_, j) => Pm.map((row) => row[j]));
    const rows = M.length, cols = M[0].length;
    const cell = Math.min((w - 4) / cols, 2.5);
    return { k, M, G, Pm, rows, cols, cell, h: rows * cell };
  });
  const height = mats.reduce((a, m) => a + m.h + 18, 0);
  const { ctx } = setupCanvas(canvas, height);
  let y = 0;
  ctx.font = "10.5px ui-sans-serif, system-ui";
  for (const m of mats) {
    const name = m.k.split(".").at(-1);
    const layer = m.k.includes(".") ? `L${Number(m.k.split(".")[0]) + 1} ` : "";
    ctx.fillStyle = COLORS.muted;
    ctx.fillText(layer + LABELS[name], 0, y + 11);
    y += 15;
    for (let i = 0; i < m.rows; i++) {
      for (let j = 0; j < m.cols; j++) {
        let val = m.M[i][j];
        if (m.Pm && t < 1) val = m.Pm[i][j] + (val - m.Pm[i][j]) * t;
        const a = Math.pow(Math.min(1, Math.abs(val)), 0.5);
        ctx.fillStyle = rgba(val >= 0 ? COLORS.pos : COLORS.neg, 0.06 + 0.94 * a);
        ctx.fillRect(j * m.cell, y + i * m.cell, m.cell, m.cell);
        if (m.G && gradMix > 0) {
          const g = m.G[i][j];
          const ga = Math.pow(Math.min(1, Math.abs(g)), 0.5);
          ctx.fillStyle = rgba(g > 0 ? COLORS.down : COLORS.up, ga * gradMix);
          ctx.fillRect(j * m.cell, y + i * m.cell, m.cell, m.cell);
        }
      }
    }
    if (name === "Wqkv") {
      ctx.strokeStyle = "#0b0e14";
      ctx.lineWidth = 2;
      for (const f of [1 / 3, 2 / 3]) {
        ctx.beginPath();
        ctx.moveTo(m.cols * m.cell * f, y);
        ctx.lineTo(m.cols * m.cell * f, y + m.h);
        ctx.stroke();
      }
      ctx.lineWidth = 1;
    }
    y += m.h + 3;
  }
}
