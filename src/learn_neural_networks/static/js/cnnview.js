// Canvas renderer for the convolutional network mode.
//
// Columns:  input image | conv 1 maps (+ kernels) | pool 1 | conv 2 | pool 2 | … | dense | output
// The dense part re-uses NetView: dense layer 0 is "one node per final pooled map".

import { NetView, COLORS, rgba, clamp, robustScale } from "./netview.js";

const N_BUCKETS = 8;

/** paint a 2-D array of values into a small canvas (one pixel per value) */
function paint(values, colorFn) {
  const h = values.length, w = values[0].length;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(w, h);
  for (let y = 0; y < h; y++) {
    const row = values[y];
    for (let x = 0; x < w; x++) img.data.set(colorFn(row[x]), (y * w + x) * 4);
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

// colour maps -------------------------------------------------------------
export const heat = (t) => {
  t = clamp(t, 0, 1);
  return [255 * Math.min(1, t * 1.6), 224 * Math.pow(t, 1.1), 138 * Math.pow(t, 2.2) + 20 * (1 - t), 255];
};
export const grey = (t) => {
  const g = Math.round(clamp(t, 0, 1) * 255);
  return [g, g, g, 255];
};
/** signed error map: δ > 0 (should go down) pink, δ < 0 (should go up) green */
export const signedDelta = (t) => {
  const a = Math.pow(Math.min(1, Math.abs(t)), 0.6);
  const c = t > 0 ? COLORS.down : COLORS.up;
  return [12 + (c[0] - 12) * a, 14 + (c[1] - 14) * a, 20 + (c[2] - 20) * a, 255];
};
/** signed weight: positive orange, negative blue */
export const signedWeight = (t) => {
  const a = Math.min(1, Math.abs(t));
  const c = t >= 0 ? COLORS.pos : COLORS.neg;
  return [12 + (c[0] - 12) * a, 14 + (c[1] - 14) * a, 20 + (c[2] - 20) * a, 255];
};

const kernelMax = (K) => {
  let m = 1e-9;
  for (const f of K) for (const c of f) for (const r of c) for (const v of r) m = Math.max(m, Math.abs(v));
  return m;
};
/** paint a single k×k kernel slice, normalised by `scale`.
 *  gradient=true: ∂L/∂K > 0 means the weight will decrease → pink, < 0 → green */
export function kernelCanvas(slice, scale, gradient = false) {
  return paint(slice.map((r) => r.map((v) => v / scale)), gradient ? signedDelta : signedWeight);
}

export class CnnView extends NetView {
  constructor(canvas) {
    super(canvas);
    this.cache = new WeakMap(); // value array → painted canvas
  }

  emptyView() {
    return {
      ...super.emptyView(),
      conv: [], // per conv layer: {s, v: [F][H][W]} ReLU feature maps
      pool: [], // per conv layer: pooled maps
      convDelta: [], // δ = ∂L/∂z of conv layer
      poolGrad: [], // ∂L/∂(pooled map)
      convReveal: [],
      poolReveal: [],
      convDeltaMix: [],
      poolDeltaMix: [],
      K: [], // kernels currently displayed  [layer][F][C][k][k]
      Kgrad: [], // normalised kernel gradients
      kGradMix: [],
      scan: null, // {layer, t} sliding-window animation
      inputReveal: 0,
    };
  }

  setKernels(K) {
    this.view.K = K;
  }

  // ------------------------------------------------------------------ layout
  layout() {
    if (!this.model || !this.w) return;
    const m = this.model;
    const nConv = m.filters.length;
    const W = this.w, H = this.h;
    const top = 34, bottom = 22, ch = H - top - bottom;
    const xL = W - 225; // output neuron column
    const nDenseHidden = m.sizes.length - 2;
    const spec = [{ type: "input", w: 1.25 }];
    for (let i = 0; i < nConv; i++) spec.push({ type: "conv", i, w: i === 0 ? 1.25 : 1 }, { type: "pool", i, w: 0.75 });
    for (let l = 1; l <= nDenseHidden; l++) spec.push({ type: "dense", l, w: 0.55 });
    const total = spec.reduce((a, c) => a + c.w, 0);
    const span = xL - 40 - 14;
    let x = 14;
    this.cols = spec.map((c) => {
      const col = { ...c, x, width: (span * c.w) / total };
      x += col.width;
      return col;
    });

    // map grids
    for (const col of this.cols) {
      if (col.type === "input") {
        const s = Math.min(col.width * 0.82, ch * 0.45);
        col.rect = { x: col.x + (col.width - s) / 2, y: top + ch / 2 - s / 2, s };
        col.cx = col.x + col.width / 2;
      } else if (col.type === "conv" || col.type === "pool") {
        const n = m.filters[col.i];
        const withKernel = col.type === "conv" && col.i === 0;
        let best = null;
        for (let cols = 1; cols <= 4; cols++) {
          const rows = Math.ceil(n / cols);
          const cw = col.width / cols, chh = ch / rows;
          const s = Math.min(cw * (withKernel ? 0.6 : 0.84), chh * 0.86, 120);
          if (!best || s > best.s) best = { cols, rows, s, cw, chh };
        }
        const { cols, rows, s, cw, chh } = best;
        const y0 = top + (ch - rows * chh) / 2;
        col.maps = Array.from({ length: n }, (_, f) => {
          const cx = f % cols, cy = Math.floor(f / cols);
          const mx = col.x + cx * cw + (cw - s) / 2 + (withKernel ? s * 0.22 : 0);
          const my = y0 + cy * chh + (chh - s) / 2;
          const map = { x: mx, y: my, s };
          if (withKernel) {
            const ks = s * 0.42;
            map.kernel = { x: mx - ks - s * 0.1, y: my + (s - ks) / 2, s: ks };
          }
          return map;
        });
        col.cx = col.x + col.width / 2;
      }
    }

    // dense chain positions (dense layer 0 = centres of the final pooled maps)
    const lastPool = this.cols.filter((c) => c.type === "pool").at(-1);
    this.pos = [lastPool.maps.map((r) => ({ x: r.x + r.s, y: r.y + r.s / 2 }))];
    this.radius = [0];
    const denseCols = this.cols.filter((c) => c.type === "dense");
    for (let l = 1; l < m.sizes.length; l++) {
      const n = m.sizes[l];
      const isOut = l === m.sizes.length - 1;
      const x0 = isOut ? xL : denseCols[l - 1].x + denseCols[l - 1].width / 2;
      const spacing = Math.min(ch / Math.max(n, 1), isOut ? 46 : 30);
      const y0 = top + ch / 2 - (spacing * (n - 1)) / 2;
      this.radius.push(clamp(spacing * 0.36, 2, 12));
      this.pos.push(Array.from({ length: n }, (_, i) => ({ x: x0, y: y0 + i * spacing })));
    }
    this.img = this.cols[0].rect;
  }

  layerName(l) {
    if (l === 0) return "maps";
    return super.layerName(l);
  }

  // ------------------------------------------------------------------ hit testing
  hit(mx, my) {
    if (!this.cols) return null;
    for (const col of this.cols) {
      if (!col.maps) continue;
      for (let f = 0; f < col.maps.length; f++) {
        const r = col.maps[f];
        const inMap = mx >= r.x && mx <= r.x + r.s && my >= r.y && my <= r.y + r.s;
        const k = r.kernel;
        const inKernel = k && mx >= k.x && mx <= k.x + k.s && my >= k.y && my <= k.y + k.s;
        if (inMap || inKernel) return { map: true, type: col.type, i: col.i, f };
      }
    }
    for (let l = 1; l < this.pos.length; l++) {
      const r = this.radius[l] + 4;
      for (let i = 0; i < this.pos[l].length; i++) {
        const p = this.pos[l][i];
        if (Math.hypot(mx - p.x, my - p.y) < r) return { layer: l, index: i };
      }
    }
    return null;
  }

  // ------------------------------------------------------------------ drawing helpers
  bitmap(values, colorFn, tag) {
    let entry = this.cache.get(values);
    if (!entry) {
      entry = {};
      this.cache.set(values, entry);
    }
    if (!entry[tag]) entry[tag] = paint(values, colorFn);
    return entry[tag];
  }

  blit(canvas, r, alpha = 1) {
    const ctx = this.ctx;
    ctx.imageSmoothingEnabled = false;
    ctx.globalAlpha = alpha;
    ctx.drawImage(canvas, r.x, r.y, r.s, r.s);
    ctx.globalAlpha = 1;
  }

  /** hide the not-yet-computed part of a map during the scan animation */
  coverUnrevealed(r, res, t) {
    if (t >= 1) return;
    const ctx = this.ctx, px = r.s / res;
    const p = Math.floor(t * res * res), y = Math.floor(p / res), x = p % res;
    ctx.fillStyle = "#141922";
    ctx.fillRect(r.x + x * px, r.y + y * px, r.s - x * px, px + 0.5);
    ctx.fillRect(r.x, r.y + (y + 1) * px, r.s, r.s - (y + 1) * px);
  }

  drawFrame(r, highlight) {
    const ctx = this.ctx;
    ctx.strokeStyle = highlight ? "white" : "#2a3342";
    ctx.lineWidth = highlight ? 2 : 1;
    ctx.strokeRect(r.x - 0.5, r.y - 0.5, r.s + 1, r.s + 1);
    ctx.lineWidth = 1;
  }

  isHover(type, i, f) {
    const h = this.hover;
    return h && h.map && h.type === type && h.i === i && h.f === f;
  }

  /** signed edges between two sets of points (few edges, no bucketing needed) */
  drawLinks(A, B, mat, scale, palette, alpha) {
    const ctx = this.ctx;
    const paths = [0, 1].map(() => Array.from({ length: N_BUCKETS }, () => new Path2D()));
    for (let i = 0; i < A.length; i++) {
      for (let j = 0; j < B.length; j++) {
        const v = mat[i][j];
        const t = Math.min(1, Math.abs(v) / scale);
        if (t < 0.05) continue;
        const b = Math.min(N_BUCKETS - 1, Math.floor(t * N_BUCKETS));
        const p = paths[v >= 0 ? 0 : 1][b];
        p.moveTo(A[i].x, A[i].y);
        p.lineTo(B[j].x, B[j].y);
      }
    }
    for (let s = 0; s < 2; s++) {
      for (let b = 0; b < N_BUCKETS; b++) {
        const t = (b + 0.5) / N_BUCKETS;
        ctx.strokeStyle = rgba(s === 0 ? palette[0] : palette[1], (0.06 + 0.6 * t * t) * alpha);
        ctx.lineWidth = 0.4 + 2.2 * t * t;
        ctx.stroke(paths[s][b]);
      }
    }
  }

  // ------------------------------------------------------------------ draw
  draw() {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.w, this.h);
    if (!this.model || !this.cols) return;
    const v = this.view, m = this.model;

    // titles
    ctx.font = "11px ui-sans-serif, system-ui";
    ctx.textAlign = "center";
    ctx.fillStyle = COLORS.muted;
    for (const col of this.cols) {
      let t = "";
      if (col.type === "input") t = `input ${m.res}×${m.res}`;
      else if (col.type === "conv") t = `conv ${col.i + 1}: ${m.filters[col.i]}× ${m.kernel}×${m.kernel}`;
      else if (col.type === "pool") t = `pool → ${m.mapRes[col.i][1]}²`;
      else if (col.type === "dense") t = `dense (${m.sizes[col.l]})`;
      ctx.fillText(t, col.cx ?? col.x + col.width / 2, 16);
    }
    ctx.fillText(`output (${m.sizes.at(-1)})`, this.pos.at(-1)[0].x, 16);

    this.drawConvLinks();
    for (let l = 0; l < m.sizes.length - 1; l++) this.drawEdges(l);
    this.drawPulses();
    this.drawInput();
    this.cols.forEach((col) => {
      if (col.type === "conv") this.drawConvCol(col);
      if (col.type === "pool") this.drawPoolCol(col);
    });
    this.drawScan();
    for (let l = 1; l < m.sizes.length; l++) this.drawNeurons(l);
    this.drawOutputs();
    if (v.caption) {
      ctx.font = "12px ui-sans-serif, system-ui";
      ctx.textAlign = "center";
      ctx.fillStyle = COLORS.text;
      const r = this.cols[0].rect;
      ctx.fillText(v.caption, r.x + r.s / 2, r.y + r.s + 20);
    }
  }

  drawInput() {
    const r = this.cols[0].rect, v = this.view, res = this.model.res;
    this.ctx.fillStyle = "#000";
    this.ctx.fillRect(r.x, r.y, r.s, r.s);
    if (v.input) {
      const rows = [];
      for (let y = 0; y < res; y++) rows.push(v.input.slice(y * res, (y + 1) * res));
      if (!this.inputCanvas || this.inputSrc !== v.input) {
        this.inputCanvas = paint(rows, grey);
        this.inputSrc = v.input;
      }
      this.blit(this.inputCanvas, r, v.inputReveal);
    }
    this.drawFrame(r, false);
  }

  /** links: input → conv1, conv i → pool i (1:1), pool i → conv i+1 (kernel sums) */
  drawConvLinks() {
    const v = this.view, m = this.model, ctx = this.ctx;
    const inR = this.cols[0].rect;
    const right = (r) => ({ x: r.x + r.s, y: r.y + r.s / 2 });
    const left = (r) => ({ x: r.x, y: r.y + r.s / 2 });
    for (let i = 0; i < m.filters.length; i++) {
      const conv = this.cols.find((c) => c.type === "conv" && c.i === i);
      const pool = this.cols.find((c) => c.type === "pool" && c.i === i);
      const K = v.K[i];
      if (!K) continue;
      const mix = v.kGradMix[i] || 0;
      const G = v.Kgrad[i];
      const sums = (T) => T[0].map((_, c) => T.map((f) => f[c].flat().reduce((a, b) => a + b, 0)));
      const targets = conv.maps.map((r) => left(r.kernel ?? r));
      const sources = i === 0 ? [right(inR)] : this.cols.find((c) => c.type === "pool" && c.i === i - 1).maps.map(right);
      const Ws = sums(K); // [C][F]
      if (mix < 1) this.drawLinks(sources, targets, Ws, robustScale(Ws), [COLORS.pos, COLORS.neg], 1 - mix);
      if (mix > 0 && G) {
        const Gs = sums(G).map((r) => r.map((x) => -x)); // show the direction of change
        this.drawLinks(sources, targets, Gs, robustScale(Gs), [COLORS.up, COLORS.down], mix);
      }
      // conv → pool
      ctx.strokeStyle = "rgba(140,150,170,0.25)";
      ctx.beginPath();
      conv.maps.forEach((r, f) => {
        const a = right(r), b = left(pool.maps[f]);
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
      });
      ctx.stroke();
    }
  }

  drawMapStack(col, act, delta, reveal, deltaMix, res) {
    col.maps.forEach((r, f) => {
      this.ctx.fillStyle = "#141922";
      this.ctx.fillRect(r.x, r.y, r.s, r.s);
      if (act && reveal > 0) {
        this.blit(this.bitmap(act.v[f], heat, "heat"), r, col.type === "pool" ? reveal : 1);
        if (col.type === "conv") this.coverUnrevealed(r, res, reveal);
      }
      if (delta && deltaMix > 0) this.blit(this.bitmap(delta.v[f], signedDelta, "delta"), r, deltaMix);
      this.drawFrame(r, this.isHover(col.type, col.i, f));
    });
  }

  drawConvCol(col) {
    const v = this.view, i = col.i;
    const res = this.model.mapRes[i][0];
    this.drawMapStack(col, v.conv[i], v.convDelta[i], v.convReveal[i] ?? 0, v.convDeltaMix[i] ?? 0, res);
    // kernels of the first conv layer (one input channel → one k×k tile per filter)
    const K = v.K[i];
    if (i !== 0 || !K) return;
    const scale = kernelMax(K);
    const G = v.Kgrad[i], mix = v.kGradMix[i] || 0;
    col.maps.forEach((r, f) => {
      const k = r.kernel;
      this.blit(kernelCanvas(K[f][0], scale), k, 1);
      if (G && mix > 0) this.blit(kernelCanvas(G[f][0], 1, true), k, mix);
      this.drawFrame(k, this.isHover("conv", 0, f));
    });
  }

  drawPoolCol(col) {
    const v = this.view, i = col.i;
    this.drawMapStack(col, v.pool[i], v.poolGrad[i], v.poolReveal[i] ?? 0, v.poolDeltaMix[i] ?? 0, 0);
  }

  /** sliding window of the convolution currently being animated */
  drawScan() {
    const sc = this.view.scan;
    if (!sc || sc.t >= 1) return;
    const m = this.model, ctx = this.ctx;
    const res = m.mapRes[sc.layer][0], k = m.kernel;
    const p = Math.min(res * res - 1, Math.floor(sc.t * res * res));
    const y = Math.floor(p / res), x = p % res;
    const conv = this.cols.find((c) => c.type === "conv" && c.i === sc.layer);
    const inputs = sc.layer === 0 ? [this.cols[0].rect] : this.cols.find((c) => c.type === "pool" && c.i === sc.layer - 1).maps;
    const half = Math.floor(k / 2);
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = "rgba(255,255,255,0.95)";
    const windows = inputs.map((r) => {
      const px = r.s / res;
      const w = { x: r.x + (x - half) * px, y: r.y + (y - half) * px, s: k * px };
      ctx.fillStyle = "rgba(255,255,255,0.15)";
      ctx.fillRect(w.x, w.y, w.s, w.s);
      ctx.strokeRect(w.x, w.y, w.s, w.s);
      return w;
    });
    ctx.strokeStyle = "rgba(255,224,138,0.35)";
    ctx.lineWidth = 0.8;
    conv.maps.forEach((r, f) => {
      const px = r.s / res;
      const tx = r.x + (x + 0.5) * px, ty = r.y + (y + 0.5) * px;
      const w = windows[sc.layer === 0 ? 0 : f % windows.length];
      ctx.beginPath();
      ctx.moveTo(w.x + w.s / 2, w.y + w.s / 2);
      ctx.lineTo(tx, ty);
      ctx.stroke();
      ctx.fillStyle = "white";
      ctx.fillRect(r.x + x * px, r.y + y * px, Math.max(px, 1.5), Math.max(px, 1.5));
    });
    ctx.lineWidth = 1;
  }
}
