// Canvas renderer for the network: input image, neurons, edges, pulses and output bars.

export const COLORS = {
  pos: [255, 159, 28],
  neg: [76, 201, 240],
  act: [255, 224, 138],
  up: [61, 220, 151],
  down: [255, 77, 141],
  text: "#dfe6f0",
  muted: "#8b97a8",
};

export const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
export const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const N_BUCKETS = 10;

export function maxAbs(arr) {
  let m = 0;
  for (const v of arr) m = Math.max(m, Math.abs(v));
  return m;
}
export function maxAbs2(mat) {
  let m = 0;
  for (const row of mat) for (const v of row) m = Math.max(m, Math.abs(v));
  return m;
}
/** robust scale: ~98th percentile of |values| so a few outliers don't wash out the picture */
export function robustScale(mat) {
  const vals = [];
  for (const row of mat) for (const v of row) vals.push(Math.abs(v));
  if (!vals.length) return 1;
  vals.sort((a, b) => a - b);
  return Math.max(vals[Math.floor(vals.length * 0.98)] || 0, 1e-9);
}

export class NetView {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.model = null;
    this.view = this.emptyView();
    this.hover = null; // {layer, index}
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(canvas);
    this.resize();
  }

  destroy() {
    this.observer.disconnect();
  }

  emptyView() {
    return {
      input: null, // flat pixel array (res*res) in [0,1]
      acts: [], // per layer activations (or null)
      reveal: [], // per layer 0..1
      deltas: [], // per non-input layer δ (or null)
      deltaReveal: [], // per non-input layer 0..1
      W: [], // displayed weights per edge layer
      wScale: [], // per edge layer scale for weights
      grads: [], // per edge layer gradient (or null)
      gradMix: [], // per edge layer 0..1 : blend from weight view to gradient view
      pulses: [], // {layer, i, j, t, color, mag, back}
      pixelPulse: 0, // 0..1 progress of pixels → input neurons pulse
      label: null,
      showTarget: false,
      outputPrev: null, // optional previous probabilities for "before → after"
      caption: "",
    };
  }

  setModel(model) {
    // model: {sizes, classes, res, activation}
    this.model = model;
    this.view = this.emptyView();
    this.layout();
  }

  setWeights(W) {
    this.view.W = W;
    this.view.wScale = W.map(robustScale);
  }

  resize() {
    const dpr = window.devicePixelRatio || 1;
    const r = this.canvas.getBoundingClientRect();
    this.w = r.width;
    this.h = r.height;
    this.canvas.width = Math.round(r.width * dpr);
    this.canvas.height = Math.round(r.height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.layout();
    this.draw();
  }

  // ------------------------------------------------------------------ layout
  layout() {
    if (!this.model || !this.w) return;
    const { sizes } = this.model;
    const W = this.w, H = this.h;
    const imgSize = Math.min(H * 0.42, 190, W * 0.17);
    this.img = { x: 18, y: H / 2 - imgSize / 2, size: imgSize };
    const x0 = this.img.x + imgSize + Math.max(60, W * 0.07);
    const xL = W - 225;
    const L = sizes.length;
    const top = 34, bottom = 22;
    this.pos = [];
    this.radius = [];
    for (let l = 0; l < L; l++) {
      const n = sizes[l];
      const x = L === 1 ? x0 : x0 + ((xL - x0) * l) / (L - 1);
      const spacing = Math.min((H - top - bottom) / Math.max(n, 1), l === L - 1 ? 46 : 34);
      const total = spacing * (n - 1);
      const y0 = top + (H - top - bottom) / 2 - total / 2;
      const r = clamp(spacing * 0.36, 2, 13);
      this.radius.push(r);
      this.pos.push(Array.from({ length: n }, (_, i) => ({ x, y: y0 + i * spacing })));
    }
  }

  layerName(l) {
    const L = this.model.sizes.length;
    if (l === 0) return "input";
    if (l === L - 1) return "output";
    return `hidden ${l}`;
  }

  /** neuron under the mouse position (canvas css px) */
  hit(mx, my) {
    if (!this.pos) return null;
    let best = null, bestD = Infinity;
    this.pos.forEach((col, l) => {
      const r = this.radius[l] + 4;
      if (Math.abs(mx - col[0].x) > r) return;
      col.forEach((p, i) => {
        const d = Math.hypot(mx - p.x, my - p.y);
        if (d < r && d < bestD) { best = { layer: l, index: i }; bestD = d; }
      });
    });
    if (!best && this.img && this.model) {
      // hovering the input image selects the matching input neuron
      const { x, y, size } = this.img;
      const res = this.model.res;
      if (mx >= x && mx < x + size && my >= y && my < y + size) {
        const c = Math.floor(((mx - x) / size) * res), r = Math.floor(((my - y) / size) * res);
        best = { layer: 0, index: r * res + c };
      }
    }
    return best;
  }

  // ------------------------------------------------------------------ drawing
  draw() {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.w, this.h);
    if (!this.model || !this.pos) return;
    const v = this.view;
    const L = this.model.sizes.length;

    // layer titles
    ctx.font = "11px ui-sans-serif, system-ui";
    ctx.textAlign = "center";
    ctx.fillStyle = COLORS.muted;
    for (let l = 0; l < L; l++) {
      const n = this.model.sizes[l];
      ctx.fillText(`${this.layerName(l)} (${n})`, this.pos[l][0].x, 16);
    }
    ctx.fillText(`image ${this.model.res}×${this.model.res}`, this.img.x + this.img.size / 2, 16);

    this.drawPixelLinks();
    for (let l = 0; l < L - 1; l++) this.drawEdges(l);
    this.drawPulses();
    this.drawImage();
    for (let l = 0; l < L; l++) this.drawNeurons(l);
    this.drawOutputs();
    if (v.caption) {
      ctx.font = "12px ui-sans-serif, system-ui";
      ctx.textAlign = "left";
      ctx.fillStyle = COLORS.text;
      ctx.fillText(v.caption, this.img.x, this.img.y + this.img.size + 22);
    }
  }

  drawImage() {
    const ctx = this.ctx, { x, y, size } = this.img, res = this.model.res;
    const px = size / res;
    ctx.fillStyle = "#000";
    ctx.fillRect(x - 1, y - 1, size + 2, size + 2);
    const input = this.view.input;
    for (let r = 0; r < res; r++) {
      for (let c = 0; c < res; c++) {
        const val = input ? input[r * res + c] : 0;
        const g = Math.round(clamp(val, 0, 1) * 255);
        ctx.fillStyle = `rgb(${g},${g},${g})`;
        ctx.fillRect(x + c * px, y + r * px, px + 0.5, px + 0.5);
      }
    }
    ctx.strokeStyle = "#2a3342";
    ctx.strokeRect(x - 1, y - 1, size + 2, size + 2);
    if (this.hover && this.hover.layer === 0) {
      const r = Math.floor(this.hover.index / res), c = this.hover.index % res;
      ctx.strokeStyle = "white";
      ctx.lineWidth = 2;
      ctx.strokeRect(x + c * px, y + r * px, px, px);
      ctx.lineWidth = 1;
    }
  }

  drawPixelLinks() {
    const v = this.view;
    if (!v.input) return;
    const ctx = this.ctx, { x, y, size } = this.img, res = this.model.res, px = size / res;
    const col = this.pos[0];
    ctx.lineWidth = 0.6;
    for (let k = 0; k < col.length; k++) {
      const r = Math.floor(k / res), c = k % res;
      const sx = x + (c + 0.5) * px, sy = y + (r + 0.5) * px;
      const val = v.input[k];
      ctx.strokeStyle = `rgba(200,210,230,${0.06 + 0.3 * val})`;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(col[k].x, col[k].y);
      ctx.stroke();
      if (v.pixelPulse > 0 && v.pixelPulse < 1 && val > 0.05) {
        const t = v.pixelPulse;
        ctx.fillStyle = `rgba(255,255,255,${0.3 + 0.7 * val})`;
        ctx.beginPath();
        ctx.arc(sx + (col[k].x - sx) * t, sy + (col[k].y - sy) * t, 1.5 + 1.5 * val, 0, 7);
        ctx.fill();
      }
    }
  }

  drawEdges(l) {
    const v = this.view, ctx = this.ctx;
    const W = v.W[l];
    if (!W) return;
    const A = this.pos[l], B = this.pos[l + 1];
    const nIn = A.length, nOut = B.length;
    const density = Math.min(1, Math.pow(260 / (nIn * nOut), 0.4));
    const mix = v.gradMix[l] || 0;
    const G = v.grads[l];
    const hov = this.hover;
    const dimAll = hov ? 0.25 : 1;

    const passes = [];
    if (mix < 1) passes.push({ mat: W, scale: v.wScale[l] || 1, pos: COLORS.pos, neg: COLORS.neg, alpha: 1 - mix, sign: 1 });
    // for gradients we show the *direction of change*, i.e. −∂L/∂w
    if (mix > 0 && G) passes.push({ mat: G, scale: maxAbs2(G) || 1, pos: COLORS.down, neg: COLORS.up, alpha: mix, sign: 1 });

    for (const p of passes) {
      const paths = [[], []].map(() => Array.from({ length: N_BUCKETS }, () => new Path2D()));
      const used = [new Array(N_BUCKETS).fill(false), new Array(N_BUCKETS).fill(false)];
      for (let i = 0; i < nIn; i++) {
        const row = p.mat[i];
        const a = A[i];
        for (let j = 0; j < nOut; j++) {
          const val = row[j];
          const t = Math.min(1, Math.abs(val) / p.scale);
          if (t < 0.04) continue;
          const b = Math.min(N_BUCKETS - 1, Math.floor(t * N_BUCKETS));
          const s = val >= 0 ? 0 : 1;
          paths[s][b].moveTo(a.x, a.y);
          paths[s][b].lineTo(B[j].x, B[j].y);
          used[s][b] = true;
        }
      }
      for (let s = 0; s < 2; s++) {
        const c = s === 0 ? p.pos : p.neg;
        for (let b = 0; b < N_BUCKETS; b++) {
          if (!used[s][b]) continue;
          const t = (b + 0.5) / N_BUCKETS;
          ctx.strokeStyle = rgba(c, (0.05 + 0.75 * t * t) * density * p.alpha * dimAll + 0.02 * p.alpha);
          ctx.lineWidth = 0.4 + 2.6 * t * t;
          ctx.stroke(paths[s][b]);
        }
      }
      // highlight edges touching the hovered neuron
      if (hov && (hov.layer === l || hov.layer === l + 1)) {
        for (let i = 0; i < nIn; i++) {
          for (let j = 0; j < nOut; j++) {
            if ((hov.layer === l && hov.index !== i) || (hov.layer === l + 1 && hov.index !== j)) continue;
            const val = p.mat[i][j];
            const t = Math.min(1, Math.abs(val) / p.scale);
            ctx.strokeStyle = rgba(val >= 0 ? p.pos : p.neg, (0.25 + 0.75 * t) * p.alpha);
            ctx.lineWidth = 0.6 + 3 * t;
            ctx.beginPath();
            ctx.moveTo(A[i].x, A[i].y);
            ctx.lineTo(B[j].x, B[j].y);
            ctx.stroke();
          }
        }
      }
    }
  }

  drawPulses() {
    const ctx = this.ctx;
    for (const p of this.view.pulses) {
      const a = this.pos[p.layer][p.i], b = this.pos[p.layer + 1][p.j];
      const t = p.back ? 1 - p.t : p.t;
      if (t <= 0 || t >= 1) continue;
      const x = a.x + (b.x - a.x) * t, y = a.y + (b.y - a.y) * t;
      const r = 1.6 + 3.2 * p.mag;
      const g = ctx.createRadialGradient(x, y, 0, x, y, r * 2.6);
      g.addColorStop(0, rgba(p.color, 0.95));
      g.addColorStop(1, rgba(p.color, 0));
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(x, y, r * 2.6, 0, 7);
      ctx.fill();
    }
  }

  neuronValueColor(l, val, scale) {
    // returns fill colour for an activation value
    const L = this.model.sizes.length;
    if (l === 0) {
      const g = Math.round(clamp(val, 0, 1) * 255);
      return `rgb(${g},${g},${g})`;
    }
    if (l === L - 1) {
      const t = clamp(val, 0, 1);
      return rgba(COLORS.act, 0.12 + 0.88 * t);
    }
    const t = clamp(Math.abs(val) / scale, 0, 1);
    return rgba(val >= 0 ? COLORS.act : COLORS.neg, 0.1 + 0.9 * t);
  }

  drawNeurons(l) {
    const ctx = this.ctx, v = this.view;
    const col = this.pos[l], r = this.radius[l];
    const acts = v.acts[l];
    const reveal = v.reveal[l] ?? 0;
    const act = this.model.activation;
    let scale = 1;
    if (acts && l > 0 && (act === "relu" || act === "leaky_relu")) scale = Math.max(maxAbs(acts), 1e-6);
    const deltas = l > 0 ? v.deltas[l - 1] : null;
    const dRev = l > 0 ? v.deltaReveal[l - 1] ?? 0 : 0;
    const dScale = deltas ? Math.max(maxAbs(deltas), 1e-12) : 1;

    for (let i = 0; i < col.length; i++) {
      const { x, y } = col[i];
      ctx.beginPath();
      ctx.arc(x, y, r, 0, 7);
      ctx.fillStyle = "#141922";
      ctx.fill();
      if (acts && reveal > 0) {
        ctx.globalAlpha = reveal;
        ctx.fillStyle = this.neuronValueColor(l, acts[i], scale);
        ctx.fill();
        ctx.globalAlpha = 1;
      }
      ctx.lineWidth = 1;
      ctx.strokeStyle = r > 4 ? "#3a4558" : "transparent";
      ctx.stroke();
      if (deltas && dRev > 0) {
        const t = Math.abs(deltas[i]) / dScale;
        if (t > 0.03) {
          ctx.beginPath();
          ctx.arc(x, y, r + 1.5 + 2 * t, 0, 7);
          ctx.strokeStyle = rgba(deltas[i] > 0 ? COLORS.down : COLORS.up, dRev * (0.35 + 0.65 * t));
          ctx.lineWidth = 1 + 3.5 * t;
          ctx.stroke();
        }
      }
      if (this.hover && this.hover.layer === l && this.hover.index === i) {
        ctx.beginPath();
        ctx.arc(x, y, r + 5, 0, 7);
        ctx.strokeStyle = "white";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
    }
  }

  drawOutputs() {
    const ctx = this.ctx, v = this.view;
    const L = this.model.sizes.length;
    const col = this.pos[L - 1], r = this.radius[L - 1];
    const probs = v.acts[L - 1];
    const reveal = v.reveal[L - 1] ?? 0;
    const classes = this.model.classes;
    let pred = -1;
    if (probs && reveal > 0.99) pred = probs.indexOf(Math.max(...probs));
    const barX = col[0].x + r + 44, barW = 100;
    const fs = clamp(r * 1.25, 10, 14);
    ctx.textBaseline = "middle";
    for (let i = 0; i < col.length; i++) {
      const { y } = col[i];
      ctx.font = `${i === pred ? "bold " : ""}${fs}px ui-sans-serif, system-ui`;
      ctx.textAlign = "left";
      ctx.fillStyle = i === pred ? "#fff" : COLORS.muted;
      ctx.fillText(classes[i], col[0].x + r + 8, y);
      const bh = Math.max(4, Math.min(12, r * 0.9));
      ctx.fillStyle = "#1d2430";
      ctx.fillRect(barX, y - bh / 2, barW, bh);
      if (v.showTarget && v.label === i) {
        ctx.strokeStyle = rgba(COLORS.up, 0.9);
        ctx.setLineDash([3, 2]);
        ctx.strokeRect(barX - 0.5, y - bh / 2 - 2.5, barW + 1, bh + 5);
        ctx.setLineDash([]);
      }
      if (probs && reveal > 0) {
        const p = probs[i] * reveal;
        if (v.outputPrev) {
          ctx.fillStyle = "rgba(255,255,255,0.18)";
          ctx.fillRect(barX, y - bh / 2, barW * v.outputPrev[i], bh);
        }
        ctx.fillStyle = v.label === i ? rgba(COLORS.up, 0.95) : rgba(COLORS.act, 0.85);
        ctx.fillRect(barX, y - bh / 2, barW * p, bh);
        ctx.font = `${Math.min(fs, 12)}px ui-monospace, Menlo, monospace`;
        ctx.fillStyle = COLORS.text;
        ctx.fillText(`${(probs[i] * 100).toFixed(1)}%`, barX + barW + 6, y);
      }
      if (v.label === i) {
        ctx.font = `${Math.min(fs, 12)}px ui-sans-serif`;
        ctx.fillStyle = rgba(COLORS.up, 1);
        ctx.fillText("◀", barX + barW + 52, y);
      }
    }
    ctx.textBaseline = "alphabetic";
  }
}
