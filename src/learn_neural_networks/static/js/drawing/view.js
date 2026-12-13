// Canvas renderer for the drawing / RNN mode: the paper (with the robot arm), the inside of
// the recurrent cell at one moment, and the "memory tape" – the hidden state over time.

import { COLORS, rgba, clamp } from "../netview.js";

export const INK = { human: "#2b2b30", robot: "#1f4fd1", context: "rgba(43,43,48,0.16)", paper: "#f4efe6" };

/** surprise → colour (low = calm green, high = red), t in 0..1 */
export const heat = (t, a = 1) => `hsla(${(1 - clamp(t, 0, 1)) * 130}, 75%, 42%, ${a})`;

function quantile(arr, q) {
  const s = [...arr].filter(Number.isFinite).sort((a, b) => a - b);
  return s.length ? s[Math.min(s.length - 1, Math.floor(q * (s.length - 1)))] : 0;
}

/** probability density of the move (dx, dy) under a single-step mixture (in UNITs) */
export function density(mix, k, dx, dy) {
  const sx = mix.sx[k], sy = mix.sy[k], r = mix.rho[k];
  const zx = (dx - mix.mx[k]) / sx, zy = (dy - mix.my[k]) / sy, q = 1 - r * r;
  return Math.exp(-(zx * zx + zy * zy - 2 * r * zx * zy) / (2 * q)) / (2 * Math.PI * sx * sy * Math.sqrt(q));
}

export function mixAt(mix, t) {
  if (!mix) return null;
  return { pi: mix.pi[t], mx: mix.mx[t], my: mix.my[t], sx: mix.sx[t], sy: mix.sy[t], rho: mix.rho[t], lift: mix.lift[t] };
}

export class DrawView {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.unit = 0.012;
    this.jump = 2.5;
    this.cell = "lstm";
    this.H = 64;
    this.reset();
    this.hover = null;
    this.layout = null;
    this._tape = null; // offscreen heat map of the hidden state
  }

  reset() {
    this.v = {
      mode: "idle", // idle | step | generate | inspect | duet
      title: "",
      context: null, // strokes, drawn faintly (the whole drawing a window was cut from)
      human: [], // strokes of the person (duet)
      robot: [], // strokes the network finished earlier (duet)
      pos: null, // [[x, y]] the sequence shown on the paper
      lifted: null, // [0/1] per point: was the pen lifted to get here
      ink: [], // per point: "human" | "robot" | "context"
      reveal: 0, // how many points of `pos` are drawn (float)
      inputs: 0, // first index of the shown sequence that belongs to the network's steps (offset into pos)
      steps: 0, // number of network steps
      cursor: null, // current network step (index into steps)
      h: null, // steps × H hidden states (real values)
      c: null,
      gates: null, // {i, f, o} steps × H
      x: null, // steps × 5 inputs
      mix: null, // per step mixtures
      target: null, // per step [dx, dy, lifted] (training/inspect)
      sampled: null, // per step: the drawn move (generation)
      loss: null, // per step surprise
      lossReveal: 0,
      lossAfter: null,
      afterMix: 0,
      gNorm: null, // per step ‖dL/dh_t‖
      gReveal: 0, // fraction revealed from the right
      gH: null, // steps × H gradients (for the cell panel)
      reach: null, // memory reach curve (for the last step)
      reachMix: 0,
      colorBy: null, // null | "surprise" | neuron index
      lossRange: null, // [lo, hi] for the surprise colours (default: 5%/95% quantiles)
      arm: false,
      armPos: null,
      caption: "",
    };
    this._tape = null;
  }

  set(patch) {
    Object.assign(this.v, patch);
    if ("h" in patch) this._tape = null;
  }

  // ---------------------------------------------------------------- layout
  computeLayout() {
    const dpr = window.devicePixelRatio || 1;
    const W = this.canvas.clientWidth, H = this.canvas.clientHeight;
    if (this.canvas.width !== Math.round(W * dpr) || this.canvas.height !== Math.round(H * dpr)) {
      this.canvas.width = Math.round(W * dpr);
      this.canvas.height = Math.round(H * dpr);
    }
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const pad = 12;
    const tapeH = clamp(Math.round(H * 0.3), 140, 230);
    const P = Math.max(200, Math.min(H - tapeH - 3 * pad, W * 0.48));
    const paper = { x: pad, y: pad, w: P, h: P };
    const cell = { x: pad * 2 + P, y: pad, w: W - P - 3 * pad, h: P };
    const tape = { x: pad, y: P + pad * 2, w: W - 2 * pad, h: H - P - 3 * pad };
    this.layout = { W, H, paper, cell, tape };
    return this.layout;
  }

  toPaper(p) {
    const r = this.layout.paper;
    return [r.x + p[0] * r.w, r.y + p[1] * r.h];
  }
  fromPaper(x, y) {
    const r = this.layout.paper;
    return [(x - r.x) / r.w, (y - r.y) / r.h];
  }
  inPaper(x, y) {
    const r = this.layout?.paper;
    return r && x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h;
  }

  /** network step under the mouse in the tape → {step, neuron|null} */
  hitTape(x, y) {
    const L = this.layout, v = this.v;
    if (!L || !v.steps) return null;
    const t = L.tape, g = this.tapeGeom();
    if (x < g.x0 || x > g.x0 + g.w || y < t.y || y > t.y + t.h) return null;
    const step = clamp(Math.floor(((x - g.x0) / g.w) * g.n), 0, v.steps - 1);
    let neuron = null;
    if (y >= g.hy && y < g.hy + g.hh && this.v.h) neuron = clamp(Math.floor(((y - g.hy) / g.hh) * this.H), 0, this.H - 1);
    return { step, neuron };
  }

  // ---------------------------------------------------------------- draw
  draw() {
    const L = this.computeLayout();
    const ctx = this.ctx;
    ctx.clearRect(0, 0, L.W, L.H);
    this.drawPaper(L.paper);
    this.drawCell(L.cell);
    this.drawTape(L.tape);
  }

  // ---------------------------------------------------------------- paper
  segColor(i) {
    // colour for the segment that arrives at point i of v.pos
    const v = this.v;
    const step = i - 1 - v.inputs; // the network step whose prediction this point was
    if (v.colorBy === "surprise" && v.loss && step >= 0 && step < v.loss.length && step < v.lossReveal * v.steps) {
      return heat((v.loss[step] - this._lo) / (this._hi - this._lo || 1));
    }
    if (typeof v.colorBy === "number" && v.h) {
      const s = i - v.inputs; // hidden state after reading point i
      if (s >= 0 && s < v.h.length && s < v.reveal - v.inputs) {
        const a = clamp(v.h[s][v.colorBy], -1, 1);
        return rgba(a >= 0 ? COLORS.pos : [30, 120, 220], 0.25 + 0.75 * Math.abs(a));
      }
      return "rgba(120,120,120,0.35)";
    }
    const ink = v.ink[i] || "human";
    return INK[ink];
  }

  drawPaper(r) {
    const ctx = this.ctx, v = this.v;
    ctx.save();
    ctx.fillStyle = INK.paper;
    ctx.shadowColor = "rgba(0,0,0,0.45)";
    ctx.shadowBlur = 12;
    ctx.fillRect(r.x, r.y, r.w, r.h);
    ctx.restore();
    ctx.save();
    ctx.beginPath();
    ctx.rect(r.x, r.y, r.w, r.h);
    ctx.clip();
    if (v.context) this.strokes(v.context, INK.context, 1.4);
    if (v.human?.length) this.strokes(v.human, INK.human, 1.8);
    if (v.robot?.length) this.strokes(v.robot, INK.robot, 1.8);
    if (v.loss && v.colorBy === "surprise") {
      // a fixed range (e.g. around the typical surprise) makes different drawings comparable
      [this._lo, this._hi] = v.lossRange || [quantile(v.loss, 0.05), quantile(v.loss, 0.95)];
    }
    if (v.pos) {
      const n = Math.min(v.pos.length, Math.floor(v.reveal));
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      const wide = typeof v.colorBy === "number" || v.colorBy === "surprise";
      ctx.lineWidth = wide ? 3 : 1.8;
      for (let i = 1; i < n; i++) {
        const a = this.toPaper(v.pos[i - 1]), b = this.toPaper(v.pos[i]);
        if (v.lifted[i]) {
          // pen in the air: a faint dotted hop
          ctx.save();
          ctx.setLineDash([2, 5]);
          ctx.lineWidth = 1;
          ctx.strokeStyle = "rgba(60,60,70,0.25)";
          ctx.beginPath();
          ctx.moveTo(...a);
          ctx.lineTo(...b);
          ctx.stroke();
          ctx.restore();
          continue;
        }
        ctx.strokeStyle = this.segColor(i);
        ctx.beginPath();
        ctx.moveTo(...a);
        ctx.lineTo(...b);
        ctx.stroke();
      }
      // fractional last segment (smooth animation)
      const frac = v.reveal - Math.floor(v.reveal);
      if (n < v.pos.length && n > 0 && frac > 0 && !v.lifted[n]) {
        const a = v.pos[n - 1], b = v.pos[n];
        ctx.strokeStyle = this.segColor(n);
        ctx.beginPath();
        ctx.moveTo(...this.toPaper(a));
        ctx.lineTo(...this.toPaper([a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac]));
        ctx.stroke();
      }
      // cursor: where the pen is at the shown step, and the true next point
      if (v.cursor != null && v.steps) {
        const p = v.pos[v.inputs + v.cursor];
        if (p) {
          const [cx, cy] = this.toPaper(p);
          ctx.strokeStyle = "rgba(124,92,255,0.95)";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(cx, cy, 9, 0, 2 * Math.PI);
          ctx.stroke();
        }
      }
    }
    if (v.arm && v.armPos) this.drawArm(r, v.armPos);
    ctx.restore();
    if (v.caption) {
      ctx.font = "11px ui-sans-serif";
      ctx.fillStyle = "rgba(40,40,46,0.75)";
      ctx.textAlign = "left";
      ctx.fillText(v.caption, r.x + 8, r.y + r.h - 8);
    }
  }

  strokes(strokes, color, width) {
    const ctx = this.ctx;
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (const s of strokes) {
      if (!s.length) continue;
      ctx.beginPath();
      ctx.moveTo(...this.toPaper(s[0]));
      for (const p of s.slice(1)) ctx.lineTo(...this.toPaper(p));
      if (s.length === 1) ctx.lineTo(this.toPaper(s[0])[0] + 0.5, this.toPaper(s[0])[1]);
      ctx.stroke();
    }
  }

  drawArm(r, p) {
    // a two-segment arm mounted above the paper (inverse kinematics)
    const ctx = this.ctx;
    const base = [r.x + r.w * 0.5, r.y - r.h * 0.08];
    const [tx, ty] = this.toPaper(p);
    const L1 = r.w * 0.62, L2 = r.w * 0.62;
    const dx = tx - base[0], dy = ty - base[1];
    const d = Math.min(Math.hypot(dx, dy), L1 + L2 - 1);
    const a = Math.atan2(dy, dx);
    const k = Math.acos(clamp((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1));
    const side = tx < base[0] ? 1 : -1;
    const elbow = [base[0] + L1 * Math.cos(a + side * k), base[1] + L1 * Math.sin(a + side * k)];
    ctx.save();
    ctx.lineCap = "round";
    ctx.strokeStyle = "rgba(70,78,92,0.55)";
    ctx.lineWidth = 9;
    ctx.beginPath();
    ctx.moveTo(...base);
    ctx.lineTo(...elbow);
    ctx.lineTo(tx, ty);
    ctx.stroke();
    ctx.strokeStyle = "rgba(200,206,216,0.55)";
    ctx.lineWidth = 3;
    ctx.stroke();
    for (const [x, y, rad] of [[...elbow, 6], [tx, ty, 4]]) {
      ctx.fillStyle = "rgba(70,78,92,0.8)";
      ctx.beginPath();
      ctx.arc(x, y, rad, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.fillStyle = INK.robot;
    ctx.beginPath();
    ctx.arc(tx, ty, 2.2, 0, 2 * Math.PI);
    ctx.fill();
    ctx.restore();
  }

  // ---------------------------------------------------------------- inside the cell
  drawCell(r) {
    const ctx = this.ctx, v = this.v;
    ctx.fillStyle = "#0b0e14";
    ctx.beginPath();
    ctx.roundRect(r.x, r.y, r.w, r.h, 8);
    ctx.fill();
    ctx.font = "12px ui-sans-serif";
    ctx.textAlign = "left";
    ctx.fillStyle = COLORS.muted;
    const t = v.cursor;
    if (t == null || !v.h || !v.steps) {
      ctx.fillText("inside the network", r.x + 10, r.y + 18);
      ctx.fillStyle = "#5d6878";
      const lines = v.mode === "idle"
        ? ["Animate a training step, let the network draw,", "or draw on the paper yourself."]
        : [];
      lines.forEach((s, i) => ctx.fillText(s, r.x + 10, r.y + 44 + i * 16));
      return;
    }
    ctx.fillText(`inside the ${this.cell === "lstm" ? "LSTM" : "simple RNN"} – step ${t + 1} of ${v.steps}`, r.x + 10, r.y + 18);

    const top = r.y + 34;
    const avail = r.w - 20;
    const grid = Math.max(6, Math.ceil(Math.sqrt(this.H)));
    const cellSz = clamp(Math.floor(Math.min(avail * 0.2, r.h * 0.36) / grid), 3, 12);
    const gw = cellSz * grid;
    // positions: input | h_{t-1} | cell | h_t
    const colIn = r.x + 12;
    const inW = 46;
    const colPrev = colIn + inW + 26;
    const colCell = colPrev + gw + 26;
    const cellW = Math.max(70, Math.min(130, avail - (colCell - r.x) - gw - 40));
    const colNow = colCell + cellW + 26;
    const midY = top + 30 + gw / 2;

    // input x_t
    const x = v.x?.[t];
    const labels = ["dx", "dy", "lift", "x", "y"];
    ctx.font = "10px ui-sans-serif";
    ctx.fillStyle = COLORS.muted;
    ctx.textAlign = "center";
    ctx.fillText("input x", colIn + inW / 2, top + 14);
    if (x) {
      const bh = Math.min(16, (gw + 10) / 5 - 3);
      labels.forEach((lab, i) => {
        const y = top + 22 + i * (bh + 3);
        const val = x[i];
        const c = val >= 0 ? COLORS.pos : COLORS.neg;
        ctx.fillStyle = rgba(c, 0.15 + 0.85 * clamp(Math.abs(val) / (i === 2 ? 1 : 1.5), 0, 1));
        ctx.fillRect(colIn + 22, y, inW - 22, bh);
        ctx.fillStyle = COLORS.muted;
        ctx.textAlign = "right";
        ctx.fillText(lab, colIn + 19, y + bh / 2 + 3);
      });
    }
    // h_{t-1}, h_t
    const prev = t > 0 ? v.h[t - 1] : null;
    const now = v.h[t];
    this.hGrid(colPrev, top + 22, cellSz, grid, prev, "memory before  h(t−1)", null);
    const g = v.gH && v.gReveal > 0 && (v.steps - t) / v.steps <= v.gReveal + 1e-9 ? v.gH[t] : null;
    this.hGrid(colNow, top + 22, cellSz, grid, now, "memory after  h(t)", g);

    // arrows
    const arrow = (x0, y0, x1, y1, col = "#5d6878") => {
      ctx.strokeStyle = col;
      ctx.fillStyle = col;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
      const a = Math.atan2(y1 - y0, x1 - x0);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x1 - 7 * Math.cos(a - 0.4), y1 - 7 * Math.sin(a - 0.4));
      ctx.lineTo(x1 - 7 * Math.cos(a + 0.4), y1 - 7 * Math.sin(a + 0.4));
      ctx.fill();
    };
    arrow(colIn + inW + 4, midY, colCell - 4, midY);
    arrow(colPrev + gw + 2, top + 22 + gw * 0.25, colCell - 4, midY - 8);
    arrow(colCell + cellW + 4, midY, colNow - 4, midY);
    // the recurrent loop: h_t becomes h_{t-1} of the next step
    ctx.strokeStyle = "rgba(124,92,255,0.8)";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    const ly = top + 22 + gw + 26;
    ctx.beginPath();
    ctx.moveTo(colNow + gw / 2, top + 22 + gw + 14);
    ctx.lineTo(colNow + gw / 2, ly);
    ctx.lineTo(colPrev + gw / 2, ly);
    ctx.stroke();
    ctx.setLineDash([]);
    arrow(colPrev + gw / 2, ly, colPrev + gw / 2, top + 22 + gw + 14, "rgba(124,92,255,0.8)");
    ctx.fillStyle = "rgba(160,140,255,0.95)";
    ctx.font = "10.5px ui-sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("↺ the memory is passed on to the next step", (colPrev + colNow + gw) / 2, ly + 13);

    // the cell box
    const cy = top + 22, ch = gw;
    ctx.fillStyle = "#1d2430";
    ctx.strokeStyle = "#7c5cff";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(colCell, cy, cellW, ch, 8);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = COLORS.text;
    ctx.font = "bold 11px ui-sans-serif";
    ctx.fillText(this.cell === "lstm" ? "LSTM cell" : "RNN cell", colCell + cellW / 2, cy + 14);
    ctx.font = "10px ui-sans-serif";
    if (this.cell === "lstm" && v.gates) {
      const names = [["f", "keep"], ["i", "write"], ["o", "show"]];
      const bw = cellW - 20, bh = Math.min(12, (ch - 30) / 3 - 10);
      names.forEach(([k, lab], j) => {
        const vals = v.gates[k][t];
        const m = vals.reduce((a, b) => a + b, 0) / vals.length;
        const y = cy + 24 + j * (bh + 13);
        ctx.fillStyle = COLORS.muted;
        ctx.textAlign = "left";
        ctx.fillText(`${lab} ${(m * 100).toFixed(0)}%`, colCell + 10, y + 8);
        ctx.fillStyle = "#0b0e14";
        ctx.fillRect(colCell + 10, y + 11, bw, bh);
        // one thin bar per neuron
        const wpx = bw / vals.length;
        vals.forEach((g2, i) => {
          ctx.fillStyle = rgba(COLORS.act, 0.15 + 0.85 * g2);
          ctx.fillRect(colCell + 10 + i * wpx, y + 11 + bh * (1 - g2), Math.max(1, wpx - 0.3), bh * g2);
        });
      });
    } else {
      ctx.fillStyle = COLORS.muted;
      ctx.textAlign = "center";
      ctx.fillText("h(t) = tanh(", colCell + cellW / 2, cy + ch / 2 - 4);
      ctx.fillText("x·Wx + h(t−1)·Wh + b)", colCell + cellW / 2, cy + ch / 2 + 10);
    }

    // prediction zoom
    const zy = ly + 26;
    const zs = Math.max(80, Math.min(r.y + r.h - zy - 10, r.w * 0.42));
    const zx = r.x + 12;
    const mix = mixAt(v.mix, t);
    this.drawGuess(zx, zy, zs, mix, v.target?.[t], v.sampled?.[t]);
    // text next to it
    const tx = zx + zs + 14;
    ctx.textAlign = "left";
    ctx.font = "11.5px ui-sans-serif";
    let y = zy + 12;
    const line = (s, col = COLORS.text) => {
      ctx.fillStyle = col;
      ctx.fillText(s, tx, y);
      y += 16;
    };
    line("guess for the next pen step", COLORS.muted);
    if (mix) {
      line(`pen down: ${(100 * (1 - mix.lift)).toFixed(1)}%   lift: ${(100 * mix.lift).toFixed(1)}%`);
      const k = mix.pi.indexOf(Math.max(...mix.pi));
      line(`strongest bump: ${(mix.pi[k] * 100).toFixed(0)}% weight`, COLORS.muted);
    }
    const tg = v.target?.[t];
    if (tg) {
      const jump = Math.hypot(tg[0], tg[1]);
      line(tg[2] ? `really: pen lifted, jump of ${jump.toFixed(0)} steps` : "really: ✕ (pen stays down)", "#ff8a8a");
    }
    if (v.loss && v.lossReveal > 0 && t < v.lossReveal * v.steps) {
      line(`surprise: ${v.loss[t].toFixed(2)}`, heat((v.loss[t] - quantile(v.loss, 0.05)) / (quantile(v.loss, 0.95) - quantile(v.loss, 0.05) || 1)));
      if (v.lossAfter && v.afterMix > 0) line(`after the update: ${v.lossAfter[t].toFixed(2)}`, "#3ddc97");
    }
    if (v.sampled?.[t]) {
      const s = v.sampled[t];
      line(s[2] ? "drawn: pen lifted (jump)" : "drawn: one step with the pen down", "#8fb0ff");
    }
  }

  hGrid(x, y, sz, grid, vals, label, grads) {
    const ctx = this.ctx;
    ctx.fillStyle = COLORS.muted;
    ctx.font = "10px ui-sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(label, x, y - 8);
    for (let i = 0; i < grid * grid; i++) {
      const cx = x + (i % grid) * sz, cy = y + Math.floor(i / grid) * sz;
      if (i >= this.H) continue;
      let col = "#141923";
      if (grads) {
        const gv = grads[i] / (this._gScale || 1);
        col = rgba(gv >= 0 ? COLORS.down : COLORS.up, clamp(Math.abs(gv), 0.05, 1));
      } else if (vals) {
        const a = clamp(vals[i], -1, 1);
        col = rgba(a >= 0 ? COLORS.pos : COLORS.neg, 0.08 + 0.92 * Math.abs(a));
      }
      ctx.fillStyle = col;
      ctx.fillRect(cx, cy, sz - 1, sz - 1);
      if (typeof this.v.colorBy === "number" && this.v.colorBy === i) {
        ctx.strokeStyle = "white";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(cx - 0.5, cy - 0.5, sz, sz);
      }
    }
  }

  drawGuess(x, y, s, mix, target, sampled) {
    const ctx = this.ctx;
    const R = 3.5; // units shown in each direction
    ctx.fillStyle = INK.paper;
    ctx.fillRect(x, y, s, s);
    if (mix) {
      const n = 44;
      const img = ctx.createImageData(n, n);
      const vals = new Float32Array(n * n);
      let max = 0;
      for (let j = 0; j < n; j++) {
        for (let i = 0; i < n; i++) {
          const dx = -R + ((i + 0.5) / n) * 2 * R, dy = -R + ((j + 0.5) / n) * 2 * R;
          let p = 0;
          for (let k = 0; k < mix.pi.length; k++) p += mix.pi[k] * density(mix, k, dx, dy);
          vals[j * n + i] = p;
          max = Math.max(max, p);
        }
      }
      for (let i = 0; i < n * n; i++) {
        const a = Math.pow(vals[i] / (max || 1), 0.6);
        img.data[4 * i] = 31;
        img.data[4 * i + 1] = 79;
        img.data[4 * i + 2] = 209;
        img.data[4 * i + 3] = Math.round(220 * a);
      }
      const off = new OffscreenCanvas(n, n);
      off.getContext("2d").putImageData(img, 0, 0);
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(off, x, y, s, s);
      ctx.restore();
    }
    // grid: one square = one pen step
    ctx.strokeStyle = "rgba(0,0,0,0.08)";
    ctx.lineWidth = 1;
    for (let k = -3; k <= 3; k++) {
      const px = x + ((k + R) / (2 * R)) * s;
      ctx.beginPath();
      ctx.moveTo(px, y);
      ctx.lineTo(px, y + s);
      ctx.moveTo(x, y + ((k + R) / (2 * R)) * s);
      ctx.lineTo(x + s, y + ((k + R) / (2 * R)) * s);
      ctx.stroke();
    }
    const P = (dx, dy) => [x + ((clamp(dx, -R, R) + R) / (2 * R)) * s, y + ((clamp(dy, -R, R) + R) / (2 * R)) * s];
    // pen
    ctx.fillStyle = "#222";
    ctx.beginPath();
    ctx.arc(...P(0, 0), 3, 0, 2 * Math.PI);
    ctx.fill();
    const mark = (d, col, label) => {
      const far = Math.abs(d[0]) > R || Math.abs(d[1]) > R;
      const [px, py] = P(d[0], d[1]);
      ctx.strokeStyle = col;
      ctx.lineWidth = 2;
      ctx.beginPath();
      if (far) {
        // a jump: arrow to the edge
        const a = Math.atan2(d[1], d[0]);
        ctx.moveTo(...P(0, 0));
        ctx.lineTo(px, py);
        ctx.stroke();
        ctx.fillStyle = col;
        ctx.font = "10px ui-sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(`${label} jump →`, clamp(px - 30 * Math.cos(a), x + 30, x + s - 30), clamp(py - 12 * Math.sin(a) - 4, y + 10, y + s - 4));
      } else {
        ctx.moveTo(px - 5, py - 5);
        ctx.lineTo(px + 5, py + 5);
        ctx.moveTo(px + 5, py - 5);
        ctx.lineTo(px - 5, py + 5);
        ctx.stroke();
      }
    };
    if (target) mark(target, "#d62828", "real");
    if (sampled) mark(sampled, "#1f4fd1", "");
    ctx.strokeStyle = "#2a3342";
    ctx.strokeRect(x, y, s, s);
    ctx.fillStyle = COLORS.muted;
    ctx.font = "10px ui-sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("zoom: 1 square = 1 pen step", x, y + s + 12);
  }

  // ---------------------------------------------------------------- memory tape
  tapeGeom() {
    const t = this.layout.tape, v = this.v;
    const x0 = t.x + 96;
    const w = t.w - 104;
    const n = Math.max(v.steps, 1);
    const rows = { lossH: 26, gH: 26 };
    const hy = t.y + 20;
    const hh = Math.max(40, t.h - 20 - rows.lossH - rows.gH - 24);
    return { x0, w, n, hy, hh, ly: hy + hh + 6, lh: rows.lossH, gy: hy + hh + 12 + rows.lossH, gh: rows.gH };
  }

  tapeImage() {
    const v = this.v;
    if (this._tape || !v.h) return this._tape;
    const n = v.h.length, H = this.H;
    const off = new OffscreenCanvas(Math.max(n, 1), H);
    const ctx = off.getContext("2d");
    const img = ctx.createImageData(Math.max(n, 1), H);
    for (let t = 0; t < n; t++) {
      for (let k = 0; k < H; k++) {
        const a = clamp(v.h[t][k], -1, 1);
        const c = a >= 0 ? COLORS.pos : COLORS.neg;
        const o = 4 * (k * n + t);
        const m = 0.1 + 0.9 * Math.abs(a);
        img.data[o] = 11 + (c[0] - 11) * m;
        img.data[o + 1] = 14 + (c[1] - 14) * m;
        img.data[o + 2] = 20 + (c[2] - 20) * m;
        img.data[o + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    this._tape = off;
    return off;
  }

  drawTape(r) {
    const ctx = this.ctx, v = this.v;
    ctx.fillStyle = "#0b0e14";
    ctx.beginPath();
    ctx.roundRect(r.x, r.y, r.w, r.h, 8);
    ctx.fill();
    ctx.font = "11px ui-sans-serif";
    ctx.textAlign = "left";
    ctx.fillStyle = COLORS.muted;
    if (!v.steps || !v.h) {
      ctx.fillText("memory tape – the hidden state h at every step will appear here", r.x + 10, r.y + 16);
      return;
    }
    const g = this.tapeGeom();
    const shown = clamp(v.reveal - v.inputs, 0, v.steps);
    ctx.fillText(`memory tape: the ${this.H} numbers of h after each pen step (time →)`, r.x + 10, r.y + 14);
    // row labels
    ctx.textAlign = "right";
    ctx.fillText("memory h", g.x0 - 8, g.hy + g.hh / 2);
    ctx.fillText(`${this.H} neurons`, g.x0 - 8, g.hy + g.hh / 2 + 13);
    const img = this.tapeImage();
    if (img && shown > 0) {
      const cols = Math.min(v.h.length, Math.ceil(shown));
      ctx.save();
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(img, 0, 0, cols, this.H, g.x0, g.hy, (cols / g.n) * g.w, g.hh);
      ctx.restore();
    }
    ctx.strokeStyle = "#2a3342";
    ctx.strokeRect(g.x0 - 0.5, g.hy - 0.5, g.w + 1, g.hh + 1);
    // pen lifts as small marks above the tape
    if (v.lifted) {
      ctx.fillStyle = "rgba(255,224,138,0.9)";
      for (let t = 0; t < Math.min(shown, v.steps); t++) {
        if (v.lifted[v.inputs + t]) ctx.fillRect(g.x0 + (t / g.n) * g.w, g.hy - 5, Math.max(1.5, g.w / g.n), 4);
      }
    }
    // surprise
    ctx.fillStyle = COLORS.muted;
    ctx.fillText("surprise", g.x0 - 8, g.ly + g.lh / 2 + 3);
    if (v.loss && v.lossReveal > 0) {
      const lo = quantile(v.loss, 0.02), hi = quantile(v.loss, 0.98);
      const upto = Math.floor(v.lossReveal * v.steps);
      for (let t = 0; t < upto; t++) {
        const a = clamp((v.loss[t] - lo) / (hi - lo || 1), 0, 1);
        ctx.fillStyle = heat(a);
        const bh = 3 + a * (g.lh - 3);
        ctx.fillRect(g.x0 + (t / g.n) * g.w, g.ly + g.lh - bh, Math.max(1, g.w / g.n - 0.5), bh);
        if (v.lossAfter && v.afterMix > 0) {
          const b = clamp((v.lossAfter[t] - lo) / (hi - lo || 1), 0, 1);
          ctx.fillStyle = `rgba(255,255,255,${0.8 * v.afterMix})`;
          ctx.fillRect(g.x0 + (t / g.n) * g.w, g.ly + g.lh - (3 + b * (g.lh - 3)), Math.max(1, g.w / g.n - 0.5), 1.5);
        }
      }
    }
    // gradient flowing back in time
    ctx.fillStyle = COLORS.muted;
    ctx.fillText("error flowing back", g.x0 - 8, g.gy + g.gh / 2 + 3);
    if (v.gNorm && v.gReveal > 0) {
      const max = Math.max(...v.gNorm) || 1;
      const from = Math.floor((1 - v.gReveal) * v.steps);
      for (let t = from; t < v.steps; t++) {
        const a = Math.sqrt(v.gNorm[t] / max);
        ctx.fillStyle = rgba(COLORS.down, 0.3 + 0.7 * a);
        const bh = 2 + a * (g.gh - 2);
        ctx.fillRect(g.x0 + (t / g.n) * g.w, g.gy + g.gh - bh, Math.max(1, g.w / g.n - 0.5), bh);
      }
    }
    // memory reach: how strongly the last prediction's error reaches back to each step
    if (v.reach && v.reachMix > 0) {
      const max = Math.max(...v.reach) || 1;
      ctx.strokeStyle = `rgba(255,224,138,${v.reachMix})`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      v.reach.forEach((val, t) => {
        const px = g.x0 + ((t + 0.5) / g.n) * g.w;
        const py = g.gy + g.gh - (Math.log10(Math.max(val / max, 1e-4)) / 4 + 1) * (g.gh + g.lh + 6);
        if (t === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }
    // cursor
    if (v.cursor != null) {
      const px = g.x0 + ((v.cursor + 0.5) / g.n) * g.w;
      ctx.strokeStyle = "rgba(124,92,255,0.95)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(px, g.hy - 6);
      ctx.lineTo(px, g.gy + g.gh + 2);
      ctx.stroke();
    }
    if (typeof v.colorBy === "number") {
      const py = g.hy + ((v.colorBy + 0.5) / this.H) * g.hh;
      ctx.strokeStyle = "white";
      ctx.lineWidth = 1;
      ctx.strokeRect(g.x0 - 1, py - g.hh / this.H / 2 - 1, g.w + 2, g.hh / this.H + 2);
      ctx.fillStyle = "white";
      ctx.textAlign = "right";
      ctx.fillText(`neuron ${v.colorBy}`, g.x0 - 8, g.hy + 12);
    }
  }
}
