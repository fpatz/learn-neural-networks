// Canvas renderer for the transformer: one column per character position, layers stacked
// bottom (input) → top (next-character prediction). Each position's vector in the
// residual stream is drawn as a small block of d coloured cells.

import { COLORS, rgba, clamp } from "../netview.js";

export const HEAD_COLORS = [[255, 159, 28], [76, 201, 240], [199, 125, 255], [61, 220, 151]];
const showChar = (c) => (c === "." ? "·" : c);

export class TextView {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.model = null;
    this.view = this.emptyView();
    this.hover = null;
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(canvas);
    this.resize();
  }

  emptyView() {
    return {
      tokens: [], targets: null, probs: null, lossPos: null,
      x0: null, xAtt: [], xMlp: [], att: [],
      gX0: null, gAttRes: [], gMlpRes: [], gAtt: [],
      tokReveal: 0, // number of visible input characters (float)
      colLimit: 99, // only columns < colLimit show computed values (generation)
      embReveal: 0, attReveal: [], attResReveal: [], mlpReveal: [], outReveal: 0,
      showTargets: false, lossReveal: 0,
      gOut: 0, gRows: {}, // backward reveal per row key ("mlp1", "att1", …, "emb")
      gAttMix: [],
      focus: null, // query position whose attention lines are emphasised
      outPrev: null, // probabilities before the weight update
      sampled: null, // {pos} – the character just sampled during generation
      caption: "",
    };
  }

  setModel(model) {
    this.model = model; // {d, heads, layers, context, chars}
    this.view = this.emptyView();
    this.layout();
    this.draw();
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
    const { context: T, layers: L, d } = this.model;
    const left = 128, right = 14, top = 12, bottom = 8;
    this.colW = (this.w - left - right) / T;
    this.x0 = left;
    const outH = 118, tokH = 34;
    const avail = this.h - top - bottom - outH - tokH;
    // units: embedding block 1 + per layer (attention band 1.8, block 1, mlp band 0.5, block 1)
    const unit = avail / (1.25 + L * 4.3);
    this.blockH = clamp(unit * 0.95, 16, 40);
    this.rows = {};
    let y = this.h - bottom - tokH;
    this.rows.tokens = { y, h: tokH };
    y -= unit * 1.25;
    this.rows.emb = { y: y + (unit * 1.25 - this.blockH) / 2, h: this.blockH };
    for (let l = 0; l < L; l++) {
      const att = { y: y - unit * 1.8, h: unit * 1.8 };
      y -= unit * 1.8;
      this.rows[`attBand${l}`] = att;
      y -= unit;
      this.rows[`att${l}`] = { y: y + (unit - this.blockH) / 2, h: this.blockH };
      y -= unit * 0.5;
      this.rows[`mlpBand${l}`] = { y, h: unit * 0.5 };
      y -= unit;
      this.rows[`mlp${l}`] = { y: y + (unit - this.blockH) / 2, h: this.blockH };
    }
    this.rows.out = { y: top, h: y - top - 4 };
    // block cell grid
    this.gridRows = d <= 16 ? 2 : 4;
    this.gridCols = Math.ceil(d / this.gridRows);
    this.blockW = Math.min(this.colW * 0.86, this.gridCols * 7);
  }

  cx(i) {
    return this.x0 + (i + 0.5) * this.colW;
  }

  hit(mx, my) {
    if (!this.model) return null;
    const i = Math.floor((mx - this.x0) / this.colW);
    if (i < 0 || i >= this.model.context || i >= this.view.tokens.length) return null;
    for (const [key, r] of Object.entries(this.rows)) {
      if (my >= r.y && my <= r.y + r.h) return { pos: i, row: key };
    }
    return { pos: i, row: null };
  }

  // ------------------------------------------------------------------ draw
  draw() {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.w, this.h);
    if (!this.model) return;
    const v = this.view, L = this.model.layers;
    this.drawLabels();
    this.drawResidualLines();
    this.drawTokens();
    this.drawBlock("emb", v.x0, v.embReveal, v.gX0, v.gRows.emb);
    for (let l = 0; l < L; l++) {
      this.drawAttention(l);
      this.drawBlock(`att${l}`, v.xAtt[l], v.attResReveal[l] ?? 0, v.gAttRes[l], v.gRows[`att${l}`]);
      this.drawMlpBand(l);
      this.drawBlock(`mlp${l}`, v.xMlp[l], v.mlpReveal[l] ?? 0, v.gMlpRes[l], v.gRows[`mlp${l}`]);
    }
    this.drawOutputs();
  }

  drawLabels() {
    const ctx = this.ctx, L = this.model.layers;
    ctx.font = "11px ui-sans-serif, system-ui";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillStyle = COLORS.muted;
    const label = (key, text) => {
      const r = this.rows[key];
      ctx.fillText(text, this.x0 - 10, r.y + r.h / 2);
    };
    label("tokens", "input");
    label("emb", "embedding + pos");
    for (let l = 0; l < L; l++) {
      label(`attBand${l}`, `L${l + 1} attention`);
      label(`att${l}`, "  + attention");
      label(`mlpBand${l}`, `L${l + 1} MLP`);
      label(`mlp${l}`, "  + MLP");
    }
    const o = this.rows.out;
    ctx.fillText("next character", this.x0 - 10, o.y + 22);
    ctx.textBaseline = "alphabetic";
  }

  visibleCols() {
    const v = this.view;
    return Math.min(v.tokens.length, Math.ceil(v.tokReveal - 1e-6), v.colLimit);
  }

  drawResidualLines() {
    const ctx = this.ctx, n = this.visibleCols();
    const top = this.rows[`mlp${this.model.layers - 1}`].y;
    const bottom = this.rows.emb.y + this.rows.emb.h;
    ctx.strokeStyle = "rgba(140,150,170,0.22)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      ctx.moveTo(this.cx(i), bottom);
      ctx.lineTo(this.cx(i), top);
    }
    ctx.stroke();
    ctx.lineWidth = 1;
  }

  drawTokens() {
    const ctx = this.ctx, v = this.view, r = this.rows.tokens;
    const chars = this.model.chars;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (let i = 0; i < this.model.context; i++) {
      const x = this.cx(i) - this.colW * 0.4, w = this.colW * 0.8;
      const vis = clamp(v.tokReveal - i, 0, 1);
      ctx.fillStyle = "#141922";
      ctx.fillRect(x, r.y + 4, w, r.h - 8);
      if (i < v.tokens.length && vis > 0) {
        const sampled = v.sampled && v.sampled.pos === i;
        ctx.globalAlpha = vis;
        ctx.fillStyle = sampled ? "rgba(61,220,151,0.35)" : "#1d2430";
        ctx.fillRect(x, r.y + 4, w, r.h - 8);
        ctx.fillStyle = "#fff";
        ctx.font = `bold ${Math.min(18, this.colW * 0.45)}px ui-monospace, Menlo, monospace`;
        ctx.fillText(showChar(chars[v.tokens[i]]), this.cx(i), r.y + r.h / 2 + 1);
        ctx.globalAlpha = 1;
      }
      ctx.strokeStyle = this.hover && this.hover.pos === i ? "white" : "#2a3342";
      ctx.strokeRect(x, r.y + 4, w, r.h - 8);
    }
    ctx.textBaseline = "alphabetic";
  }

  /** one residual-stream vector per position, d cells */
  drawBlock(key, data, reveal, grad, gradMix) {
    const ctx = this.ctx, r = this.rows[key];
    const n = this.visibleCols();
    const rows = this.gridRows, cols = this.gridCols;
    const cw = this.blockW / cols, ch = r.h / rows;
    for (let i = 0; i < this.model.context; i++) {
      const bx = this.cx(i) - this.blockW / 2;
      ctx.fillStyle = "#11151d";
      ctx.fillRect(bx, r.y, this.blockW, r.h);
      if (i >= n) continue;
      const vec = data?.v?.[i];
      if (vec && reveal > 0) {
        ctx.globalAlpha = reveal;
        for (let k = 0; k < vec.length; k++) {
          const t = vec[k];
          const a = Math.pow(Math.min(1, Math.abs(t)), 0.6);
          ctx.fillStyle = rgba(t >= 0 ? COLORS.pos : COLORS.neg, 0.08 + 0.92 * a);
          ctx.fillRect(bx + (k % cols) * cw, r.y + Math.floor(k / cols) * ch, cw - 0.4, ch - 0.4);
        }
        ctx.globalAlpha = 1;
      }
      const g = grad?.v?.[i];
      if (g && gradMix > 0) {
        for (let k = 0; k < g.length; k++) {
          const t = g[k];
          const a = Math.pow(Math.min(1, Math.abs(t)), 0.6);
          // ∂L/∂x > 0: this value should go down (pink); < 0: up (green)
          ctx.fillStyle = rgba(t > 0 ? COLORS.down : COLORS.up, (0.1 + 0.9 * a) * gradMix);
          ctx.fillRect(bx + (k % cols) * cw, r.y + Math.floor(k / cols) * ch, cw - 0.4, ch - 0.4);
        }
      }
      if (this.hover && this.hover.pos === i && this.hover.row === key) {
        ctx.strokeStyle = "white";
        ctx.strokeRect(bx - 1, r.y - 1, this.blockW + 2, r.h + 2);
      }
    }
  }

  drawAttention(l) {
    const v = this.view, ctx = this.ctx;
    const band = this.rows[`attBand${l}`];
    const below = l === 0 ? this.rows.emb : this.rows[`mlp${l - 1}`];
    const above = this.rows[`att${l}`];
    const A = v.att[l], reveal = v.attReveal[l] ?? 0;
    const n = this.visibleCols();
    if (!A || reveal <= 0) return;
    const H = A.length;
    const G = v.gAtt[l], gmix = v.gAttMix[l] ?? 0;
    const focus = v.focus ?? (this.hover ? this.hover.pos : null);
    const y0 = below.y - 1, y1 = above.y + above.h + 1;
    const spread = Math.min(this.colW * 0.5, 22);
    for (let hd = 0; hd < H; hd++) {
      const off = H > 1 ? (hd / (H - 1) - 0.5) * spread : 0;
      for (let i = 0; i < n; i++) {
        const dim = focus != null && focus !== i ? 0.12 : 1;
        for (let j = 0; j <= i; j++) {
          const w = A[hd][i][j];
          if (w < 0.04) continue;
          let color = HEAD_COLORS[hd % 4], alpha = w * reveal * dim * (focus == null ? 0.55 : 0.95);
          if (G && gmix > 0) {
            const g = G.v[hd][i][j];
            color = g > 0 ? COLORS.down : COLORS.up;
            alpha = Math.min(1, Math.abs(g) * 1.5 + 0.05) * gmix * dim;
          }
          ctx.strokeStyle = rgba(color, Math.min(1, alpha));
          ctx.lineWidth = 0.6 + 3 * w * (focus === i ? 1.3 : 1);
          const xs = this.cx(j) + off, xe = this.cx(i) + off;
          // grow from the key (bottom) towards the query (top)
          const t = reveal;
          ctx.beginPath();
          ctx.moveTo(xs, y0);
          ctx.bezierCurveTo(xs, y0 - band.h * 0.5, xe, y1 + band.h * 0.5, xs + (xe - xs) * t, y0 + (y1 - y0) * t);
          ctx.stroke();
        }
      }
    }
    ctx.lineWidth = 1;
  }

  drawMlpBand(l) {
    const ctx = this.ctx, r = this.rows[`mlpBand${l}`], v = this.view;
    const rev = v.mlpReveal[l] ?? 0, n = this.visibleCols();
    if (rev <= 0) return;
    ctx.fillStyle = `rgba(255,224,138,${0.5 * rev})`;
    for (let i = 0; i < n; i++) {
      const x = this.cx(i);
      ctx.beginPath();
      ctx.moveTo(x - 4, r.y + r.h * 0.7);
      ctx.lineTo(x + 4, r.y + r.h * 0.7);
      ctx.lineTo(x, r.y + r.h * 0.25);
      ctx.fill();
    }
  }

  drawOutputs() {
    const ctx = this.ctx, v = this.view, r = this.rows.out, chars = this.model.chars;
    const n = this.visibleCols();
    if (!v.probs || v.outReveal <= 0) return;
    const barMax = this.colW * 0.62;
    const fs = Math.min(12, this.colW * 0.3);
    for (let i = 0; i < n; i++) {
      const p = v.probs[i];
      if (!p) continue;
      const order = p.map((x, k) => [x, k]).sort((a, b) => b[0] - a[0]).slice(0, 4);
      const x = this.cx(i) - this.colW * 0.45;
      ctx.globalAlpha = v.outReveal;
      ctx.font = `${fs}px ui-monospace, Menlo, monospace`;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      const tgt = v.showTargets && v.targets ? v.targets[i] : null;
      const sampledHere = v.sampled && v.sampled.pos === i + 1 ? v.tokens[i + 1] : null;
      order.forEach(([prob, k], rank) => {
        const y = r.y + 12 + rank * 15;
        const isT = k === tgt || k === sampledHere;
        ctx.fillStyle = isT ? "#3ddc97" : rank === 0 ? "#fff" : COLORS.muted;
        ctx.fillText(showChar(chars[k]), x, y);
        if (v.outPrev?.[i]) {
          ctx.fillStyle = "rgba(255,255,255,0.18)";
          ctx.fillRect(x + fs, y - 4, barMax * v.outPrev[i][k], 8);
        }
        ctx.fillStyle = isT ? "rgba(61,220,151,0.9)" : "rgba(255,224,138,0.75)";
        ctx.fillRect(x + fs, y - 4, Math.max(1, barMax * prob), 8);
      });
      // the correct next character and its probability
      if (tgt != null) {
        const y = r.y + 12 + 4 * 15 + 4;
        const pt = p[tgt];
        const ok = order[0][1] === tgt;
        ctx.fillStyle = ok ? "#3ddc97" : "#ff6b6b";
        ctx.fillText(`→${showChar(chars[tgt])} ${(pt * 100).toFixed(0)}%`, x, y);
        if (v.lossReveal > 0 && v.lossPos) {
          const lh = Math.min(1, v.lossPos[i] / 4) * (r.h - (y - r.y) - 12) * v.lossReveal;
          ctx.fillStyle = "rgba(255,107,107,0.6)";
          ctx.fillRect(x, y + 8, this.colW * 0.8, lh);
        }
      }
      ctx.globalAlpha = 1;
    }
    ctx.textBaseline = "alphabetic";
  }
}
