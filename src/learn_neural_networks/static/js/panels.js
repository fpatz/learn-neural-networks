// Side panels: training chart, receptive fields, confusion matrix, drawing pad, image upload.

import { COLORS } from "./netview.js";

const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;

// ------------------------------------------------------------------ chart
export function drawChart(canvas, history) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 30, r: 30, t: 8, b: 16 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  ctx.strokeStyle = "#232b38";
  ctx.fillStyle = COLORS.muted;
  ctx.font = "9.5px ui-sans-serif";
  for (let k = 0; k <= 4; k++) {
    const y = pad.t + (ph * k) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(pad.l + pw, y);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(`${100 - k * 25}%`, w - 2, y + 3);
  }
  if (!history || history.length < 1) return;
  const maxX = Math.max(history[history.length - 1].samples, 1);
  const losses = history.map((p) => p.loss).filter((x) => Number.isFinite(x));
  const maxLoss = Math.max(0.5, ...losses);
  ctx.textAlign = "left";
  ctx.fillText(maxLoss.toFixed(1), 2, pad.t + 7);
  ctx.fillText("0", 2, pad.t + ph);
  ctx.textAlign = "center";
  ctx.fillText(`${maxX.toLocaleString()} images`, pad.l + pw / 2, h - 3);
  const X = (s) => pad.l + (s / maxX) * pw;
  const line = (key, scale, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    let started = false;
    for (const p of history) {
      const v = p[key];
      if (!Number.isFinite(v)) continue;
      const y = pad.t + ph - (v / scale) * ph;
      if (!started) { ctx.moveTo(X(p.samples), y); started = true; } else ctx.lineTo(X(p.samples), y);
    }
    ctx.stroke();
  };
  line("loss", maxLoss, "#ff6b6b");
  line("test_acc", 1, "#3ddc97");
}

// ------------------------------------------------------------------ receptive fields
export class FieldsPanel {
  constructor(el, onHover) {
    this.el = el;
    this.onHover = onHover;
    this.canvases = [];
  }

  update(W0, res, n) {
    if (this.canvases.length !== n || this.res !== res) {
      this.el.replaceChildren();
      this.res = res;
      this.canvases = Array.from({ length: n }, (_, j) => {
        const c = document.createElement("canvas");
        c.width = c.height = res;
        c.title = `neuron ${j}`;
        c.addEventListener("mouseenter", () => this.onHover(j));
        c.addEventListener("mouseleave", () => this.onHover(null));
        this.el.appendChild(c);
        return c;
      });
    }
    for (let j = 0; j < n; j++) {
      const ctx = this.canvases[j].getContext("2d");
      const img = ctx.createImageData(res, res);
      let m = 1e-9;
      for (let i = 0; i < res * res; i++) m = Math.max(m, Math.abs(W0[i][j]));
      for (let i = 0; i < res * res; i++) {
        const t = W0[i][j] / m;
        const c = t >= 0 ? COLORS.pos : COLORS.neg;
        const a = Math.abs(t);
        img.data.set([c[0] * a + 12 * (1 - a), c[1] * a + 14 * (1 - a), c[2] * a + 20 * (1 - a), 255], i * 4);
      }
      ctx.putImageData(img, 0, 0);
    }
  }

  highlight(j) {
    this.canvases.forEach((c, k) => c.classList.toggle("hl", k === j));
  }
}

export function fieldCanvas(W0, res, j, size = 72) {
  const c = document.createElement("canvas");
  c.width = c.height = res;
  c.style.width = c.style.height = `${size}px`;
  const p = new FieldsPanel(document.createElement("div"), () => {});
  p.canvases = [c];
  p.res = res;
  p.update(W0.map((row) => [row[j]]), res, 1);
  return c;
}

// ------------------------------------------------------------------ confusion matrix
export function renderConfusion(el, conf, classes) {
  el.replaceChildren();
  if (!conf) return;
  const short = (s) => (s.length > 3 ? s.slice(0, 3) : s);
  const cell = (tag, text, cls) => {
    const c = document.createElement(tag);
    c.textContent = text;
    if (cls) c.className = cls;
    return c;
  };
  const table = document.createElement("table");
  const head = document.createElement("tr");
  const corner = cell("th", "t\\p", "axis");
  corner.title = "rows: true class, columns: predicted class";
  head.append(corner, ...classes.map((c) => cell("th", short(c))));
  table.append(head);
  conf.forEach((row, i) => {
    const tr = document.createElement("tr");
    tr.append(cell("th", short(classes[i])));
    const sum = row.reduce((a, b) => a + b, 0) || 1;
    row.forEach((v, j) => {
      const td = cell("td", String(v));
      const c = i === j ? COLORS.up : COLORS.down;
      td.style.background = rgba(c, Math.min(1, (v / sum) * (i === j ? 1 : 3)));
      td.title = `true ${classes[i]}, predicted ${classes[j]}: ${v}`;
      tr.append(td);
    });
    table.append(tr);
  });
  el.append(table);
}

// ------------------------------------------------------------------ drawing pad (MNIST)
export class DrawPad {
  constructor(canvas, onDone) {
    this.c = canvas;
    this.ctx = canvas.getContext("2d");
    this.onDone = onDone;
    this.clear();
    let drawing = false, last = null;
    const pos = (e) => {
      const r = canvas.getBoundingClientRect();
      return [((e.clientX - r.left) / r.width) * canvas.width, ((e.clientY - r.top) / r.height) * canvas.height];
    };
    canvas.addEventListener("pointerdown", (e) => {
      drawing = true;
      last = pos(e);
      canvas.setPointerCapture(e.pointerId);
      this.stroke(last, last);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!drawing) return;
      const p = pos(e);
      this.stroke(last, p);
      last = p;
    });
    canvas.addEventListener("pointerup", () => {
      if (!drawing) return;
      drawing = false;
      this.onDone(this.toMnist());
    });
  }

  clear() {
    this.ctx.fillStyle = "black";
    this.ctx.fillRect(0, 0, this.c.width, this.c.height);
  }

  stroke(a, b) {
    const ctx = this.ctx;
    ctx.strokeStyle = "white";
    ctx.lineWidth = 20;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(b[0], b[1]);
    ctx.stroke();
  }

  /** Mimic MNIST preprocessing: fit the bounding box into 20×20, centre it in a 28×28 frame. */
  toMnist() {
    const { width: W, height: H } = this.c;
    const d = this.ctx.getImageData(0, 0, W, H).data;
    let x0 = W, y0 = H, x1 = -1, y1 = -1;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      if (d[(y * W + x) * 4] > 30) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    }
    if (x1 < 0) return null;
    const bw = x1 - x0 + 1, bh = y1 - y0 + 1, s = 20 / Math.max(bw, bh);
    const tmp = document.createElement("canvas");
    tmp.width = tmp.height = 28;
    const t = tmp.getContext("2d");
    t.fillStyle = "black";
    t.fillRect(0, 0, 28, 28);
    t.imageSmoothingQuality = "high";
    t.drawImage(this.c, x0, y0, bw, bh, 14 - (bw * s) / 2, 14 - (bh * s) / 2, bw * s, bh * s);
    const px = t.getImageData(0, 0, 28, 28).data;
    return Array.from({ length: 28 }, (_, y) => Array.from({ length: 28 }, (_, x) => px[(y * 28 + x) * 4]));
  }
}

// ------------------------------------------------------------------ image upload (cats/dogs)
export function imageToGrey(file, size, preview) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const c = document.createElement("canvas");
      c.width = c.height = size;
      const ctx = c.getContext("2d");
      const s = Math.min(img.width, img.height); // centre crop to a square
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(img, (img.width - s) / 2, (img.height - s) / 2, s, s, 0, 0, size, size);
      const d = ctx.getImageData(0, 0, size, size).data;
      const grey = Array.from({ length: size }, (_, y) =>
        Array.from({ length: size }, (_, x) => {
          const k = (y * size + x) * 4;
          return 0.299 * d[k] + 0.587 * d[k + 1] + 0.114 * d[k + 2];
        })
      );
      const p = preview.getContext("2d");
      p.imageSmoothingEnabled = true;
      p.drawImage(img, (img.width - s) / 2, (img.height - s) / 2, s, s, 0, 0, preview.width, preview.height);
      URL.revokeObjectURL(img.src);
      resolve(grey);
    };
    img.onerror = reject;
    img.src = URL.createObjectURL(file);
  });
}
