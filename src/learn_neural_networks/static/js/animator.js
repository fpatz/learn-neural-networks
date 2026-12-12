// Timeline animations: forward pass, loss, backpropagation and weight update.

import { COLORS, robustScale } from "./netview.js";

export class Cancelled extends Error {}

export const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);
export const clamp01 = (t) => Math.max(0, Math.min(1, t));
export const f = (v, d = 3) => (Math.abs(v) < 1e-3 && v !== 0 ? v.toExponential(1) : v.toFixed(d));
export const pct = (p) => `${(p * 100).toFixed(1)}%`;

const ACT_FORMULA = {
  sigmoid: "σ(z) = 1 / (1 + e<sup>−z</sup>)",
  tanh: "tanh(z)",
  relu: "ReLU(z) = max(0, z)",
  leaky_relu: "leakyReLU(z) = max(0.05·z, z)",
};
const ACT_NAME = { sigmoid: "σ", tanh: "tanh", relu: "ReLU", leaky_relu: "lReLU" };

/** indices of the k largest |values| of a matrix as [{i, j, v}] */
function topK(mat, k) {
  const all = [];
  for (let i = 0; i < mat.length; i++) for (let j = 0; j < mat[i].length; j++) all.push({ i, j, v: mat[i][j] });
  all.sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
  return all.slice(0, k);
}

export function lerpMat(A, B, t) {
  return A.map((row, i) => row.map((a, j) => a + (B[i][j] - a) * t));
}
function lerpVec(a, b, t) {
  return a.map((x, i) => x + (b[i] - x) * t);
}

export class Animator {
  /**
   * @param view NetView
   * @param ui {setPhase(name|null), explain(html), speed(): number, pauseEnabled(): bool, waitNext(): Promise}
   */
  constructor(view, ui) {
    this.nv = view;
    this.ui = ui;
    this.token = 0;
    this.running = false;
  }

  cancel() {
    this.token++;
  }

  layerName(l) {
    const L = this.nv.model.sizes.length;
    if (l === 0) return "input";
    if (l === L - 1) return "output";
    return `hidden layer ${l}`;
  }

  tween(ms, fn) {
    const token = this.token;
    return new Promise((resolve, reject) => {
      const start = performance.now();
      const dur = ms / this.ui.speed();
      const frame = (now) => {
        if (token !== this.token) return reject(new Cancelled());
        const t = clamp01((now - start) / dur);
        fn(t);
        this.nv.draw();
        if (t < 1) requestAnimationFrame(frame);
        else resolve();
      };
      requestAnimationFrame(frame);
    });
  }

  async checkpoint() {
    if (this.ui.pauseEnabled()) {
      const token = this.token;
      await this.ui.waitNext();
      if (token !== this.token) throw new Cancelled();
    }
  }

  makePulses(mat, layer, k, back, colorFn) {
    const top = topK(mat, k);
    const max = Math.abs(top[0]?.v || 1) || 1;
    return top.map((e) => ({
      layer, i: e.i, j: e.j, t: 0, back,
      mag: Math.abs(e.v) / max,
      color: colorFn(e.v),
      delay: Math.random() * 0.35,
    }));
  }

  movePulses(t) {
    for (const p of this.nv.view.pulses) p.t = clamp01((t - p.delay) / 0.6);
  }

  resetView(label) {
    const v = this.nv.view;
    const L = this.nv.model.sizes.length;
    v.input = null;
    v.acts = new Array(L).fill(null);
    v.reveal = new Array(L).fill(0);
    v.deltas = new Array(L - 1).fill(null);
    v.deltaReveal = new Array(L - 1).fill(0);
    v.grads = new Array(L - 1).fill(null);
    v.gradMix = new Array(L - 1).fill(0);
    v.pulses = [];
    v.pixelPulse = 0;
    v.label = label;
    v.showTarget = false;
    v.outputPrev = null;
    v.caption = "";
  }

  // ------------------------------------------------------------------ phases
  async phaseInput(trace, label, fast) {
    const v = this.nv.view, m = this.nv.model;
    this.ui.setPhase("input");
    const x = trace.acts[0];
    v.input = x;
    v.acts[0] = x;
    v.caption = label != null ? `true label: ${m.classes[label]}` : "";
    this.ui.explain(
      `The ${m.res}×${m.res} image is <b>flattened</b> into ${x.length} numbers – one per input neuron ` +
        `(0 = black, 1 = white). The network never sees "an image", just this list of brightness values.`
    );
    await this.tween(fast ? 350 : 900, (t) => {
      v.pixelPulse = t;
      v.reveal[0] = ease(t);
    });
    v.pixelPulse = 0;
  }

  async phaseForward(trace, W, fast) {
    const v = this.nv.view, m = this.nv.model;
    const L = m.sizes.length;
    this.ui.setPhase("forward");
    for (let l = 0; l < L - 1; l++) {
      const a = trace.acts[l];
      const contrib = W[l].map((row, i) => row.map((w) => w * a[i]));
      v.pulses = this.makePulses(contrib, l, fast ? 30 : 60, false, (c) => (c >= 0 ? COLORS.pos : COLORS.neg));
      v.acts[l + 1] = trace.acts[l + 1];
      const isOut = l === L - 2;
      // explain with the most strongly activated neuron of the next layer
      const z = trace.zs[l], an = trace.acts[l + 1];
      let j = 0;
      for (let k = 1; k < an.length; k++) if (an[k] > an[j]) j = k;
      const name = isOut ? `output "${m.classes[j]}"` : `neuron ${j} of hidden layer ${l + 1}`;
      this.ui.explain(
        `<b>${this.layerName(l)} → ${this.layerName(l + 1)}.</b> Every neuron adds up its inputs, each multiplied by the weight of the ` +
          `connection, plus a bias: <span class="formula">z = Σ a<sub>i</sub>·w<sub>i</sub> + b</span>. ` +
          (isOut
            ? `The output layer then applies <b>softmax</b>, turning the scores into probabilities that sum to 1: ` +
              `<span class="formula">p<sub>k</sub> = e<sup>z<sub>k</sub></sup> / Σ e<sup>z</sup></span>. ` +
              `E.g. ${name}: z = ${f(z[j])} → p = ${pct(an[j])}.`
            : `Then a non-linear activation is applied: <span class="formula">${ACT_FORMULA[m.activation]}</span>. ` +
              `E.g. ${name}: z = ${f(z[j])} → a = ${ACT_NAME[m.activation]}(z) = ${f(an[j])}.`) +
          ` <br><span class="hint">Moving dots = the strongest contributions a·w (orange positive, blue negative).</span>`
      );
      await this.tween(fast ? 450 : 1300, (t) => {
        this.movePulses(t);
        v.reveal[l + 1] = ease(clamp01((t - 0.45) / 0.55));
      });
      v.pulses = [];
      if (!fast && l < L - 2) await this.checkpoint();
    }
  }

  async phaseLoss(trace, label) {
    const v = this.nv.view, m = this.nv.model;
    const L = m.sizes.length;
    this.ui.setPhase("loss");
    const p = trace.acts[L - 1];
    const pred = p.indexOf(Math.max(...p));
    const loss = -Math.log(Math.max(p[label], 1e-12));
    v.showTarget = true;
    v.deltas[L - 2] = trace.deltas[L - 2];
    const ok = pred === label;
    this.ui.explain(
      `The network says <b>"${m.classes[pred]}"</b> (${pct(p[pred])}), the correct answer is <b>"${m.classes[label]}"</b> ` +
        `${ok ? "✅" : "❌"}. How wrong it is gets measured by the <b>cross-entropy loss</b> ` +
        `<span class="formula">L = −ln p<sub>correct</sub> = −ln ${f(p[label])} = ${f(loss)}</span> ` +
        `(0 would be perfect).<br>The <b>error signal δ</b> at each output is simply ` +
        `<span class="formula">δ = p − y</span> (y = 1 for the correct class, else 0): ` +
        `<span style="color:var(--up)">green rings</span> want to go up, <span style="color:var(--down)">pink rings</span> down.`
    );
    await this.tween(1100, (t) => {
      v.deltaReveal[L - 2] = ease(t);
    });
  }

  async phaseBackward(trace, gradW) {
    const v = this.nv.view, m = this.nv.model;
    const L = m.sizes.length;
    this.ui.setPhase("backward");
    for (let l = L - 2; l >= 0; l--) {
      const G = gradW[l];
      v.grads[l] = G;
      v.pulses = this.makePulses(G, l, 60, true, (g) => (g <= 0 ? COLORS.up : COLORS.down));
      const best = topK(G, 1)[0];
      const a = trace.acts[l][best.i], d = trace.deltas[l][best.j];
      let html =
        `<b>Edges ${this.layerName(l)} → ${this.layerName(l + 1)}:</b> the gradient of a weight is ` +
        `<span class="formula">∂L/∂w<sub>ij</sub> = a<sub>i</sub> · δ<sub>j</sub></span> – ` +
        `the input activation times the error of the neuron it feeds. Largest here: ` +
        `${f(a)} · ${f(d, 4)} = ${f(a * d, 4)}. ` +
        `<span style="color:var(--up)">Green</span> = weight will grow, <span style="color:var(--down)">pink</span> = shrink. ` +
        `Inactive inputs (a≈0) get no blame at all.`;
      if (l > 0) {
        v.deltas[l - 1] = trace.deltas[l - 1];
        html +=
          `<br>The error is also sent <b>backwards</b> through the same weights, giving every neuron of ` +
          `${this.layerName(l)} its own share of the blame: ` +
          `<span class="formula">δ<sub>i</sub> = ${ACT_NAME[m.activation]}'(z<sub>i</sub>) · Σ<sub>j</sub> w<sub>ij</sub>·δ<sub>j</sub></span>` +
          ` – this is the <b>chain rule</b>, and the reason it's called back-propagation.`;
      }
      this.ui.explain(html);
      await this.tween(1500, (t) => {
        this.movePulses(t);
        v.gradMix[l] = ease(clamp01(t / 0.5));
        if (l > 0) v.deltaReveal[l - 1] = ease(clamp01((t - 0.5) / 0.5));
      });
      v.pulses = [];
      if (l > 0) await this.checkpoint();
    }
  }

  async phaseUpdate(res, Wbefore) {
    const v = this.nv.view, m = this.nv.model;
    const L = m.sizes.length;
    this.ui.setPhase("update");
    const Wafter = res.W;
    const before = res.trace.acts, after = res.after.trace.acts;
    const lr = res.config.lr;
    const label = res.label;
    this.ui.explain(
      `Every weight${this.updateNote ? this.updateNote() : ""} takes a small step <b>against</b> its gradient: ` +
        `<span class="formula">w ← w − η · ∂L/∂w</span> with learning rate η = ${f(lr, 4)}. ` +
        `Running the same image again, the probability of the correct class "${m.classes[label]}" changed ` +
        `from <b>${pct(res.after.p_before)}</b> to <b>${pct(res.after.p_after)}</b>. ` +
        `<br><span class="hint">One image teaches only a little – repeat this over thousands of images and the ` +
        `weights slowly organise into useful feature detectors (see "what the first hidden layer looks for").</span>`
    );
    const scales = Wbefore.map(robustScale);
    v.outputPrev = before[L - 1];
    v.deltaReveal = v.deltaReveal.map(() => 1);
    await this.tween(1800, (t) => {
      const e = ease(t);
      v.W = Wbefore.map((Wl, l) => lerpMat(Wl, Wafter[l], e));
      v.wScale = scales;
      v.gradMix = v.gradMix.map(() => 1 - ease(clamp01(t / 0.6)));
      for (let l = 1; l < L; l++) v.acts[l] = lerpVec(before[l], after[l], e);
      v.deltaReveal = v.deltaReveal.map(() => 1 - e);
      if (this.updateExtra) this.updateExtra(t, e);
    });
    this.nv.setWeights(Wafter);
  }

  // ------------------------------------------------------------------ public
  /** full animated training step. Wbefore = weights shown before the step */
  async trainStep(res, Wbefore) {
    this.cancel();
    const token = this.token;
    this.running = true;
    try {
      this.resetView(res.label);
      this.nv.setWeights(Wbefore);
      await this.phaseInput(res.trace, res.label, false);
      await this.checkpoint();
      await this.phaseForward(res.trace, Wbefore, false);
      await this.checkpoint();
      await this.phaseLoss(res.trace, res.label);
      await this.checkpoint();
      await this.phaseBackward(res.trace, res.grad_w);
      await this.checkpoint();
      await this.phaseUpdate(res, Wbefore);
      this.ui.setPhase(null, true);
    } finally {
      if (token === this.token) this.running = false;
    }
  }

  /** forward pass only (test image or user drawing); shows the loss if a label is known */
  async forward(trace, label) {
    this.cancel();
    const token = this.token;
    this.running = true;
    try {
      this.resetView(label);
      await this.phaseInput(trace, label, true);
      await this.phaseForward(trace, this.nv.view.W, true);
      const m = this.nv.model, p = trace.acts[trace.acts.length - 1];
      const pred = p.indexOf(Math.max(...p));
      if (label != null && trace.deltas) {
        await this.phaseLoss(trace, label);
      } else {
        this.ui.explain(
          `Prediction: <b>"${m.classes[pred]}"</b> with ${pct(p[pred])} confidence. ` +
            `(No label is known, so there is no loss and nothing to learn from this image.)`
        );
      }
      this.ui.setPhase(null, true);
    } finally {
      if (token === this.token) this.running = false;
    }
  }

  /** instantly show a full state (used during continuous training) */
  showStatic(trace, label, W, gradW, edgeMode) {
    this.cancel();
    this.running = false;
    const v = this.nv.view;
    this.resetView(label);
    this.nv.setWeights(W);
    v.input = trace.acts[0];
    v.acts = trace.acts.slice();
    v.reveal = v.acts.map(() => 1);
    v.showTarget = label != null;
    v.caption = label != null ? `true label: ${this.nv.model.classes[label]}` : "";
    if (trace.deltas) {
      v.deltas = trace.deltas.slice();
      v.deltaReveal = v.deltas.map(() => 1);
    }
    if (gradW) {
      v.grads = gradW;
      v.gradMix = gradW.map(() => (edgeMode === "grads" ? 1 : 0));
    }
    this.nv.draw();
  }
}
