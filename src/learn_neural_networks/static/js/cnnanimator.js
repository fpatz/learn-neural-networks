// Animation timeline for the convolutional network mode. The dense part re-uses Animator.

import { Animator, ease, clamp01 } from "./animator.js";

const lerpDeep = (A, B, t) => (Array.isArray(A) ? A.map((a, i) => lerpDeep(a, B[i], t)) : A + (B - A) * t);

export class CnnAnimator extends Animator {
  layerName(l) {
    if (l === 0) return "final feature maps";
    return super.layerName(l);
  }

  resetView(label) {
    super.resetView(label);
    const v = this.nv.view, n = this.nv.model.filters.length;
    const zeros = () => new Array(n).fill(0);
    const nulls = () => new Array(n).fill(null);
    Object.assign(v, {
      conv: nulls(), pool: nulls(), convDelta: nulls(), poolGrad: nulls(), Kgrad: nulls(),
      convReveal: zeros(), poolReveal: zeros(), convDeltaMix: zeros(), poolDeltaMix: zeros(), kGradMix: zeros(),
      scan: null, inputReveal: 0,
    });
  }

  // ------------------------------------------------------------------ forward
  async phaseInput(trace, label, fast) {
    const v = this.nv.view, m = this.nv.model;
    this.ui.setPhase("input");
    v.input = trace.input;
    v.caption = label != null ? `true label: ${m.classes[label]}` : "";
    this.ui.explain(
      `The ${m.res}×${m.res} grey image enters the network <b>as an image</b>: unlike the fully-connected ` +
        `network it is not flattened into a list, so the network knows which pixels are neighbours.`
    );
    await this.tween(fast ? 300 : 800, (t) => {
      v.inputReveal = ease(t);
    });
  }

  async phaseForward(trace, W, fast) {
    const v = this.nv.view, m = this.nv.model;
    this.ui.setPhase("forward");
    for (let i = 0; i < m.filters.length; i++) {
      const F = m.filters[i], k = m.kernel, res = m.mapRes[i][0];
      const C = i === 0 ? 1 : m.filters[i - 1];
      v.conv[i] = trace.conv[i];
      this.ui.explain(
        i === 0
          ? `<b>Convolution ${i + 1}:</b> each of the ${F} filters is a tiny ${k}×${k} grid of weights (the coloured ` +
              `tiles) that <b>slides over the whole image</b>. At every position it computes ` +
              `<span class="formula">z = Σ w·pixel + b</span>, applies ReLU and writes one pixel of its <b>feature map</b>. ` +
              `The same ${k * k} weights are reused at all ${res * res} positions (<b>weight sharing</b>), so a filter ` +
              `detects its pattern – an edge, a blob – <i>wherever</i> it appears. Bright = strong response.`
          : `<b>Convolution ${i + 1}:</b> now every filter looks at a ${k}×${k} window across <b>all ${C} maps</b> of ` +
              `the previous layer (${C}×${k}×${k} = ${C * k * k} weights per filter), combining simple patterns into more ` +
              `complex ones (corners, textures, parts of an ear…). The lines show how strongly each input map feeds ` +
              `each filter (sum of its kernel weights).`
      );
      v.scan = { layer: i, t: 0 };
      await this.tween(fast ? 600 : 2600, (t) => {
        v.scan.t = t;
        v.convReveal[i] = t;
      });
      v.scan = null;
      if (!fast) await this.checkpoint();
      v.pool[i] = trace.pool[i];
      const pr = m.mapRes[i][1];
      this.ui.explain(
        `<b>Max-pooling:</b> every 2×2 block of a feature map is replaced by its strongest value. The maps shrink from ` +
          `${res}×${res} to ${pr}×${pr}, the network gets cheaper, and small shifts of the object no longer matter – ` +
          `"there is an edge somewhere around here" is what counts.`
      );
      await this.tween(fast ? 300 : 900, (t) => {
        v.poolReveal[i] = ease(t);
      });
      if (!fast) await this.checkpoint();
    }
    const last = m.mapRes.at(-1)[1], Fl = m.filters.at(-1);
    v.acts[0] = trace.acts[0];
    v.reveal[0] = 1;
    if (!fast) {
      this.ui.explain(
        `<b>Flatten:</b> the ${Fl} final maps (${last}×${last} values each, ${Fl * last * last} numbers) are now ` +
          `connected to an ordinary dense layer, exactly like in the fully-connected network. ` +
          `<span class="hint">To keep the picture readable, the ${last * last} connections from one map to one neuron ` +
          `are drawn as a single line (their summed weight).</span>`
      );
      await this.tween(1400, () => {});
    }
    await super.phaseForward(trace, W, fast);
  }

  // ------------------------------------------------------------------ backward
  async phaseBackward(trace, gradW) {
    await super.phaseBackward(trace, gradW);
    await this.checkpoint();
    const v = this.nv.view, m = this.nv.model;
    const gradK = this.cur?.grad_k;
    for (let i = m.filters.length - 1; i >= 0; i--) {
      const k = m.kernel;
      v.poolGrad[i] = trace.pool_grad[i];
      this.ui.explain(
        i === m.filters.length - 1
          ? `The error now reaches the <b>pooled feature maps</b>: <span class="formula">∂L/∂p = Σ w·δ</span> over the ` +
              `dense neurons each value feeds. <span style="color:var(--up)">Green</span> = this value should have been ` +
              `larger, <span style="color:var(--down)">pink</span> = smaller.`
          : `Sending the error back through the kernels of convolution ${i + 2} (a convolution with the ` +
              `flipped kernels) tells every pixel of the pooled maps of layer ${i + 1} how it should change.`
      );
      await this.tween(1200, (t) => {
        v.poolDeltaMix[i] = ease(t);
      });
      v.convDelta[i] = trace.conv_delta[i];
      this.ui.explain(
        `<b>Un-pooling:</b> in every 2×2 block only the position that <i>won</i> the max receives the gradient – the ` +
          `others did not influence the output. ReLU then passes it only where the filter was active (z > 0). ` +
          `The result is the error signal <span class="formula">δ = ∂L/∂z</span> for every position of conv ${i + 1}'s maps.`
      );
      await this.tween(1200, (t) => {
        v.convDeltaMix[i] = ease(t);
      });
      if (gradK) v.Kgrad[i] = gradK[i];
      this.ui.explain(
        `<b>Kernel gradients of conv ${i + 1}:</b> ` +
          `<span class="formula">∂L/∂w<sub>ij</sub> = Σ<sub>positions</sub> δ · (input pixel under w<sub>ij</sub>)</span>. ` +
          `Because the same ${k}×${k} weights were used at every position, each weight <b>collects blame from all ` +
          `positions</b> at once. ${i === 0 ? "Tiles: " : "Lines: "}<span style="color:var(--up)">green</span> = ` +
          `weight will grow, <span style="color:var(--down)">pink</span> = shrink.`
      );
      await this.tween(1300, (t) => {
        v.kGradMix[i] = ease(t);
      });
      if (i > 0) await this.checkpoint();
    }
  }

  // ------------------------------------------------------------------ update
  updateNote() {
    return " – in the dense layers <i>and</i> in every convolution kernel –";
  }

  updateExtra(t, e) {
    const v = this.nv.view, res = this.cur;
    if (!res || !this.Kbefore) return;
    v.K = this.Kbefore.map((K, i) => lerpDeep(K, res.K[i], e));
    const fade = 1 - ease(clamp01(t / 0.6));
    v.kGradMix = v.kGradMix.map(() => fade);
    v.convDeltaMix = v.convDeltaMix.map(() => fade);
    v.poolDeltaMix = v.poolDeltaMix.map(() => fade);
    if (t > 0.5) {
      const after = res.after.trace;
      v.conv = after.conv;
      v.pool = after.pool;
    }
  }

  async trainStep(res, Wbefore, Kbefore) {
    this.cur = res;
    this.Kbefore = Kbefore;
    this.nv.setKernels(Kbefore);
    try {
      await super.trainStep(res, Wbefore);
      this.nv.setKernels(res.K);
    } finally {
      this.cur = null;
    }
  }

  async forward(trace, label) {
    this.cur = null;
    return super.forward(trace, label);
  }

  showStatic(trace, label, W, gradW, edgeMode, extra = {}) {
    super.showStatic(trace, label, W, gradW, edgeMode);
    const v = this.nv.view, n = this.nv.model.filters.length;
    const one = () => new Array(n).fill(1);
    if (extra.K) this.nv.setKernels(extra.K);
    v.input = trace.input;
    v.inputReveal = 1;
    v.conv = trace.conv;
    v.pool = trace.pool;
    v.convReveal = one();
    v.poolReveal = one();
    v.convDelta = trace.conv_delta || [];
    v.poolGrad = trace.pool_grad || [];
    const grads = edgeMode === "grads";
    v.convDeltaMix = new Array(n).fill(grads && trace.conv_delta ? 1 : 0);
    v.poolDeltaMix = new Array(n).fill(grads && trace.pool_grad ? 1 : 0);
    v.Kgrad = extra.gradK || [];
    v.kGradMix = new Array(n).fill(grads && extra.gradK ? 1 : 0);
    this.nv.draw();
  }
}

