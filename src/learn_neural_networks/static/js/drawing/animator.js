// Step-by-step animations of the drawing RNN: one training step (five phases),
// the network drawing on its own / in a duet, and reading a whole drawing.

import { denorm } from "../common.js";
import { Cancelled, ease, clamp01 } from "../animator.js";

const f2 = (v) => (Number.isFinite(v) ? v.toFixed(2) : "–");
const argmax = (a) => a.reduce((best, v, i) => (v > a[best] ? i : best), 0);

export class DrawAnimator {
  constructor(view, ui) {
    this.view = view;
    this.ui = ui;
    this.token = 0;
    this.running = false;
  }

  cancel() {
    this.token++;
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
        this.view.draw();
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

  async run(fn) {
    this.cancel();
    this.running = true;
    try {
      await fn();
    } finally {
      this.running = false;
    }
  }

  // ---------------------------------------------------------------- one training step
  trainStep(res, meta) {
    return this.run(async () => {
      const V = this.view, w = res.window, tr = res.trace;
      const n = tr.loss_pos.length;
      const lstm = meta.config.cell === "lstm";
      const lifts = w.target.filter((t) => t[2]).length;
      V.reset();
      V.set({
        mode: "step", context: w.drawing, pos: w.pos, lifted: w.lifted, ink: w.pos.map(() => "human"),
        reveal: 0, inputs: 0, steps: n, h: denorm(tr.h), gates: tr.gates || null, x: tr.x, mix: tr.mix,
        target: w.target, loss: tr.loss_pos, gNorm: tr.g_h_norm, gH: denorm(tr.g_h), reach: res.reach,
        lossAfter: res.after?.trace.loss_pos || null, caption: `${w.source} archive · drawing #${w.index + 1}`,
      });
      const gmax = Math.max(...denorm(tr.g_h).flat().map(Math.abs)) || 1;
      V._gScale = gmax * 0.5;

      // ① input
      this.ui.setPhase("input");
      this.ui.explain(
        `<b>① Pen steps.</b> One drawing from the archive (grey) has been turned into a <i>sequence</i>: ` +
          `the line is cut into small steps of equal length, and each step is written down as ` +
          `<code>(dx, dy, pen lifted?)</code> plus where the pen is on the paper. The network does not see a picture – ` +
          `it sees a <b>gesture in time</b>. We take a stretch of <b>${n} steps</b>` +
          (lifts ? ` (with ${lifts} pen lift${lifts > 1 ? "s" : ""})` : "") + ` and let the network read it, step by step.`
      );
      await this.tween(900, (t) => V.set({ reveal: ease(t) * (n + 1) }));
      await this.checkpoint();

      // ② forward, unrolled in time
      this.ui.setPhase("forward");
      this.ui.explain(
        `<b>② Reading, step by step.</b> At every step the cell combines two things: the new pen step ` +
          `<code>x(t)</code> and its own memory from a moment ago <code>h(t−1)</code>. Out comes the new memory ` +
          `<code>h(t)</code> – ${meta.config.hidden} numbers – and from it a <b>guess for the next step</b> ` +
          `(the blue cloud in the zoom; the red ✕ is where the hand really went). ` +
          (lstm
            ? `In an <b>LSTM</b>, three “gates” decide how much of the old memory to <i>keep</i>, how much new to <i>write</i> and how much to <i>show</i>. `
            : `A <b>simple RNN</b> overwrites its memory completely at every step: <code>h(t) = tanh(x·Wx + h(t−1)·Wh + b)</code>. `) +
          `The same weights are used at every step – the network is one small machine, applied again and again.`
      );
      V.set({ reveal: 1, cursor: 0 });
      const dur = Math.min(7000, Math.max(2600, n * 65));
      await this.tween(dur, (t) => {
        const r = 1 + t * n;
        V.set({ reveal: r, cursor: Math.min(n - 1, Math.floor(r - 1)) });
      });
      V.set({ reveal: n + 1, cursor: n - 1 });
      this.ui.explain(
        `<b>② Done reading.</b> The coloured strip below is the network's <b>memory over time</b>: one column per pen step, ` +
          `one row per neuron (orange = positive, blue = negative). Some rows change slowly – they carry the “mood” of the ` +
          `stroke (direction, curl, where on the paper we are); others flicker with every step. Hover the strip to travel back in time.`
      );
      await this.checkpoint();

      // ③ loss = surprise
      this.ui.setPhase("loss");
      // the very first steps are always surprising (the memory is still empty) – look past them
      const skip = n > 8 ? 3 : 0;
      const worst = skip + argmax(tr.loss_pos.slice(skip));
      V.set({ colorBy: "surprise" });
      await this.tween(1300, (t) => V.set({ lossReveal: ease(t), cursor: Math.min(n - 1, Math.floor(ease(t) * n)) }));
      V.set({ cursor: worst });
      const worstLift = w.target[worst][2] === 1;
      this.ui.explain(
        `<b>③ Surprise.</b> For every step we ask: how much probability did the guess give to what really happened? ` +
          `The loss is <code>−log p(real next step)</code> – small when the cloud sat right on the red ✕, large when it was ` +
          `elsewhere. Average here: <b>${f2(tr.loss)}</b> (it can become negative – a very sharp, correct guess has ` +
          `a “probability density” above 1). The line on the paper is now coloured green → red by surprise. ` +
          `The first steps are always surprising – the memory is still empty, it does not know the stroke yet. ` +
          `After that, the biggest surprise is at step ${worst + 1}` +
          (worstLift ? ` – a <b>pen lift</b>: deciding when a stroke ends and where the next one begins is the hardest part.` : ".")
      );
      await this.checkpoint();

      // ④ backpropagation through time
      this.ui.setPhase("backward");
      V.set({ cursor: n - 1 });
      await this.tween(Math.min(4200, Math.max(1800, n * 35)), (t) => {
        V.set({ gReveal: ease(t), cursor: Math.max(0, Math.round((1 - ease(t)) * (n - 1))) });
      });
      const reach = res.reach;
      const back = Math.min(20, n - 1);
      const ratio = reach[n - 1] / Math.max(reach[n - 1 - back], 1e-12);
      await this.tween(900, (t) => V.set({ reachMix: t }));
      this.ui.explain(
        `<b>④ Backpropagation through time.</b> To learn, every mistake is sent <i>backwards</i> – not only through the ` +
          `layers, but back through the steps (pink bars, flowing right → left): a bad guess at step 40 may be the fault of ` +
          `what the memory did at step 30. The yellow line shows how far the error of the <b>last</b> guess reaches back ` +
          `(log scale): ${back} steps earlier it is <b>${ratio > 1 ? ratio.toExponential(1) : f2(ratio)}×</b> weaker. ` +
          (lstm
            ? `The LSTM's forget gate lets this signal survive longer – that is why it can learn longer gestures.`
            : `In a simple RNN the signal is multiplied by the same weights again and again and fades quickly – ` +
              `the <b>vanishing gradient</b>. It learns the rhythm of a few steps, but struggles with long-range structure.`) +
          ` (Total gradient size: ${f2(res.grads.total)}; it is clipped to 1 to avoid “exploding” steps.)`
      );
      await this.checkpoint();

      // ⑤ update
      this.ui.setPhase("update");
      V.set({ gReveal: 0, reachMix: 0, cursor: worst });
      await this.tween(1000, (t) => V.set({ afterMix: ease(t) }));
      const before = res.after?.loss_before, after = res.after?.loss_after;
      this.ui.explain(
        `<b>⑤ Weight update.</b> All ${meta.n_params.toLocaleString()} weights are nudged a tiny bit (Adam, learning rate ` +
          `${meta.config.lr.toPrecision(2)}) in the direction that would have made this stretch less surprising. ` +
          `Surprise before: <b>${f2(before)}</b> → after: <b>${f2(after)}</b> (white marks on the surprise bars). ` +
          `One stretch teaches very little – training repeats this thousands of times on stretches from the whole archive, ` +
          `until the network's guesses carry the “hand” of the archive.`
      );
      this.ui.setPhase("update", true);
    });
  }

  // ---------------------------------------------------------------- generation / duet
  /** res: /generate result; anchor: [x, y] where the pen starts; opts.duet */
  generate(res, anchor, opts = {}) {
    return this.run(async () => {
      const V = this.view;
      const pos = [anchor, ...res.pos];
      const lifted = [1, ...res.lifted];
      const n = res.pos.length;
      const unit = V.unit;
      const sampled = res.pos.map((p, i) => [(p[0] - pos[i][0]) / unit, (p[1] - pos[i][1]) / unit, res.lifted[i]]);
      V.set({
        mode: opts.duet ? "duet" : "generate", context: null, pos, lifted, ink: pos.map(() => "robot"),
        reveal: 1, inputs: 1, steps: n, h: denorm(res.h), gates: res.gates || null, x: null, mix: res.mix,
        target: null, sampled, loss: null, lossReveal: 0, gNorm: null, gReveal: 0, reach: null, reachMix: 0,
        lossAfter: null, afterMix: 0, colorBy: typeof V.v.colorBy === "number" ? V.v.colorBy : null,
        arm: true, armPos: anchor, cursor: 0, caption: opts.caption || "",
      });
      this.ui.setPhase(null);
      if (opts.explain) this.ui.explain(opts.explain);
      if (!n) return;
      const perStep = 38;
      await this.tween(n * perStep, (t) => {
        const r = 1 + t * n;
        const i = Math.min(n, Math.floor(r));
        const a = pos[i - 1], b = pos[Math.min(i, n)];
        const fr = r - Math.floor(r);
        V.set({ reveal: r, cursor: Math.max(0, i - 1), armPos: [a[0] + (b[0] - a[0]) * fr, a[1] + (b[1] - a[1]) * fr] });
      });
      V.set({ reveal: n + 1, armPos: pos[n], cursor: n - 1 });
    });
  }

  // ---------------------------------------------------------------- reading a whole drawing
  inspect(res, caption, lossRange = null) {
    return this.run(async () => {
      const V = this.view, tr = res.trace;
      const n = tr.loss_pos.length;
      // targets from the positions
      const unit = V.unit;
      const target = res.pos.slice(1).map((p, i) => [(p[0] - res.pos[i][0]) / unit, (p[1] - res.pos[i][1]) / unit, res.lifted[i + 1]]);
      V.reset();
      V.set({
        mode: "inspect", pos: res.pos, lifted: res.lifted, ink: res.pos.map(() => "human"), reveal: 0, inputs: 0,
        steps: n, h: denorm(tr.h), gates: tr.gates || null, x: tr.x, mix: tr.mix, target, loss: tr.loss_pos,
        lossReveal: 1, colorBy: "surprise", caption, lossRange,
      });
      this.ui.setPhase(null);
      await this.tween(Math.min(2500, n * 6), (t) => V.set({ reveal: t * (n + 1), cursor: Math.max(0, Math.floor(t * n) - 1) }));
      V.set({ reveal: n + 1, cursor: argmax(tr.loss_pos) });
    });
  }
}
