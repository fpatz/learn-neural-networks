// Timelines for the text mode: one training step on a name, inspecting a name, generating.

import { Animator, ease, clamp01, f, pct } from "../animator.js";

const showChar = (c) => (c === "." ? "·" : c);

export class TextAnimator extends Animator {
  /** hooks: {onWeights(opts), onAttention(trace, focus)} */
  constructor(view, ui, hooks) {
    super(view, ui);
    this.hooks = hooks;
  }

  get m() {
    return this.nv.model;
  }

  load(trace, { targets = true } = {}) {
    const v = this.nv.view, L = this.m.layers;
    Object.assign(v, this.nv.emptyView(), {
      tokens: trace.tokens,
      targets: targets ? trace.targets ?? null : null,
      probs: trace.probs,
      lossPos: trace.loss_pos ?? null,
      x0: trace.x0, xAtt: trace.x_att, xMlp: trace.x_mlp, att: trace.att,
      gX0: trace.g_x0 ?? null, gAttRes: trace.g_att_res ?? [], gMlpRes: trace.g_mlp_res ?? [], gAtt: trace.g_att ?? [],
      attReveal: new Array(L).fill(0), attResReveal: new Array(L).fill(0), mlpReveal: new Array(L).fill(0),
      gAttMix: new Array(L).fill(0),
    });
    this.hooks.onAttention(trace, null);
  }

  word(trace) {
    return trace.tokens.slice(1).map((t) => this.m.chars[t]).join("");
  }

  // ------------------------------------------------------------------ phases
  async phaseInput(trace, fast) {
    const v = this.nv.view, n = trace.tokens.length;
    this.ui.setPhase("input");
    const w = this.word(trace);
    this.ui.explain(
      `The name <b>"${w}"</b> becomes the character sequence <code>· ${w.split("").join(" ")}</code> – ` +
        `"·" marks the start. The task at <b>every</b> position is to predict the <b>next</b> character ` +
        `(and "·" again after the last letter = "the name ends here"). One name gives ${n} training examples at once.`
    );
    await this.tween(fast ? 300 : 120 * n + 300, (t) => {
      v.tokReveal = t * n;
    });
  }

  async phaseEmbed(fast) {
    const v = this.nv.view, d = this.m.d;
    this.ui.explain(
      `<b>Embedding:</b> each character looks up its row in the table <b>E</b> (27 × ${d}) and its position ` +
        `adds a row of <b>P</b> (16 × ${d}). Now every position is a vector of ${d} numbers (orange +, blue −). ` +
        `This vertical line of vectors is the <b>residual stream</b>; every layer reads from it and adds its result back.`
    );
    await this.tween(fast ? 300 : 1300, (t) => {
      v.embReveal = ease(t);
    });
  }

  async phaseLayers(trace, fast) {
    const v = this.nv.view, m = this.m;
    this.ui.setPhase("forward");
    for (let l = 0; l < m.layers; l++) {
      const n = trace.tokens.length, last = n - 1;
      // which earlier character does the last position attend to most (head 1)?
      const row = trace.att[l][0][last];
      const best = row.indexOf(Math.max(...row));
      this.ui.explain(
        `<b>Layer ${l + 1} – self-attention (${m.heads} head${m.heads > 1 ? "s" : ""}):</b> every position computes a ` +
          `<i>query</i> ("what am I looking for?"), a <i>key</i> ("what do I contain?") and a <i>value</i>. ` +
          `<span class="formula">attention = softmax(q·k / √${m.d / m.heads})</span> decides how much each ` +
          `<b>earlier</b> position contributes – the causal mask forbids looking ahead. Lines: thicker = more attention, ` +
          `one colour per head. E.g. head 1 at the last position looks mostly at "${showChar(m.chars[trace.tokens[best]])}" ` +
          `(position ${best}, ${pct(row[best])}). Hover a column to see only its attention.`
      );
      await this.tween(fast ? 350 : 1800, (t) => {
        v.attReveal[l] = ease(clamp01(t / 0.75));
        v.attResReveal[l] = ease(clamp01((t - 0.7) / 0.3));
      });
      if (!fast) await this.checkpoint();
      this.ui.explain(
        `<b>Layer ${l + 1} – MLP:</b> each position is then processed on its own by a small 2-layer network ` +
          `(${m.d} → ${4 * m.d} → ${m.d}, ReLU) and the result is again <b>added</b> to the residual stream. ` +
          `Attention moves information <i>between</i> positions, the MLP computes <i>within</i> a position.`
      );
      await this.tween(fast ? 250 : 1100, (t) => {
        v.mlpReveal[l] = ease(t);
      });
      if (!fast && l < m.layers - 1) await this.checkpoint();
    }
  }

  async phaseOutput(trace, fast) {
    const v = this.nv.view, m = this.m;
    const n = trace.tokens.length;
    const p = trace.probs[n - 1];
    const top = p.indexOf(Math.max(...p));
    this.ui.explain(
      `<b>Output:</b> a final LayerNorm, then multiplying by <b>W_out</b> (${m.d} × 27) gives 27 scores per ` +
        `position, and softmax turns them into probabilities for the next character (top 4 shown). ` +
        `After "${this.word(trace).slice(-3)}" the model's favourite is "${showChar(m.chars[top])}" (${pct(p[top])}).`
    );
    await this.tween(fast ? 300 : 1200, (t) => {
      v.outReveal = ease(t);
    });
  }

  async phaseLoss(trace) {
    const v = this.nv.view;
    this.ui.setPhase("loss");
    v.showTargets = true;
    const lp = trace.loss_pos;
    const worst = lp.indexOf(Math.max(...lp));
    const c = (k) => showChar(this.m.chars[k]);
    this.ui.explain(
      `<b>Loss:</b> at every position the correct next character is known (green). The loss there is ` +
        `<span class="formula">−ln p(correct)</span> (red bars); the name's loss is the average: <b>${f(trace.loss)}</b> ` +
        `(random guessing: ln 27 = 3.30). Hardest here: after "${c(trace.tokens[worst])}" at position ${worst} the ` +
        `answer "${c(trace.targets[worst])}" only got ${pct(trace.probs[worst][trace.targets[worst]])}. ` +
        `Note how the <b>first letter</b> is always hard – nothing to go on yet.`
    );
    await this.tween(1300, (t) => {
      v.lossReveal = ease(t);
    });
  }

  async phaseBackward() {
    const v = this.nv.view, m = this.m;
    this.ui.setPhase("backward");
    const rows = [];
    for (let l = m.layers - 1; l >= 0; l--) rows.push(`mlp${l}`, `att${l}`);
    rows.push("emb");
    this.ui.explain(
      `<b>Backpropagation:</b> the error <span class="formula">p − y</span> of every position flows <b>down</b> the ` +
        `residual stream (<span style="color:var(--up)">green</span> = this number should be larger, ` +
        `<span style="color:var(--down)">pink</span> = smaller). Because each layer only <i>adds</i> to the stream, ` +
        `the gradient reaches the bottom directly – a highway that makes deep transformers trainable. ` +
        `On the attention lines: green = this link should get <b>more</b> attention, pink = less. ` +
        `Right panel: the gradient of every weight matrix.`
    );
    await this.tween(2600, (t) => {
      const k = t * rows.length;
      rows.forEach((key, i) => (v.gRows[key] = ease(clamp01(k - i))));
      for (let l = 0; l < m.layers; l++) {
        const idx = rows.indexOf(`att${l}`);
        v.gAttMix[l] = ease(clamp01(k - idx));
      }
      this.hooks.onWeights({ gradMix: ease(t) });
    });
  }

  async phaseUpdate(res) {
    const v = this.nv.view, m = this.m;
    this.ui.setPhase("update");
    const before = res.trace.probs, after = res.after.trace.probs;
    this.ui.explain(
      `<b>Update with Adam:</b> every one of the ${res.n_params.toLocaleString()} weights moves a small step against ` +
        `its gradient. Adam scales the step per weight by its recent gradient size – plain SGD trains transformers ` +
        `much more slowly. The loss on "${res.word}" went from <b>${f(res.after.loss_before)}</b> to ` +
        `<b>${f(res.after.loss_after)}</b> (grey bars: probabilities before).`
    );
    v.outPrev = before;
    await this.tween(1800, (t) => {
      const e = ease(t);
      v.probs = before.map((row, i) => row.map((p, k) => p + (after[i][k] - p) * e));
      const fade = 1 - ease(clamp01(t / 0.6));
      for (const key of Object.keys(v.gRows)) v.gRows[key] = fade;
      v.gAttMix = v.gAttMix.map(() => fade);
      this.hooks.onWeights({ gradMix: fade, t: e });
    });
    for (let l = 0; l < m.layers; l++) {
      v.xAtt[l] = res.after.trace.x_att[l];
      v.xMlp[l] = res.after.trace.x_mlp[l];
      v.att[l] = res.after.trace.att[l];
    }
    v.lossPos = res.after.trace.loss_pos;
  }

  // ------------------------------------------------------------------ public
  async run(fn) {
    this.cancel();
    const token = this.token;
    this.running = true;
    try {
      await fn();
      this.ui.setPhase(null, true);
    } finally {
      if (token === this.token) this.running = false;
    }
  }

  trainStep(res) {
    return this.run(async () => {
      this.load(res.trace);
      await this.phaseInput(res.trace, false);
      await this.checkpoint();
      this.ui.setPhase("forward");
      await this.phaseEmbed(false);
      await this.checkpoint();
      await this.phaseLayers(res.trace, false);
      await this.checkpoint();
      await this.phaseOutput(res.trace, false);
      await this.checkpoint();
      await this.phaseLoss(res.trace);
      await this.checkpoint();
      await this.phaseBackward();
      await this.checkpoint();
      await this.phaseUpdate(res);
    });
  }

  inspect(trace) {
    return this.run(async () => {
      this.load(trace);
      await this.phaseInput(trace, true);
      this.ui.setPhase("forward");
      await this.phaseEmbed(true);
      await this.phaseLayers(trace, true);
      await this.phaseOutput(trace, true);
      if (trace.loss_pos) await this.phaseLoss(trace);
    });
  }

  /** gen: {tokens, prefix_len, trace}; name: {name, known}; temperature */
  generate(gen, name, temperature) {
    return this.run(async () => {
      const v = this.nv.view, m = this.m, L = m.layers;
      const tr = gen.trace, toks = gen.tokens, n = toks.length;
      this.load(tr, { targets: false });
      Object.assign(v, {
        embReveal: 1, outReveal: 1, attReveal: new Array(L).fill(1), attResReveal: new Array(L).fill(1),
        mlpReveal: new Array(L).fill(1),
      });
      this.ui.setPhase("forward");
      for (let pos = gen.prefix_len - 1; pos < n - 1; pos++) {
        // compute position `pos` and sample the character for pos + 1
        v.tokReveal = pos + 1;
        v.colLimit = pos + 1;
        v.focus = pos;
        v.sampled = null;
        this.hooks.onAttention(tr, pos);
        const p = tr.probs[pos], next = toks[pos + 1];
        const top = p.map((x, k) => [x, k]).sort((a, b) => b[0] - a[0]).slice(0, 3);
        const ctxStr = toks.slice(1, pos + 1).map((t) => m.chars[t]).join("") || "(start)";
        this.ui.explain(
          `<b>Generating:</b> the model sees "<b>${ctxStr}</b>" and attends back to earlier characters (lines). ` +
            `Next-character probabilities: ${top.map(([x, k]) => `"${showChar(m.chars[k])}" ${pct(x)}`).join(", ")} … ` +
            `→ sampled <b>"${showChar(m.chars[next])}"</b> (${pct(p[next])}) with temperature ${temperature}. ` +
            (next === 0 ? "That's the end-of-name marker." : "")
        );
        await this.tween(650, () => {});
        v.sampled = { pos: pos + 1 };
        await this.tween(450, (t) => {
          v.tokReveal = pos + 1 + t;
        });
      }
      v.focus = null;
      v.colLimit = 99;
      this.hooks.onAttention(tr, null);
      this.ui.explain(
        `Generated <b>"${name.name}"</b> – ${name.known ? "this name <b>is in the training data</b> (memorised)." : "a <b>new</b> name that is not in the 32k training names."} ` +
          `Lower temperature → safer, more common names; higher → more creative (and more broken) ones.`
      );
    });
  }
}
