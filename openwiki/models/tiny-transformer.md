---
type: model
title: NumPy character-level transformer (TinyGPT)
description: The decoder-only transformer in transformer.py. Covers its parameter dictionary, pre-LayerNorm blocks with causal multi-head attention, hand-written backward pass, padding-mask loss, Adam optimiser, sampling, and the GptTrace fields that the text visualisation draws.
tags: [transformer, gpt, attention, numpy, backpropagation]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T21:01:07.034Z
sources:
  - id: openwiki-source-c1aa248f8dcdd585fda58fb0
    resource: repo://src/learn_neural_networks/transformer.py
  - id: openwiki-source-0d4ca801912c1d64143fdbe3
    resource: repo://tests/test_gradients.py
generated: { by: "pi", at: "2026-12-12T21:01:07.034Z" }
---

# NumPy character-level transformer (TinyGPT)

`transformer.py` implements `TinyGPT`, a small GPT that learns to invent baby
names one character at a time. Like the [image models](mlp-and-cnn.md), it is
plain NumPy with a hand-written backward pass, and every intermediate value is
kept in a trace for the browser. The [text API](../text-mode/session-and-api.md)
uses it with vocabulary 27 (`.` + a–z) and context 16. By default it has width 32,
4 heads and 2 layers (~28k parameters).

## Architecture

```
x = E[tok] + P[pos]                          residual stream (B, T, d)
for each layer i:
    x = x + Attn(LN1(x)) @ Wo + bo           causal self-attention, H heads
    x = x + ReLU(LN2(x) @ W1 + b1) @ W2 + b2 MLP d → 4d → d
probs = softmax(LNf(x) @ Wout + bout)        next-character distribution at every position
```

- Parameters live in one dict `self.p`, keyed `E`, `P`, `{i}.ln1_g`,
  `{i}.Wqkv`, `{i}.Wo`, `{i}.W1`, `{i}.W2`, `lnf_g`, `Wout`, … The text API
  picks matrices for display by the suffix after the last `.`.
- Q, K and V come from one fused `Wqkv` (d × 3d) and are split into H heads of
  size `d/H`. `d` must be divisible by `H` (`ValueError` otherwise).
- The causal mask adds −1e9 above the diagonal, so position *i* only attends to
  positions ≤ *i*. Scores are scaled by `1/√(d/H)`.
- Initialisation: embeddings are `N(0, 0.3)` (tokens) and `N(0, 0.1)`
  (positions). Projections use std `1/√d`. The residual-output projections `Wo`
  and `W2` are additionally scaled by `1/√(2L)` (GPT-2 style), and `Wout` uses
  std 0.02.
- The output layer is **not** tied to the embedding (unlike the
  [MLX corpus GPT](../corpus-mode/mlx-model-and-training.md)), and the MLP uses
  ReLU, not GELU.

## Loss and padding

`backward(idx, targets)` treats `targets == -1` as padding. Padded positions
contribute zero loss and zero gradient. The loss is the mean over valid
positions only (`count = max(#valid, 1)`). Per-position losses are kept in
`loss_pos` so the UI can show "how surprised was the model at each letter".

## Hand-written backward

The backward pass mirrors the forward pass in reverse, per layer:

1. **MLP branch:** gradients of `W2`/`b2`, ReLU mask, `W1`/`b1`, then
   LayerNorm backward. The residual adds the branch gradient to `dx`.
2. **Attention branch:** gradients of `Wo`/`bo`, then
   `da = do @ vᵀ` (gradient w.r.t. attention probabilities, kept as `g_att`),
   `dv = aᵀ @ do`, softmax backward `ds = a·(da − Σ da·a)/√hd`, `dq = ds @ k`,
   `dk = dsᵀ @ q`. These are concatenated back into `dqkv` for `Wqkv`/`bqkv`,
   followed by LayerNorm backward.
3. `_ln_bwd` implements the standard LayerNorm gradient from the cached `xhat`
   and `rstd`.
4. Embedding gradients: `np.add.at` scatters into `E` (repeated tokens
   accumulate), and `P[:T]` receives the batch sum.

Residual-stream gradients are stored per layer: `g_mlp_res[i]` (before the MLP
branch) and `g_att_res[i]` (between attention and MLP), together with `g_x0`.
The animation uses these to show gradients flowing down the residual stream.

## GptTrace fields

| Field | Meaning |
|---|---|
| `idx` | input tokens (B, T) |
| `x0`, `x_att[i]`, `x_mlp[i]` | residual stream after embedding / after attention / after MLP of layer i |
| `att[i]` | attention probabilities (B, H, T, T) |
| `probs` | next-token distribution (B, T, V) |
| `cache` | per-layer tensors for backward (not serialised) |
| `loss`, `loss_pos` | mean loss, per-position loss (0 at padding) |
| `g_x0`, `g_att_res`, `g_mlp_res`, `g_att` | gradients for the visualisation |
| `grads` | dict of parameter gradients, same keys as `p` |

## Optimiser and sampling

- `adam_step(grads, lr, b1=0.9, b2=0.99)` keeps first and second moments per
  parameter and a step counter `t` for bias correction (ε = 1e-8).
  `train_batch` is backward plus one Adam step.
- `generate(prefix, rng, temperature, stop=0)` re-runs the full forward pass
  for each new character. It divides the log-probabilities of the last
  position by `max(temperature, 1e-3)` and samples until the stop token `.`
  is produced or the context is full.

## Tests

`test_transformer_gradients` perturbs every parameter (so LayerNorm gains and
biases are non-trivial), pads part of one sequence with −1 targets, and checks
4 random entries of every parameter against central finite differences, with a
relative error below 1e-5. It runs for configurations (d=8, H=2, L=1) and
(d=12, H=3, L=2). See the [test suite](../testing/test-suite.md).
