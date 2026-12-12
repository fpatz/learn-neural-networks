---
type: model
title: NumPy MLP and CNN
description: The hand-written fully connected network (network.py) and convolutional network (cnn.py). Covers forward and backward formulas, the trace objects kept for visualisation, initialisation, max-pool gradient routing, SGD with momentum, and the invariants the API relies on.
tags: [mlp, cnn, numpy, backpropagation, models]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T21:01:07.034Z
sources:
  - id: openwiki-source-8af3e73584805f48ba53086e
    resource: repo://src/learn_neural_networks/cnn.py
  - id: openwiki-source-9817e099ea09eb35d5319eeb
    resource: repo://src/learn_neural_networks/network.py
  - id: openwiki-source-0d4ca801912c1d64143fdbe3
    resource: repo://tests/test_gradients.py
generated: { by: "pi", at: "2026-12-12T21:01:07.034Z" }
---

# NumPy MLP and CNN

Both image classifiers are written from scratch in NumPy. Every
intermediate quantity is kept in a trace object, so the
[image API](../image-mode/session-and-api.md) can send it to the browser
unchanged. Both models share the same public shape:

- `kind` (`"mlp"` / `"cnn"`), `sizes` (the dense layer sizes) and `W`, `b`;
- `forward(x) → trace` and `predict_proba(x)`;
- `backward(x, y) → trace`, which runs a forward pass and then fills in the
  loss, deltas and gradients;
- `apply_trace(tr, lr, momentum)` and `train_batch(x, y, lr, momentum)`.

`apply_trace` raises `ValueError` if the trace has no gradients. The API
can therefore animate a trace from `backward()` and then apply exactly those
gradients.

## MLP (`network.py`)

```
forward   z[l] = a[l-1] @ W[l] + b[l]      a[l] = f(z[l])  (softmax at the output)
loss      L = mean(−log p[correct])        (probabilities clipped at 1e-12)
backward  δ[L] = (p − y) / n               δ[l] = (δ[l+1] @ W[l+1]ᵀ) · f'(z[l])
grads     ∂L/∂W[l] = a[l-1]ᵀ @ δ[l]         ∂L/∂b[l] = Σ δ[l]
```

- Hidden activations: `sigmoid` (input clipped to ±50), `tanh`, `relu`,
  `leaky_relu` (slope 0.05). The output layer is always softmax with
  cross-entropy, so the output delta is simply `p − y`.
- `activate_grad` uses the already-computed activation for sigmoid/tanh.
- Initialisation: normal with std `√(2/n_in)` for ReLU-like activations (He)
  and `√(1/n_in)` otherwise (Xavier-ish). Biases start at zero. The seed is
  explicit, so networks are reproducible.
- `Trace` holds `zs` (one per non-input layer), `acts` (`acts[0]` is the
  input), and after backward `deltas`, `grad_w`, `grad_b` and `loss`. Because δ
  is divided by the batch size, the gradients are those of the *mean* loss.
- Update: plain SGD `W −= lr·g`, or classical momentum
  `v = μv − lr·g; W += v` with per-parameter velocity buffers.

A network with no hidden layers (`sizes = [res², n_classes]`) is plain
softmax (logistic) regression, which the UI offers as an experiment.

## CNN (`cnn.py`)

Architecture: input `1×R×R` → n × [conv k×k, F filters, *same* padding →
ReLU → 2×2 max-pool] → flatten → dense ReLU layers → softmax.

- **Invariant:** `R` must be divisible by `2^n`. The constructor raises
  `ValueError` otherwise, and the API checks the same rule first to give a
  friendlier error.
- **Input centring:** inputs arrive in [0, 1] and are shifted by −0.5 in
  `forward`, which makes training much easier. The API adds 0.5 back when
  serialising the input image.
- **Convolution as im2col:** `sliding_window_view` over the padded input
  gives `(N, C, H, W, k, k)` windows. `einsum("nchwij,fcij->nfhw")` computes
  all positions at once. The padded inputs are kept in `conv_in` for the
  backward pass.
- **Pooling:** a reshape to `(N, F, H/2, 2, W/2, 2)` followed by `max`.
- He initialisation for kernels (`√(2/(C·k²))`) and dense weights. All
  parameters are exposed in a fixed order via `params()` = `[*K, *kb, *W, *b]`,
  which the update and the gradient test both rely on.

Backward:

1. The dense part is identical to the MLP with ReLU. The gradient with
   respect to the flattened maps is reshaped back to the last pooled maps.
2. **Un-pooling:** the gradient goes only to the position(s) that were the
   maximum in each 2×2 block. Ties split the gradient evenly.
3. Multiply by ReLU′ to get the conv delta `δ = ∂L/∂z`.
4. Kernel gradient: `∂L/∂K[f,c,i,j] = Σ_{n,y,x} δ[n,f,y,x] · a_in[n,c,y+i,x+j]`.
   Each kernel collects blame from every position (the "weight sharing" the
   UI visualises).
5. The gradient for the previous layer is a *full* correlation of the
   zero-padded δ with the 180°-rotated kernels.

`CnnTrace` stores `x`, `conv_in`, `conv_z`, `conv_a`, `pool`, the dense `zs` /
`acts`, and after backward `conv_delta`, `pool_grad`, `deltas`, `grad_k`,
`grad_kb`, `grad_w`, `grad_b`, `loss`. `predict_proba` evaluates in chunks of
1000 to bound memory when scoring the test subset.

The CNN's activation is always ReLU (`self.activation = "relu"`), and the API
ignores any requested activation for CNNs.

## Correctness checks

`tests/test_gradients.py` compares analytic gradients with central finite
differences at random parameter entries:

- MLP for all four activations;
- CNN with 3×3 and 5×5 kernels;

each with a relative error below 1e-6. See the [test suite](../testing/test-suite.md).
The same approach covers the [transformer](tiny-transformer.md).
