---
type: subsystem
title: "Image mode: training session and JSON API"
description: The single in-memory image-classification Session in app.py (build validation, data ordering, augmentation, EMA metrics, cached evaluation, history) and the /api endpoints that return weights, gradients and per-sample traces for the browser animation.
tags: [image-mode, api, session, training, serialisation]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T21:01:07.034Z
sources:
  - id: openwiki-source-b9d093c53e7e93e569032b6f
    resource: repo://src/learn_neural_networks/app.py
generated: { by: "pi", at: "2026-12-12T21:01:07.034Z" }
---

# Image mode: training session and JSON API

The image classification mode at `/` is implemented in `app.py`. A single
`Session` object (created in `create_app()`) holds the prepared dataset, one
network (an [MLP or CNN](../models/mlp-and-cnn.md)) and the training counters.
All endpoints take `sess.lock` while they touch it (see
[system architecture](../architecture/overview.md)).

## Building a network (`POST /api/build`)

`Session.build(cfg)` validates the request against `LIMITS` (also sent to the
browser by `/api/datasets`):

- `dataset` must be a registered key and already downloaded. Otherwise the
  request fails with 409 "not downloaded yet".
- `model` is `mlp` or `cnn`.
- **MLP**: `resolution` 3–12 (every pixel is a drawn input neuron), up to 5
  hidden layers of 1–32 neurons, `activation` ∈ sigmoid/tanh/relu/leaky_relu.
- **CNN**: `resolution` 16–32, 1–3 conv layers with 1–16 filters, up to 2 dense
  layers, `kernel` 3 or 5, and `resolution` divisible by `2^#conv` because each
  conv layer is followed by one 2×2 pooling.
- `seed` defaults to a random value and is stored in `cfg`, so a network can be
  reproduced.

Integer and float fields are **clamped**, not rejected (see `app_util`).
The prepared data is reused unless the dataset or resolution changed. On
re-preparation, a fixed evaluation subset is chosen: `EVAL_SIZE = 2000` test
indices from a seed-0 permutation. Building resets all counters and history
and records an initial metrics point (the accuracy of the untrained network).

## Hyperparameters (`POST /api/hyper`)

`set_hyper` updates `lr` (1e-5–10, default 0.5), `momentum` (0–0.99) and
`batch_size` (1–512) without rebuilding, keeping previous values for omitted
keys.

## Data order, augmentation and metrics

- `next_indices(n)` walks a random permutation of the training set and draws a
  new one (incrementing `epoch`) when exhausted. A batch can span an epoch
  boundary.
- `augment(x)` randomly mirrors half the images horizontally, **only for
  `cats_dogs`** (a mirrored 3 is not a 3).
- `track()` keeps exponential moving averages of loss and training accuracy
  with the factor `a = 1 − 0.98^n`. The smoothing horizon is measured in
  *samples*, so curves are comparable across batch sizes.
- `evaluate(max_age)` computes test accuracy and a confusion matrix on the
  fixed eval subset. It re-uses a result younger than `max_age` seconds.
  Continuous training passes `max_age=1.0`, so the test set is evaluated at most
  once per second instead of every frame.
- `record()` appends `{step, samples, loss, train_acc, test_acc}` to `history`.
  Beyond 3000 points it keeps the first point, every second older point and the
  last 500, which keeps the chart payload bounded.

## Endpoints

| Endpoint | Learns? | What it does |
|---|---|---|
| `GET /api/datasets` | – | image datasets with download status, plus `LIMITS` |
| `POST /api/datasets/<key>/download` | – | start/poll a background download ([datasets](../data/datasets.md)) |
| `POST /api/build` | – | build a fresh network; returns state + history |
| `GET /api/state` | – | current network or `{"built": false}`; used to restore the page after a reload |
| `POST /api/hyper` | – | change lr / momentum / batch size |
| `POST /api/sample` | no | pick a sample (`split`, optional `index` or `label`) and return its forward+backward trace |
| `POST /api/step` | yes | **one plain SGD step on a single training sample** (momentum forced to 0); returns the trace before, the gradients, the new weights, and a trace *after* the update with `p_before` / `p_after` for the correct class |
| `POST /api/train` | yes | `steps` (1–2000) mini-batch steps with the configured batch size, lr and momentum; returns new weights, gradients of the last batch, and the trace of one random `showcase` training sample |
| `POST /api/predict` | no | classify a user image of raw size × raw size grey values 0–255, preprocessed exactly like the dataset |

`/api/step` exists for the animation. A single sample without momentum makes
the "weights morph from old to new" picture match `w ← w − η·∂L/∂w` exactly.
It still updates the EMA metrics and history.

## Serialisation

- `model_json(net)` sends the sizes, weights and biases. For a CNN, the
  **dense chain shown in the browser has one node per final feature map**: the
  first dense matrix `(F·h·w, n)` is summed over map positions into `(F, n)` by
  `_agg_first_dense`, and the kernels `K`, `kb`, `filters`, `kernel`, `map_res`
  and `flat` are added.
- `trace_json(net, tr, row)` serialises one sample:
  - MLP: `acts`, `zs`, and (if backward ran) `deltas` with 7 digits.
  - CNN: `input` (un-centred by +0.5), `conv` and `pool` maps in compact
    `{s, v}` form, dense-chain `acts` whose first entry is each final map's mean
    activation, plus `conv_delta` and `pool_grad`.
- `grads_json` sends the MLP `grad_w` as rounded lists. For a CNN it sends
  normalised `grad_w` (with the same first-layer aggregation) and `grad_k`
  values only (the scale is dropped), because the browser only needs relative
  magnitudes for colouring.

How the browser consumes these payloads is described in
[frontend visualisation](../frontend/visualization.md).
