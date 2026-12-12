---
type: subsystem
title: "Text mode: transformer session and JSON API"
description: The TextSession and /api/text blueprint in text_app.py. Covers build limits, Adam hyperparameters, validation loss caching, the sample/step/train/generate endpoints, how traces are trimmed to a name's real length, and which weights and gradients are sent to the browser.
tags: [text-mode, transformer, api, session, flask-blueprint]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T21:01:07.034Z
sources:
  - id: openwiki-source-3a9aea9a909ca6abbe2fcdcd
    resource: repo://src/learn_neural_networks/datasets.py
  - id: openwiki-source-76b4dbd645c83196dd05a87e
    resource: repo://src/learn_neural_networks/text_app.py
generated: { by: "pi", at: "2026-12-12T21:01:07.034Z" }
---

# Text mode: transformer session and JSON API

`text_app.py` provides the `/api/text` blueprint behind the `/text` page. It
follows the same pattern as the [image mode](../image-mode/session-and-api.md):
one in-memory `TextSession` with a lock, JSON endpoints, and traces for the
browser to animate. The model is the NumPy [TinyGPT](../models/tiny-transformer.md),
trained on baby names (see [datasets](../data/datasets.md)).

## Fixed vocabulary and context

- Vocabulary: `datasets.CHARS` = `.` + a–z (27 tokens). `.` is both the start
  and the end marker.
- `CONTEXT = 16`: the longest name has 15 letters, plus the start token.
- `encode(word)` lower-cases and validates user input. It must be 1–15 letters
  a–z, otherwise the request fails with `ApiError`. `decode(tokens)` maps ids
  back to characters.

## Building (`POST /api/text/build`)

- Requires the `names` dataset (409 otherwise). The browser can download it
  through the shared `/api/datasets/names/download` endpoint.
- `d` must be one of `LIMITS["widths"]` = 16/32/48/64, `heads` one of 1/2/4,
  `d % heads == 0`, and `layers` 1–3. Defaults: d=32, heads=4, layers=2.
- `seed` is random unless given and is stored in `cfg`.
- The tokenised dataset (`prepare_text(CONTEXT)`) is loaded once per process and
  reused across rebuilds.
- Building resets counters and history and records an initial validation loss.

Hyperparameters (`POST /api/text/hyper`): `lr` 1e-5–0.1 (default 3e-3) and
`batch_size` 1–512 (default 32). Training always uses Adam.

## Metrics

- `val_loss(max_age)` computes the mean cross-entropy over **all valid positions
  of the whole validation set** in chunks of 512, ignoring padding. Results
  younger than `max_age` seconds are reused, and continuous training passes 1.0.
- The training loss is an EMA with the factor `1 − 0.98^n`, as in the image mode.
- History points `{step, samples, loss, val_loss}` are thinned beyond 3000 with
  the same rule as the image mode.

## Endpoints

| Endpoint | Learns? | What it does |
|---|---|---|
| `GET /limits` | – | `LIMITS` + status of the `names` dataset |
| `POST /build`, `GET /state`, `POST /hyper` | – | as in the image mode |
| `POST /sample` | no | forward+backward of a user `word`, or a random name from `split` (default `val`) |
| `POST /step` | yes | **one Adam step on a single name**; returns the trace before, the gradients, and the trace after, with `loss_before` / `loss_after` |
| `POST /train` | yes | `steps` (1–2000) mini-batches with Adam; returns state, last-batch gradients and a `showcase` trace of a random training name |
| `POST /generate` | no | sample `n` (1–50) names at `temperature` (0.05–3.0), optionally continuing a `prefix`; each name is flagged `known` if it exists in the dataset; with `trace: true` the forward trace of the first name is returned for the generation animation |

## Serialisation

`trace_json(tr, targets, row)` cuts a sequence to its **real length**: the
number of non-padding targets, or the full length when no targets are given
(generation). It sends:

- `tokens`;
- `x0`, `x_att[i]`, `x_mlp[i]` (residual stream, compact `{s, v}`);
- `att[i]` (attention probabilities rounded to 3 digits);
- `probs`.

After backward it also sends `targets`, `loss_pos`, the per-name mean `loss`,
and the gradient fields `g_x0`, `g_att_res`, `g_mlp_res` and `g_att`.

`state()` includes `n_params`, the counters and a `weights` dict. Both weights
and gradients (`grads_json`) are limited to the matrices in `SHOWN_WEIGHTS`:
`E, P, Wqkv, Wo, W1, W2, Wout`, matched by the suffix after the last `.` of
the parameter name. LayerNorm parameters and biases are never sent. Gradients
are sent as normalised values without the scale.

The browser side (`js/text/main.js`, `TextView`, `TextAnimator`) is described
in [frontend visualisation](../frontend/visualization.md).
