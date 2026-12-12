---
type: quickstart
title: Quickstart
description: Orientation for the learn-neural-networks repository, a local Flask playground that animates how an MLP, a CNN and a tiny transformer learn (NumPy), plus an MLX GPT trained on a private document library. Covers how to run and test it, and which wiki page to read for which task.
tags: [quickstart, overview, navigation]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T21:01:07.034Z
sources:
  - id: openwiki-source-05ccef8d4cf1698187f20464
    resource: repo://pyproject.toml
  - id: openwiki-source-b9d093c53e7e93e569032b6f
    resource: repo://src/learn_neural_networks/app.py
  - id: openwiki-source-9817e099ea09eb35d5319eeb
    resource: repo://src/learn_neural_networks/network.py
  - id: openwiki-source-c1aa248f8dcdd585fda58fb0
    resource: repo://src/learn_neural_networks/transformer.py
generated: { by: "pi", at: "2026-12-12T21:01:07.034Z" }
---

# Quickstart

**learn-neural-networks** is a local web playground that shows how neural
networks learn. The models are written from scratch in NumPy with hand-written
backpropagation, so every number the browser animates is exactly what the
code computed. There are three modes:

| Mode | URL | What you see |
|---|---|---|
| Image classification | `/` | MLP or CNN on MNIST or cats-vs-dogs (CIFAR-10), down-sampled to a few pixels; animated forward pass, loss, backprop and weight update |
| Text | `/text` | a character-level GPT learning to invent baby names; residual stream, attention, gradients, Adam update, generation |
| Your library | `/corpus` | a small MLX GPT (Apple silicon) trained on your own Zotero PDF texts; token-level generation, surprise heat maps across checkpoints |

## Run and test

```bash
uv run learn-neural-networks              # → http://127.0.0.1:5050  (--host, --port, --debug)
uv run pytest -q                          # gradient checks + corpus tests
```

Datasets are downloaded from the UI into `./data` (override with
`LNN_DATA_DIR`). Python ≥ 3.14 is required. MLX (corpus mode only) is
installed only on Apple-silicon Macs. Details:
[running and configuration](operations/running-and-configuration.md).

## Code map

```
src/learn_neural_networks/
  __init__.py        console-script entry → app.main
  app.py             Flask app, image-mode Session and /api endpoints
  app_util.py        JSON rounding/compaction, clamping validators, ApiError
  network.py, cnn.py NumPy MLP and CNN
  transformer.py     NumPy TinyGPT
  text_app.py        /api/text blueprint
  datasets.py        dataset registry, downloads, preprocessing, name encoding
  corpus/            prepare.py (cleaning + BPE), model.py (MLX GPT), train.py (timed run)
  corpus_app.py      /api/corpus blueprint, subprocess control, run monitoring
  static/            index.html, text.html, corpus.html + ES modules in js/
tests/               test_gradients.py, test_corpus.py
```

## Where to look for a task

| Task | Read |
|---|---|
| Understand how the pieces fit together | [System architecture](architecture/overview.md) |
| Change the MLP/CNN maths, activations, initialisation or optimiser | [NumPy MLP and CNN](models/mlp-and-cnn.md) |
| Change the transformer (attention, LayerNorm, Adam, sampling) | [TinyGPT](models/tiny-transformer.md) |
| Add an image dataset or change down-sampling | [Datasets](data/datasets.md) |
| Change image-mode limits, endpoints, metrics or JSON payloads | [Image mode API](image-mode/session-and-api.md) |
| Change text-mode limits, endpoints or payloads | [Text mode API](text-mode/session-and-api.md) |
| Change how PDF text is cleaned or tokenised | [Corpus data preparation](corpus-mode/data-preparation.md) |
| Change the MLX model, presets, LR schedule or what a run writes | [MLX GPT and training runs](corpus-mode/mlx-model-and-training.md) |
| Change how runs are started, stopped, monitored or queried | [Corpus web API and runs](corpus-mode/web-api-and-runs.md) |
| Change animations, canvas views, panels or keyboard shortcuts | [Frontend visualisation](frontend/visualization.md) |
| Env vars, data directory, platform, security assumptions | [Running and configuration](operations/running-and-configuration.md) |
| Add or run tests | [Test suite](testing/test-suite.md) |

## Key conventions

- **Server computes, browser animates.** Models keep full traces, the APIs
  serialise one sample of them, and the JS replays them. Never duplicate model
  maths in JavaScript.
- **One in-memory network per mode, one lock per session.** It is a local,
  single-user tool, and reloading the page restores the current network from
  the server.
- **Numeric request fields are clamped** into allowed ranges, not rejected.
  Errors are returned as `{"error": …}` JSON with 400/404/409 statuses.
- **Gradients must pass the finite-difference tests.** Any change to a backward
  pass should keep `tests/test_gradients.py` green.
