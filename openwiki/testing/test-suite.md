---
type: testing
title: Test suite
description: What the pytest suite verifies (finite-difference gradient checks for the MLP, CNN and TinyGPT, the corpus cleaning rules and language filter, and the MLX model helpers), how to run it, and how to extend it.
tags: [testing, pytest, gradient-check, corpus]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T21:01:07.034Z
sources:
  - id: openwiki-source-05ccef8d4cf1698187f20464
    resource: repo://pyproject.toml
  - id: openwiki-source-a0c7f80f4081fd86e71e3497
    resource: repo://tests/test_corpus.py
  - id: openwiki-source-0d4ca801912c1d64143fdbe3
    resource: repo://tests/test_gradients.py
generated: { by: "pi", at: "2026-12-12T21:01:07.034Z" }
---

# Test suite

The suite is small and focused on the parts where a silent bug would teach
wrong things: hand-written backpropagation and the corpus cleaning rules. The
Flask APIs and the JavaScript frontend have no automated tests.

## Running

```bash
uv run pytest -q        # 11 tests (incl. the MLX test on Apple silicon), < 1 s
```

`pytest` is in the `dev` dependency group of `pyproject.toml`. Tests import
the package as `learn_neural_networks`, so run them through `uv run` (or an
environment where the package is installed).

## Gradient checks (`tests/test_gradients.py`)

The shared helper `_check(net, params, grads, x, y, rng, n_probe)` picks random
entries of each parameter array, and for each one:

1. nudges it by ±1e-5 in place;
2. recomputes the loss via `net.backward(x, y).loss`;
3. restores the entry;
4. compares the central difference with the analytic gradient using the
   relative error `|num − g| / max(1e-8, |num| + |g|)`.

It returns the worst relative error.

| Test | Model | Variants | Tolerance |
|---|---|---|---|
| `test_mlp_gradients` | `MLP([9, 5, 4, 3])` | sigmoid, tanh, relu, leaky_relu | < 1e-6 |
| `test_cnn_gradients` | `CNN(8, [3, 4], [5], 3)` (two conv+pool layers, one dense layer) | kernel 3 and 5 | < 1e-6 |
| `test_transformer_gradients` | `TinyGPT(vocab=7, context=6)` | (d=8, H=2, L=1), (d=12, H=3, L=2) | < 1e-5 |

The transformer test first adds noise to *every* parameter, so LayerNorm gains
and biases are not at their trivial initial values. It also marks the last
two targets of one sequence as `-1`, checking that padding is ignored in both
the loss and the gradients. The CNN test checks parameters in `net.params()`
order, matching how `apply_trace` pairs parameters with gradients.

See [MLP and CNN](../models/mlp-and-cnn.md) and
[TinyGPT](../models/tiny-transformer.md) for the maths being verified.

## Corpus tests (`tests/test_corpus.py`)

- `test_clean_reflows_dehyphenates_and_drops_debris` builds a synthetic PDF
  text with a repeated page header, a hyphenated line break, a citation marker,
  table debris, a page number and a trailing reference list. It asserts that
  `clean()` de-hyphenates and reflows the text, strips `[12]`, removes the
  header, rejects the table line and cuts the references.
- `test_language_filter` checks that `is_english` accepts English prose and
  rejects German.
- `test_mlx_model_helpers` is skipped via `pytest.importorskip("mlx.core")`
  when MLX is not installed. It builds a tiny MLX GPT and checks `score` shapes
  and positivity, `top_next` ordering and the entropy bound, and that `sample`
  can generate 30 tokens with a 16-token context.

See [data preparation](../corpus-mode/data-preparation.md) and
[MLX model](../corpus-mode/mlx-model-and-training.md).

## Extending

- **New layer or model type:** expose `backward(x, y)` returning a trace with a
  `.loss`, list its parameters and gradients in matching order, and add a
  parametrised `_check` test. A relative error around 1e-6 (float64) is the
  expected bar.
- **New cleaning rule:** add a line to the synthetic text in the cleaning test,
  with an assertion for it.
- **API behaviour:** there is no harness yet. `create_app()` returns a plain
  Flask app, so Flask's `test_client()` would work, but image and text
  endpoints need a downloaded dataset under `LNN_DATA_DIR`.
