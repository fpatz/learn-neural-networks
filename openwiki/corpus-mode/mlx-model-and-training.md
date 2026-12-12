---
type: subsystem
title: "Corpus mode: MLX GPT and timed training runs"
description: The MLX GPT used in corpus mode (presets, tied output layer, atomic checkpoints, score/sample helpers) and the time-budgeted training process that writes status, metrics, evaluations and checkpoints into a run folder.
tags: [corpus, mlx, gpt, training, checkpoints]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T21:01:07.034Z
sources:
  - id: openwiki-source-6a962aadbccee2d7cbd5e140
    resource: repo://src/learn_neural_networks/corpus/model.py
  - id: openwiki-source-1e3ae09ea7e490cb8628a103
    resource: repo://src/learn_neural_networks/corpus/train.py
  - id: openwiki-source-a0c7f80f4081fd86e71e3497
    resource: repo://tests/test_corpus.py
generated: { by: "pi", at: "2026-12-12T21:01:07.034Z" }
---

# Corpus mode: MLX GPT and timed training runs

Corpus mode trains a real (if small) GPT on the Mac GPU with
[MLX](https://github.com/ml-explore/mlx). Unlike the NumPy models, it shows no
inner workings, only token-level behaviour. Two modules are involved:

- `corpus/model.py` defines the model plus inference helpers. The web server
  imports it for generation and scoring.
- `corpus/train.py` is a standalone training process, launched by the
  [corpus web API](web-api-and-runs.md) or by hand.

Both need the `mlx` package, which `pyproject.toml` installs only on
`arm64`/`darwin`.

## Model (`corpus/model.py`)

`PRESETS` maps a size name to `(width, layers, heads, context)`:

| preset | d | layers | heads | context |
|---|---|---|---|---|
| tiny | 192 | 4 | 4 | 256 |
| small | 256 | 6 | 4 | 256 |
| medium | 384 | 6 | 6 | 256 |

`GPT` is a standard pre-LayerNorm decoder:

- token and learned position embeddings;
- `Block`s with fused QKV, `mx.fast.scaled_dot_product_attention` with an
  additive causal mask, and a 4× GELU MLP;
- a final LayerNorm.

The output projection **reuses the token embedding** (`self.tok.as_linear`),
so input and output weights are tied. Compare the NumPy
[TinyGPT](../models/tiny-transformer.md), which has a separate `Wout`, ReLU
and hand-written gradients.

### Checkpoints

`save()` writes `weights.tmp.safetensors` and then `replace()`s it onto
`weights.safetensors`, so a reader never sees a half-written file. It also
writes `config.json` (the `GPTConfig` dataclass). `load()` rebuilds the model
from `config.json`, loads the weights and switches to eval mode. The web
server relies on the weights file's mtime to notice new checkpoints.

### Inference helpers

- `log_probs(model, ids)` returns log-softmax for every position of the
  **last `context` tokens**. Longer inputs are truncated from the left, which
  is why sampling past the context length works.
- `score(model, ids)` returns the per-token surprise `−ln p(ids[i+1] | ids[≤i])`
  and the model's top guess for each position, using at most `context + 1`
  tokens.
- `top_next(...)` returns the top-k next tokens, their probabilities after
  temperature, and the entropy.
- `sample(model, ids, n, temperature, rng, k_alt=5, stop=None)` generates `n`
  tokens. For each one it records the chosen id, its probability, the entropy
  and the top `k_alt` alternatives. The UI's "click a token to branch" feature
  depends on these alternatives. Sampling uses a NumPy `Generator`, so a fixed
  seed gives a reproducible continuation for a fixed model.

## Training process (`corpus/train.py`)

```bash
uv run python -m learn_neural_networks.corpus.train --run DIR --minutes 5 --size small \
    [--batch 32] [--lr 2e-3] [--eval-every 15] [--seed 0]
```

### Inputs

The trainer reads `meta.json` and `tokenizer.json` from the prepared corpus
directory ([data preparation](data-preparation.md)) and memory-maps
`train.bin` / `val.bin` as `uint16`. If the corpus is missing, it writes
`status.json` with `state="error"` and exits. Batches are random windows of
`context + 1` tokens. Inputs and targets are shifted by one.

### Optimisation

- AdamW with weight decay 0.1 and betas (0.9, 0.95).
- Gradient clipping to global norm 1.0.
- Mean cross-entropy loss.

The learning rate is **scheduled by wall-clock time, not by step**: linear
warm-up over `max(3% of budget, 3 s)`, then cosine decay to 10% of the peak,
reached exactly when the budget ends. Every run therefore finishes with a
fully decayed learning rate, regardless of hardware speed.

### Run folder contents

| File | Written | Contents |
|---|---|---|
| `settings.json` | at start | CLI args, parameter count, model config, `budget_s` |
| `status.json` | every ~0.5 s and at the end | `state`, step, elapsed, tokens, budget, params, optional `error`; written via tmp file + `replace` |
| `metrics.jsonl` | every ~0.5 s | mean training loss since the last record, current lr |
| `evals.jsonl` | at step 0, every `--eval-every` s, and at the end | validation loss on 48 fixed windows, a 40-token sample per fixed prompt (always seed 7), per-token surprise + top guess on the held-out passages |
| `model/` | with every evaluation | latest checkpoint (`save()`) |

Re-using the same sampling seed for every evaluation means the training
timeline shows the model changing, not the dice. The UI's checkpoint slider
replays `evals.jsonl`.

### Lifecycle and stopping

`SIGTERM` and `SIGINT` only set a `STOP` flag. The loop finishes its current
step, runs a final evaluation and checkpoint, and writes
`state="stopped"` (or `"done"` when the budget ran out). Any exception writes
`state="error"` with the message and re-raises. The web API's "stop" button
sends `terminate()`, i.e. SIGTERM. A process that dies without writing a final
status is reported as `interrupted` by the web server's liveness check (see
[web API and runs](web-api-and-runs.md)).

## Tests

`tests/test_corpus.py::test_mlx_model_helpers` builds a tiny GPT and checks the
shapes from `score`, the ordering and entropy bound from `top_next`, and that
`sample` can generate past the context length. It is skipped when `mlx.core`
cannot be imported.
