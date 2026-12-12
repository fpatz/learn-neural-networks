---
type: subsystem
title: "Corpus mode: web API, subprocesses and run monitoring"
description: How corpus_app.py launches the prepare and train scripts as child processes, reads their run folders incrementally, detects dead runs, caches the tokenizer and latest checkpoint, and serves generation, scoring and tokenizer endpoints to corpus/main.js.
tags: [corpus, api, subprocess, polling, flask-blueprint]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T21:01:07.034Z
sources:
  - id: openwiki-source-7feb880a539a79c00d5e94cd
    resource: repo://src/learn_neural_networks/corpus_app.py
  - id: openwiki-source-9c2bb11fede9a7843af453c5
    resource: repo://src/learn_neural_networks/static/js/corpus/main.js
generated: { by: "pi", at: "2026-12-12T21:01:07.034Z" }
---

# Corpus mode: web API, subprocesses and run monitoring

`corpus_app.py` provides the `/api/corpus` blueprint behind the `/corpus` page.
Unlike the image and text modes, the web process does **not** train anything
itself. It starts the [preparation script](data-preparation.md) and the
[MLX trainer](mlx-model-and-training.md) as child processes, watches the files
they write, and loads the latest checkpoint on demand for interactive
generation.

## Paths

- `CORPUS = DATA_DIR / "corpus"`: output of `prepare.py`.
- `RUNS = DATA_DIR / "corpus_runs"`: one directory per training run.
- `DATA_DIR / "prepare.log"`, `DATA_DIR / "train.log"`: stdout/stderr of the
  most recent child process of each kind (truncated on each launch).
- `DATA_DIR / "prepare_status.json"`: progress written by `prepare.py --status`.

## Launching children

`py_module(module, *args)` runs `sys.executable -m learn_neural_networks.corpus.<module>`
with output redirected into the log file. Only fixed module names are used,
and the arguments are built by the server.

- `POST /prepare` refuses with 409 if a preparation process is still alive.
  Otherwise it starts `prepare --status DATA_DIR/prepare_status.json`.
- `POST /train` accepts `size` (a key of `PRESETS`) and `minutes` (clamped to
  0.5–60). It requires MLX, a prepared `train.bin`, and no live training
  process; each failure returns 409. It creates the run id
  `YYYYmmdd-HHMMSS-<size>`, makes the run folder, starts `train --run … --size … --minutes …`,
  writes the child's pid to `pid.json` and marks the run as `active`.
- `POST /stop` sends `terminate()` (SIGTERM) to a live trainer. The trainer
  then finishes its step, evaluates and saves before exiting.

Only one preparation process and one training process can run at a time per
server. The `Popen` handles live in the in-memory `CorpusSession`, so after a
server restart the server no longer knows about a still-running child. Its run
folder, however, keeps updating.

## Run state and liveness

`run_state(run_id)` reads `status.json` (defaulting to `{"state": "starting"}`).
If the state is `running` or `starting` but the pid from `pid.json` no longer
exists (`os.kill(pid, 0)` fails), the state is reported as **`interrupted`**.
This detects crashed or killed trainers that never wrote a final status.

`runs()` lists every run directory that has a `settings.json` (newest first by
name), with size, minutes, params, status and the last `val_loss` from
`evals.jsonl`.

Run ids from requests are validated by `run_dir()`: they must match
`^[\w-]{1,64}$` and name an existing directory under `RUNS`, or the request gets
404. This prevents path traversal through the `run` parameter.

## Incremental reading of JSONL files

`GET /runs/<id>?metrics_since=N&evals_since=M` returns only new lines of
`metrics.jsonl` and `evals.jsonl`, plus `metrics_next` / `evals_next` cursors.
`_read_lines` stops at a line without a trailing newline (still being written,
so it is picked up next time) and skips corrupt lines. The browser keeps the
cursors and appends the results, so a long run is never re-downloaded.

## Caches

- **Tokenizer**: `tokenizer()` loads `CORPUS/tokenizer.json` and reloads it
  when the file's mtime changes. A missing file returns 409 "not been prepared".
- **Model**: `model(run_id)` loads `run/model/` via `corpus.model.load` and
  reloads it when `weights.safetensors` has a newer mtime. Only **one** model
  is kept in memory; selecting another run replaces it. This works with the
  trainer's atomic checkpoint writes.

`mlx`, `tokenizers` and `corpus.model` are imported lazily inside functions,
so the rest of the app runs on machines without MLX. `/status` reports
`mlx: false` there, and `/train` refuses.

## Inference endpoints

| Endpoint | Purpose |
|---|---|
| `GET /status` | MLX availability, `prepared`, `meta.json`, source folder and whether it exists, preparation progress (plus `finished`/`exit_code` once the child exits), run list, active run |
| `POST /tokenize` | token ids and texts for up to 5000 characters |
| `GET /vocab` | text of every token id, so the browser can decode ids stored in `evals.jsonl` |
| `POST /passages` | ids and texts of the held-out passages (≤ 257 tokens) and the fixed prompts from `meta.json` |
| `POST /generate` | continue a `prompt` (text) or an explicit `ids` list (used for branching); returns per-token probability, entropy and alternatives from `model.sample`. An empty prompt starts from `<\|doc\|>`. `n` ≤ 300, temperature 0.05–2.0, optional `seed` |
| `POST /score` | per-token surprise and top guess for a pasted text (≤ `context + 1` tokens; at least 2) |

## Frontend polling (`static/js/corpus/main.js`)

- `init()` loads the status, vocab and passages, then selects the active run
  (or the newest one) and starts `loop()`.
- `loop()` runs every second. While the selected run is `running`/`starting`
  or the server reports an active run, it calls `pollRun()` with the stored
  cursors and refreshes `/status` once the run stops. Errors are swallowed so
  the page survives a server restart.
- `prepare()` polls `/status` every 700 ms until preparation is finished. A
  non-zero exit code is shown as "failed … see data/prepare.log".
- New evaluations advance the checkpoint slider when "follow latest" is on.
  The heat map and timeline are drawn from the stored evals. No model call is
  needed to replay history.

See [system architecture](../architecture/overview.md) for how this blueprint
is registered alongside the other modes.
