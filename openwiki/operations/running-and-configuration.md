---
type: operations
title: Running and configuration
description: How to install and start the playground, its CLI flags and environment variables, the layout of the data directory, platform requirements (Python 3.14, MLX on Apple silicon), and the security and concurrency assumptions of this single-user local tool.
tags: [operations, configuration, cli, environment, data-directory]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T21:01:07.034Z
sources:
  - id: openwiki-source-ea70eb6c045047448e446296
    resource: repo://.gitignore
  - id: openwiki-source-05ccef8d4cf1698187f20464
    resource: repo://pyproject.toml
  - id: openwiki-source-cc2c708bd9cfac4db446c5f4
    resource: repo://src/learn_neural_networks/__init__.py
  - id: openwiki-source-b9d093c53e7e93e569032b6f
    resource: repo://src/learn_neural_networks/app.py
  - id: openwiki-source-7feb880a539a79c00d5e94cd
    resource: repo://src/learn_neural_networks/corpus_app.py
  - id: openwiki-source-f9da8374d9e55f32200f2aa4
    resource: repo://src/learn_neural_networks/corpus/prepare.py
  - id: openwiki-source-3a9aea9a909ca6abbe2fcdcd
    resource: repo://src/learn_neural_networks/datasets.py
generated: { by: "pi", at: "2026-12-12T21:01:07.034Z" }
---

# Running and configuration

## Requirements and install

- Python **≥ 3.14** (`requires-python` in `pyproject.toml`; `.python-version`
  pins it for `uv`).
- Runtime dependencies: `flask`, `numpy`, `tokenizers`, and `mlx`. The marker
  `platform_machine == 'arm64' and sys_platform == 'darwin'` installs `mlx`
  only on Apple-silicon Macs. Everywhere else the image and text modes work
  normally, while the corpus mode reports that MLX is unavailable and refuses
  to train.
- Dev dependency: `pytest`. The project is built with `uv_build`, and `uv.lock`
  pins versions.

## Starting the server

```bash
uv run learn-neural-networks                         # http://127.0.0.1:5050
uv run learn-neural-networks --port 8000 --host 0.0.0.0
uv run learn-neural-networks --debug                 # Flask debug mode
```

The console script `learn-neural-networks` maps to
`learn_neural_networks:main`, which imports `app.main` lazily. `main()` parses
`--host` (default `127.0.0.1`), `--port` (default `5050`) and `--debug`, then
runs `create_app().run(..., threaded=True)` on Flask's development server.
There is no production WSGI configuration.

The corpus scripts can also be run directly (see
[data preparation](../corpus-mode/data-preparation.md) and
[MLX training](../corpus-mode/mlx-model-and-training.md)):

```bash
uv run python -m learn_neural_networks.corpus.prepare [--source DIR]
uv run python -m learn_neural_networks.corpus.train --run data/corpus_runs/my-run --minutes 5 --size small
```

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `LNN_DATA_DIR` | `<repo>/data` (computed as two levels above the package directory) | root for all downloaded datasets, corpus outputs, run folders and logs |
| `LNN_CORPUS_SOURCE` | `~/Projects/corpus-harvester/corpus` | harvested text collection read by `corpus.prepare` (its `Zotero/` subfolder) |

Both are read at import time. Set them before starting the server.

## Data directory layout

`data/` is git-ignored. It contains:

```
data/
  mnist.npz, cats_dogs.npz, names.txt    dataset caches (downloaded from the UI)
  corpus/                                 tokenizer.json, train.bin, val.bin, meta.json
  corpus_runs/<YYYYmmdd-HHMMSS-size>/     settings.json, status.json, pid.json,
                                          metrics.jsonl, evals.jsonl, model/
  prepare.log, train.log                  output of the latest child processes
  prepare_status.json                     corpus preparation progress
```

Deleting a dataset cache file makes the UI offer the download again. Deleting
a run folder removes the run from the corpus run list.

## Concurrency, state and security assumptions

- The tool is designed as **local and single-user**. The image and text
  modes each keep exactly one in-memory network. Two browser tabs on the same
  mode share and control the same network, which is what lets a reload
  resume training. Restarting the server loses those networks. Corpus runs
  persist on disk.
- Each mode serialises requests with its own lock. A long `/api/train` call
  blocks other requests to the same mode until it returns (`steps` ≤ 2000).
- There is no authentication. Binding to `0.0.0.0` exposes endpoints that
  start downloads and launch training subprocesses. The code includes some
  guards, but they are not an access-control layer:
  - downloads only from fixed https URLs;
  - a CIFAR checksum check plus a restricted unpickler;
  - validated corpus run ids;
  - subprocesses only for fixed module names.

See [datasets](../data/datasets.md) for the download safeguards and
[corpus web API](../corpus-mode/web-api-and-runs.md) for the subprocess handling.
