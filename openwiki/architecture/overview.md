---
type: architecture
title: System architecture
description: How one Flask process serves three teaching modes (image classifiers, a character-level transformer, and an MLX GPT on a private corpus), each with its own in-memory session, JSON API and static ES-module frontend.
tags: [architecture, flask, sessions, api, frontend]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T21:01:07.034Z
sources:
  - id: openwiki-source-9867ee88763616a7770f4045
    resource: repo://src/learn_neural_networks/app_util.py
  - id: openwiki-source-b9d093c53e7e93e569032b6f
    resource: repo://src/learn_neural_networks/app.py
  - id: openwiki-source-7feb880a539a79c00d5e94cd
    resource: repo://src/learn_neural_networks/corpus_app.py
  - id: openwiki-source-2a9c3cfdeda985071e49fd5f
    resource: repo://src/learn_neural_networks/static/js/common.js
  - id: openwiki-source-76b4dbd645c83196dd05a87e
    resource: repo://src/learn_neural_networks/text_app.py
generated: { by: "pi", at: "2026-12-12T21:01:07.034Z" }
---

# System architecture

`learn-neural-networks` is a local, single-user teaching tool. A single Flask
application serves three independent "modes". Each mode has a server-side
session holding a model, a JSON API, and a static HTML page with vanilla
ES-module JavaScript that animates what the server computed.

| Mode | Page | API prefix | Server module | Model |
|---|---|---|---|---|
| Image classification | `/` (`index.html`) | `/api/…` | `app.py` | NumPy `MLP` / `CNN` ([models](../models/mlp-and-cnn.md)) |
| Text (baby names) | `/text` (`text.html`) | `/api/text/…` | `text_app.py` | NumPy `TinyGPT` ([model](../models/tiny-transformer.md)) |
| Your library (corpus) | `/corpus` (`corpus.html`) | `/api/corpus/…` | `corpus_app.py` | MLX GPT in a subprocess ([training](../corpus-mode/mlx-model-and-training.md)) |

## Composition

`create_app()` builds the Flask app with `static_folder=None` and serves the
three HTML pages plus `/static/<path>` from `STATIC_DIR` by hand. It then
registers the text blueprint and the corpus blueprint. The image-mode routes
are defined directly inside `create_app()` and close over a single `Session`
instance. The blueprints each create their own `TextSession` /
`CorpusSession` in their factory functions. So every app instance has exactly
one session per mode, and nothing is persisted across process restarts except
what the corpus subprocesses write to disk.

The console entry point `learn-neural-networks` → `learn_neural_networks:main`
lazily imports `app.main`, parses `--host/--port/--debug`, and runs Flask with
`threaded=True` (see [running and configuration](../operations/running-and-configuration.md)).

## Concurrency model

Flask is threaded, so each session owns a `threading.Lock`, and every
state-reading or state-mutating endpoint does its work inside `with sess.lock:`.
This serialises training steps, sampling and serialisation for one mode. Long
training loops (`/api/train`, `/api/text/train`) therefore hold the lock for the
whole batch of `steps` and return once. The browser calls them again in a
`requestAnimationFrame` loop rather than the server streaming progress.

The corpus mode is the exception to "compute in-process". Heavy work
(data preparation, MLX training) runs in child Python processes started with
`subprocess.Popen`. The web process only reads the files they write. Dataset
downloads run in daemon threads (see [datasets](../data/datasets.md)).

## Server computes, browser animates

The NumPy models keep every intermediate quantity of a forward/backward pass
in a trace dataclass (`Trace`, `CnnTrace`, `GptTrace`). The API layers
serialise one row of such a trace to JSON, and the frontend replays the phases
(input → forward → loss → backward → update) from those numbers. The browser
never re-implements the maths, so what it shows is exactly what NumPy computed.

Two helpers in `app_util.py` keep payloads small:

- `r(a, digits)` rounds an array to nested lists with limited precision.
- `nr(a, digits)` sends big maps as `{"s": max|a|, "v": a / s}`. The frontend's
  `denorm` in `static/js/common.js` multiplies back by `s`.

## Input validation and errors

`app_util` provides `as_int`, `as_float` and `as_int_list`. They **clamp**
numeric inputs into an allowed range instead of rejecting out-of-range
values, and raise `ApiError` only for non-numeric input. `ApiError` carries an
HTTP status (default 400; 409 is used for "not ready yet" conditions such as
no network built or dataset not downloaded).

`create_app()` installs error handlers that turn errors into
`{"error": message}` JSON:

- `ApiError` → its own status.
- `ValueError` / `TypeError` → 400 `invalid input: …`.
- `FileNotFoundError` → 409.

Blueprint errors are covered by these app-level handlers. The frontend
`api()` helper throws an `Error(data.error)` for any non-OK response, and the
pages show it as a ⚠️ message.

## Frontend shape

Each page loads one ES module entrypoint (`js/main.js`, `js/text/main.js`,
`js/corpus/main.js`). The image and text pages share renderer/animator
infrastructure (`netview.js`, `animator.js`). On load, each page asks the
server for the current state (`/api/state`, `/api/text/state`,
`/api/corpus/status`), so reloading the page or switching tabs resumes the
existing network. See [frontend visualisation](../frontend/visualization.md).

## Where to go next

- Image session and endpoints: [image mode](../image-mode/session-and-api.md)
- Text session and endpoints: [text mode](../text-mode/session-and-api.md)
- Corpus subprocesses and run folders: [corpus web API](../corpus-mode/web-api-and-runs.md)
