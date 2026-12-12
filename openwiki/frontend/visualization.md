---
type: subsystem
title: Frontend visualisation architecture
description: How the static ES-module frontends render and animate server-computed traces. Covers page entrypoints, the canvas views, the Animator phase/tween/cancellation model and its CNN and text subclasses, continuous-training loops, state restore on reload, and keyboard shortcuts.
tags: [frontend, javascript, canvas, animation, visualisation]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T21:01:07.034Z
sources:
  - id: openwiki-source-0d8fad62a3b878f35669b8c2
    resource: repo://src/learn_neural_networks/static/corpus.html
  - id: openwiki-source-1d58ab7c7894e40664aece8e
    resource: repo://src/learn_neural_networks/static/index.html
  - id: openwiki-source-7d7a8ca1880794002468f419
    resource: repo://src/learn_neural_networks/static/js/animator.js
  - id: openwiki-source-184f5ab2ec094e596870d644
    resource: repo://src/learn_neural_networks/static/js/cnnanimator.js
  - id: openwiki-source-2a9c3cfdeda985071e49fd5f
    resource: repo://src/learn_neural_networks/static/js/common.js
  - id: openwiki-source-9f40f40c647db6faadceb070
    resource: repo://src/learn_neural_networks/static/js/main.js
  - id: openwiki-source-d995c1826c78ecc90fff984d
    resource: repo://src/learn_neural_networks/static/js/text/animator.js
  - id: openwiki-source-0b1d5d8afb20495ea6e7ec38
    resource: repo://src/learn_neural_networks/static/js/text/main.js
  - id: openwiki-source-19e1254b33a84c00014a135f
    resource: repo://src/learn_neural_networks/static/text.html
generated: { by: "pi", at: "2026-12-12T21:01:07.034Z" }
---

# Frontend visualisation architecture

The frontend is plain HTML/CSS plus vanilla ES modules with no build step.
`app.py` serves the files directly from `src/learn_neural_networks/static/`
(see [system architecture](../architecture/overview.md)). The browser does
**no model maths**. It renders and animates the numbers in the JSON traces the
server returns (see [image API](../image-mode/session-and-api.md) and
[text API](../text-mode/session-and-api.md)).

## Entrypoints and module map

| Page | Entry module | Views / animators | Panels |
|---|---|---|---|
| `index.html` (`/`) | `js/main.js` | `NetView` + `Animator` (MLP), `CnnView` + `CnnAnimator` (CNN) | `panels.js`: loss chart, receptive-field images, confusion matrix, draw pad, image upload |
| `text.html` (`/text`) | `js/text/main.js` | `TextView` + `TextAnimator` | `text/panels.js`: loss vs. baselines, attention maps, 2-D embedding map, weight matrices |
| `corpus.html` (`/corpus`) | `js/corpus/main.js` | DOM token spans, no canvas network | see [corpus web API](../corpus-mode/web-api-and-runs.md) |

`js/common.js` holds the shared helpers:

- `api()`: GET when there is no body, POST JSON otherwise; throws
  `data.error` on non-OK responses.
- `h()`: a small DOM builder.
- `setRichText()`: explanation HTML parsed with `DOMParser`.
- `fmt`, `sleep`, `nextFrame`.
- `denorm`: decodes the server's compact `{s, v}` arrays.

`js/main.js` predates `common.js` and keeps local copies of `api`, `h`,
`setRichText`, `fmt`, `sleep` and `nextFrame`. A change to one copy should be
mirrored in the other.

## Views

`NetView` (`netview.js`) draws an MLP onto a canvas. It resizes through a
`ResizeObserver` and exposes `hit()` for hover tooltips. All drawing reads a
mutable `view` object with fields such as `acts`, `reveal`, `deltas`,
`deltaReveal`, `W`, `grads`, `gradMix` and `pulses`, which the animator
mutates. Per-layer 0..1 "reveal" and "mix" fields drive the transitions:
fading in activations, or blending edges from weights to gradients.

`CnnView` extends `NetView` with feature-map columns, kernels, pooling and
error maps. The dense chain it draws has one node per final feature map,
matching the server's aggregated `model_json` for CNNs. `TextView`
(`text/view.js`) draws the transformer's residual stream: positions left to
right and layers bottom to top, with attention lines coloured per head
(`HEAD_COLORS`).

## Animator: phases, tweens and cancellation

`Animator` (`animator.js`) plays one training step as a sequence of phases:
`phaseInput` → `phaseForward` → `phaseLoss` → `phaseBackward` → `phaseUpdate`.
It calls `ui.setPhase(name)` to highlight the phase strip and `ui.explain(html)`
to describe the numbers.

- `tween(ms, fn)` drives a `requestAnimationFrame` loop for `ms / ui.speed()`,
  calling `fn(t)` and redrawing each frame.
- **Cancellation by token:** `cancel()` increments `this.token`. A running
  tween rejects with `Cancelled` as soon as it sees a different token. Every
  public method (`trainStep`, `forward`, `showStatic`) cancels the previous
  animation first, so a new action always pre-empts an old one. Callers
  catch `Cancelled` and ignore it.
- **Pause points:** between phases, `checkpoint()` waits on `ui.waitNext()`
  when "pause after each phase" is ticked. The page resolves it from the
  *Next phase* button or the space bar. Unticking the box resolves a pending
  wait.
- `forward(trace, label)` is the short version used for test images and user
  drawings. It shows the loss only when a label is known.
- `showStatic(...)` sets the whole view instantly without animating. It is
  used during continuous training and to draw the initial state.

`CnnAnimator` overrides the input, forward and backward phases to animate
kernels sliding, pooling and error maps (un-pooling, ReLU′). Its `trainStep`
also swaps kernels before and after the step. `TextAnimator` wraps its
timelines in `run(fn)` (cancel, run, `setPhase(null, true)`) and offers
`trainStep` (input → embed → layers → output → loss → backward → update),
`inspect` and `generate`. Generation animates character by character from the
returned forward trace.

## Page control flow (image and text)

- **Animated step:** the page saves the current weights, calls `/api/step` (or
  `/api/text/step`), and lets the animator morph the edges from the old weights
  to the new ones in `phaseUpdate`. `state.busy` blocks overlapping steps.
- **Continuous training:** `trainLoop()` keeps calling `/api/train` with
  `steps` from the *steps per frame* slider, awaits `nextFrame()` between
  calls, and draws the returned `showcase` trace with `showStatic`. The image
  page redraws the confusion matrix at most every 600 ms. The text page
  refreshes generated samples every 2.5 s. An error stops training and is
  shown as ⚠️.
- **Hyperparameters:** changing learning rate, batch size or momentum posts
  `/api/hyper` (or `/api/text/hyper`) without rebuilding the network. Changing
  the architecture or dataset requires *Build*.
- **Restore on reload:** `init()` calls `/api/state` (or `/api/text/state`).
  If a network exists, the controls are restored from its `config` and the
  page adopts it ("Welcome back"). Otherwise a network is built automatically
  once the dataset is ready. Training state lives on the server, so reloading
  or switching tabs loses nothing.
- Learning rate sliders are logarithmic (`lr = 10^slider`). The image page
  applies per-model/dataset defaults (`DEFAULTS`) when switching network type.

## Keyboard shortcuts

Shortcuts are ignored while an `INPUT`/`SELECT` has focus:

- `s`: animated step.
- `t`: start/stop continuous training.
- `space`: next phase (while paused).
- `g`: generate (text page only).
