"""Flask web server: holds one training session in memory and exposes a small JSON API."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from . import datasets
from .app_util import ApiError, as_float, as_int, as_int_list, nr, r
from .cnn import CNN, CnnTrace
from .corpus_app import create_blueprint as corpus_blueprint
from .drawing_app import create_blueprint as drawing_blueprint
from .network import ACTIVATIONS, MLP, Trace
from .text_app import create_blueprint

STATIC_DIR = Path(__file__).parent / "static"

LIMITS = {
    "min_res": 3,
    "max_res": 12,  # fully-connected: every pixel is a drawn neuron, so keep it small
    "cnn_res": [16, 24, 32],
    "max_layers": 5,
    "max_neurons": 32,
    "max_conv_layers": 3,
    "max_filters": 16,
    "max_dense_cnn": 2,
    "kernels": [3, 5],
    "activations": list(ACTIVATIONS),
}
EVAL_SIZE = 2000  # test images used for the live accuracy / confusion matrix

Net = MLP | CNN
AnyTrace = Trace | CnnTrace


# ---------------------------------------------------------------------------- serialisation


def _agg_first_dense(net: CNN, w: np.ndarray) -> np.ndarray:
    """(F·h·w, n) weights from the flattened maps → (F, n): summed over map positions."""
    return w.reshape(net.filters[-1], -1, w.shape[1]).sum(axis=1)


def model_json(net: Net) -> dict[str, Any]:
    if isinstance(net, MLP):
        return {"kind": "mlp", "sizes": net.sizes, "W": [r(w) for w in net.W], "b": [r(b) for b in net.b]}
    dense_w = [_agg_first_dense(net, net.W[0]), *net.W[1:]]
    return {
        "kind": "cnn",
        # the "dense chain" as the browser draws it: one node per final feature map
        "sizes": [net.filters[-1], *net.sizes[1:]],
        "W": [r(w) for w in dense_w],
        "b": [r(b) for b in net.b],
        "K": [r(k) for k in net.K],
        "kb": [r(b) for b in net.kb],
        "filters": net.filters,
        "kernel": net.k,
        "map_res": net.map_res,
        "flat": net.flat,
    }


def trace_json(net: Net, tr: AnyTrace, row: int = 0) -> dict[str, Any]:
    """Serialise one sample (row) of a trace."""
    if isinstance(tr, Trace):
        out: dict[str, Any] = {"acts": [r(a[row]) for a in tr.acts], "zs": [r(z[row]) for z in tr.zs]}
        if tr.deltas is not None:
            out["deltas"] = [r(d[row], 7) for d in tr.deltas]
    else:
        assert isinstance(net, CNN)
        out = {
            "input": r(tr.x[row].ravel() + 0.5, 3),
            "conv": [nr(a[row]) for a in tr.conv_a],
            "pool": [nr(p[row]) for p in tr.pool],
            # dense chain: node value of a final map = its mean activation
            "acts": [r(tr.pool[-1][row].mean(axis=(1, 2))), *[r(a[row]) for a in tr.acts[1:]]],
            "zs": [r(z[row]) for z in tr.zs],
        }
        if tr.deltas is not None and tr.conv_delta is not None and tr.pool_grad is not None:
            out["deltas"] = [r(d[row], 7) for d in tr.deltas]
            out["conv_delta"] = [nr(d[row]) for d in tr.conv_delta]
            out["pool_grad"] = [nr(g[row]) for g in tr.pool_grad]
    if tr.loss is not None:
        out["loss"] = tr.loss
    return out


def grads_json(net: Net, tr: AnyTrace) -> dict[str, Any]:
    assert tr.grad_w is not None
    if isinstance(net, MLP):
        return {"grad_w": [r(g, 7) for g in tr.grad_w]}
    assert isinstance(tr, CnnTrace) and tr.grad_k is not None
    gw = [_agg_first_dense(net, tr.grad_w[0]), *tr.grad_w[1:]]
    return {"grad_w": [nr(g, 4)["v"] for g in gw], "grad_k": [nr(g, 4)["v"] for g in tr.grad_k]}


# ---------------------------------------------------------------------------- session


class Session:
    """The single training session (this is a local, single-user teaching tool)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.data: datasets.PreparedData | None = None
        self.net: Net | None = None
        self.cfg: dict[str, Any] = {}
        self.rng = np.random.default_rng()
        self.eval_idx = np.empty(0, dtype=np.int64)
        self._eval: tuple[float, float, np.ndarray] | None = None
        self.reset_counters()

    def reset_counters(self) -> None:
        self.step = 0
        self.samples_seen = 0
        self.epoch = 0
        self.order = np.empty(0, dtype=np.int64)
        self.cursor = 0
        self.loss_ema: float | None = None
        self.acc_ema: float | None = None
        self.history: list[dict[str, float | None]] = []
        self._eval = None

    # ------------------------------------------------------------- building
    def build(self, cfg: dict[str, Any]) -> None:
        key = cfg.get("dataset", "mnist")
        if key not in datasets.DATASETS:
            raise ApiError(f"unknown dataset {key}")
        if datasets.status(key)["state"] != "ready":
            raise ApiError(f"dataset '{key}' is not downloaded yet", 409)
        model = cfg.get("model", "mlp")
        if model not in ("mlp", "cnn"):
            raise ApiError("model must be 'mlp' or 'cnn'")
        seed = as_int(cfg, "seed", int(self.rng.integers(1_000_000)), 0, 2**31 - 1)
        n_classes = len(datasets.DATASETS[key].classes)

        if model == "mlp":
            res = as_int(cfg, "resolution", 6, LIMITS["min_res"], LIMITS["max_res"])
            hidden = as_int_list(cfg.get("hidden", [12]), 1, LIMITS["max_neurons"], LIMITS["max_layers"])
            activation = cfg.get("activation", "sigmoid")
            if activation not in ACTIVATIONS:
                raise ApiError(f"activation must be one of {ACTIVATIONS}")
            arch: dict[str, Any] = {"hidden": hidden, "activation": activation}
        else:
            res = as_int(cfg, "resolution", 32, min(LIMITS["cnn_res"]), max(LIMITS["cnn_res"]))
            filters = as_int_list(cfg.get("filters", [8, 16]), 1, LIMITS["max_filters"], LIMITS["max_conv_layers"])
            if not filters:
                raise ApiError("a CNN needs at least one convolution layer")
            hidden = as_int_list(cfg.get("hidden", [16]), 1, LIMITS["max_neurons"], LIMITS["max_dense_cnn"])
            kernel = as_int(cfg, "kernel", 3, 3, 5)
            if kernel not in LIMITS["kernels"]:
                raise ApiError("kernel size must be 3 or 5")
            if res % (2 ** len(filters)):
                raise ApiError(f"resolution {res} is not divisible by 2^{len(filters)} (one 2×2 pooling per conv layer)")
            arch = {"filters": filters, "hidden": hidden, "kernel": kernel, "activation": "relu"}

        if self.data is None or self.data.key != key or self.data.res != res:
            self.data = datasets.prepare(key, res)
            self.eval_idx = np.random.default_rng(0).permutation(len(self.data.y_test))[:EVAL_SIZE]
        if model == "mlp":
            self.net = MLP([res * res, *arch["hidden"], n_classes], activation=arch["activation"], seed=seed)
        else:
            self.net = CNN(res, arch["filters"], arch["hidden"], n_classes, kernel=arch["kernel"], seed=seed)
        self.cfg = {"dataset": key, "model": model, "resolution": res, "seed": seed, **arch}
        self.set_hyper(cfg)
        self.reset_counters()
        self.history.append(self.snapshot_metrics())

    def set_hyper(self, cfg: dict[str, Any]) -> None:
        self.cfg["lr"] = as_float(cfg, "lr", self.cfg.get("lr", 0.5), 1e-5, 10)
        self.cfg["momentum"] = as_float(cfg, "momentum", self.cfg.get("momentum", 0.0), 0, 0.99)
        self.cfg["batch_size"] = as_int(cfg, "batch_size", self.cfg.get("batch_size", 16), 1, 512)

    def require(self) -> tuple[Net, datasets.PreparedData]:
        if self.net is None or self.data is None:
            raise ApiError("no network built yet", 409)
        return self.net, self.data

    # ------------------------------------------------------------- data access
    def next_indices(self, n: int) -> np.ndarray:
        _, data = self.require()
        out = []
        while n > 0:
            if self.cursor >= len(self.order):
                if len(self.order):
                    self.epoch += 1
                self.order = self.rng.permutation(len(data.x_train))
                self.cursor = 0
            take = min(n, len(self.order) - self.cursor)
            out.append(self.order[self.cursor : self.cursor + take])
            self.cursor += take
            n -= take
        return np.concatenate(out)

    def augment(self, x: np.ndarray) -> np.ndarray:
        """Random horizontal flips for photos (a mirrored cat is still a cat; a mirrored 3 is not a 3)."""
        _, data = self.require()
        if data.key != "cats_dogs":
            return x
        imgs = x.reshape(len(x), data.res, data.res).copy()
        flip = self.rng.random(len(x)) < 0.5
        imgs[flip] = imgs[flip][:, :, ::-1]
        return imgs.reshape(len(x), -1)

    def sample(self, split: str, index: int | None, label: int | None) -> tuple[np.ndarray, int, int]:
        _, data = self.require()
        xs, ys = (data.x_test, data.y_test) if split == "test" else (data.x_train, data.y_train)
        if index is None:
            pool = np.flatnonzero(ys == label) if label is not None else np.arange(len(ys))
            if len(pool) == 0:
                raise ApiError("no sample with that label")
            index = int(self.rng.choice(pool))
        index = int(np.clip(index, 0, len(ys) - 1))
        return xs[index], int(ys[index]), index

    # ------------------------------------------------------------- metrics
    def evaluate(self, max_age: float = 0.0) -> tuple[float, np.ndarray]:
        """Test accuracy + confusion matrix; re-uses a result younger than `max_age` seconds."""
        now = time.monotonic()
        if self._eval is not None and now - self._eval[0] < max_age:
            return self._eval[1], self._eval[2]
        net, data = self.require()
        x, y = data.x_test[self.eval_idx], data.y_test[self.eval_idx]
        pred = net.predict_proba(x).argmax(axis=1)
        k = len(data.classes)
        conf = np.zeros((k, k), dtype=np.int64)
        np.add.at(conf, (y, pred), 1)
        acc = float((pred == y).mean())
        self._eval = (time.monotonic(), acc, conf)
        return acc, conf

    def snapshot_metrics(self, max_age: float = 0.0) -> dict[str, float | None]:
        acc, _ = self.evaluate(max_age)
        return {
            "step": self.step,
            "samples": self.samples_seen,
            "loss": self.loss_ema,  # None (-> null) until the first training step
            "train_acc": self.acc_ema,
            "test_acc": acc,
        }

    def track(self, tr: AnyTrace, y: np.ndarray, n: int) -> None:
        assert tr.loss is not None
        acc = float((tr.acts[-1].argmax(axis=1) == y).mean())
        a = 1 - 0.98**n  # EMA horizon measured in samples, not steps
        self.loss_ema = tr.loss if self.loss_ema is None else (1 - a) * self.loss_ema + a * tr.loss
        self.acc_ema = acc if self.acc_ema is None else (1 - a) * self.acc_ema + a * acc
        self.step += 1
        self.samples_seen += n

    def record(self, max_age: float = 0.0) -> None:
        self.history.append(self.snapshot_metrics(max_age))
        if len(self.history) > 3000:  # keep the chart light: thin out old points
            self.history = self.history[:1] + self.history[1:-500:2] + self.history[-500:]

    def state(self, max_age: float = 0.0) -> dict[str, Any]:
        net, data = self.require()
        acc, conf = self.evaluate(max_age)
        return {
            "config": self.cfg,
            "classes": data.classes,
            **model_json(net),
            "counters": {
                "step": self.step,
                "samples": self.samples_seen,
                "epoch": self.epoch,
                "train_size": len(data.x_train),
                "test_size": len(self.eval_idx),
            },
            "test_acc": acc,
            "confusion": conf.tolist(),
        }


# ---------------------------------------------------------------------------- app


def create_app() -> Flask:
    app = Flask(__name__, static_folder=None)
    sess = Session()

    @app.errorhandler(ApiError)
    def _api_error(err: ApiError):
        return jsonify({"error": err.message}), err.status

    @app.errorhandler(ValueError)
    @app.errorhandler(TypeError)
    def _bad_input(err: Exception):
        return jsonify({"error": f"invalid input: {err}"}), 400

    @app.errorhandler(FileNotFoundError)
    def _missing(err: FileNotFoundError):
        return jsonify({"error": str(err)}), 409

    @app.get("/")
    def index():
        return send_from_directory(STATIC_DIR, "welcome.html")

    @app.get("/images")
    def images_page():
        return send_from_directory(STATIC_DIR, "images.html")

    @app.get("/text")
    def text_page():
        return send_from_directory(STATIC_DIR, "text.html")

    app.register_blueprint(create_blueprint())
    app.register_blueprint(corpus_blueprint())
    app.register_blueprint(drawing_blueprint())

    @app.get("/drawing")
    def drawing_page():
        return send_from_directory(STATIC_DIR, "drawing.html")

    @app.get("/corpus")
    def corpus_page():
        return send_from_directory(STATIC_DIR, "corpus.html")

    @app.get("/static/<path:path>")
    def static_files(path: str):
        return send_from_directory(STATIC_DIR, path)

    # ---------------------------------------------------------------- datasets
    @app.get("/api/datasets")
    def list_datasets():
        return jsonify({
            "datasets": [
                {
                    "key": d.key,
                    "name": d.name,
                    "classes": d.classes,
                    "description": d.description,
                    "download_size": d.download_size,
                    "raw_size": d.raw_size,
                    "status": datasets.status(d.key),
                }
                for d in datasets.DATASETS.values()
                if d.kind == "image"
            ],
            "limits": LIMITS,
        })

    @app.post("/api/datasets/<key>/download")
    def download(key: str):
        if key not in datasets.DATASETS:
            raise ApiError("unknown dataset", 404)
        return jsonify(datasets.ensure_download(key))

    # ---------------------------------------------------------------- network
    @app.post("/api/build")
    def build():
        with sess.lock:
            sess.build(request.get_json(force=True) or {})
            return jsonify({**sess.state(), "history": sess.history})

    @app.get("/api/state")
    def current_state():
        """The current network (so reloading the page or switching tabs keeps it)."""
        with sess.lock:
            if sess.net is None:
                return jsonify({"built": False})
            return jsonify({**sess.state(), "history": sess.history, "built": True})

    @app.post("/api/hyper")
    def hyper():
        with sess.lock:
            sess.require()
            sess.set_hyper(request.get_json(force=True) or {})
            return jsonify({"config": sess.cfg})

    @app.post("/api/sample")
    def sample():
        """Pick a sample and run a forward + backward pass (no learning)."""
        body = request.get_json(force=True) or {}
        with sess.lock:
            net, _ = sess.require()
            label = body.get("label")
            x, y, idx = sess.sample(body.get("split", "test"), body.get("index"), None if label is None else int(label))
            tr = net.backward(x[None], np.array([y]))
            return jsonify({"index": idx, "label": y, "trace": trace_json(net, tr)})

    @app.post("/api/step")
    def step():
        """One plain SGD step on a single sample with the full trace for animation."""
        body = request.get_json(force=True) or {}
        with sess.lock:
            net, _ = sess.require()
            x, y, idx = sess.sample("train", body.get("index"), None)
            yy = np.array([y])
            tr = net.backward(x[None], yy)
            p_before = float(tr.acts[-1][0, y])
            net.apply_trace(tr, sess.cfg["lr"], momentum=0.0)  # type: ignore[arg-type]
            after = net.backward(x[None], yy)
            sess.track(tr, yy, 1)
            sess.record()
            return jsonify({
                **sess.state(),
                **grads_json(net, tr),
                "index": idx,
                "label": y,
                "trace": trace_json(net, tr),
                "after": {
                    "trace": trace_json(net, after),
                    "p_before": p_before,
                    "p_after": float(after.acts[-1][0, y]),
                },
                "history_tail": sess.history[-1:],
            })

    @app.post("/api/train")
    def train():
        """Run several mini-batch steps quickly; returns new weights + last batch gradients."""
        body = request.get_json(force=True) or {}
        steps = as_int(body, "steps", 10, 1, 2000)
        with sess.lock:
            net, data = sess.require()
            bs, lr, mom = sess.cfg["batch_size"], sess.cfg["lr"], sess.cfg["momentum"]
            tr: AnyTrace | None = None
            for _ in range(steps):
                idx = sess.next_indices(bs)
                tr = net.train_batch(sess.augment(data.x_train[idx]), data.y_train[idx], lr, mom)
                sess.track(tr, data.y_train[idx], bs)
            assert tr is not None
            sess.record(max_age=1.0)  # evaluating the test set every frame would dominate the time
            # forward/backward of one showcase sample so the UI can show activations + deltas
            x, y, sidx = sess.sample("train", None, None)
            show = net.backward(x[None], np.array([y]))
            return jsonify({
                **sess.state(max_age=1.0),
                **grads_json(net, tr),  # gradients of the last mini-batch
                "showcase": {"index": sidx, "label": y, "trace": trace_json(net, show)},
                "history_tail": sess.history[-1:],
            })

    @app.post("/api/predict")
    def predict():
        """Classify a user supplied image (raw grey values 0..255, raw_size x raw_size)."""
        body = request.get_json(force=True) or {}
        with sess.lock:
            net, data = sess.require()
            raw_size = datasets.DATASETS[data.key].raw_size
            img = np.asarray(body.get("pixels"), dtype=np.float64)
            if img.shape != (raw_size, raw_size):
                raise ApiError(f"expected a {raw_size}x{raw_size} pixel array")
            x = datasets.preprocess(data.key, np.clip(img, 0, 255)[None], data.res)
            return jsonify({"trace": trace_json(net, net.forward(x))})

    return app


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Neural network learning playground")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    print(f"\n  Neural network playground → http://{args.host}:{args.port}\n")
    create_app().run(host=args.host, port=args.port, debug=args.debug, threaded=True)
