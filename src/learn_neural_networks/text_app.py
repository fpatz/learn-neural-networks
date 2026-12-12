"""JSON API for the text / transformer mode (a Flask blueprint under /api/text)."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
from flask import Blueprint, jsonify, request

from . import datasets
from .app_util import ApiError, as_float, as_int, nr, r
from .transformer import GptTrace, TinyGPT

CONTEXT = 16  # longest name has 15 letters (+ the start token)
LIMITS = {"widths": [16, 32, 48, 64], "heads": [1, 2, 4], "max_layers": 3, "context": CONTEXT}
SHOWN_WEIGHTS = ["E", "P", "Wqkv", "Wo", "W1", "W2", "Wout"]  # matrices drawn in the weights panel


def encode(word: str) -> str:
    word = word.strip().lower()
    if not word or len(word) > CONTEXT - 1 or any(c not in datasets.CHARS[1:] for c in word):
        raise ApiError(f"names must be 1–{CONTEXT - 1} letters a–z")
    return word


def decode(tokens) -> str:
    return "".join(datasets.CHARS[int(t)] for t in tokens)


class TextSession:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.data: datasets.TextData | None = None
        self.net: TinyGPT | None = None
        self.cfg: dict[str, Any] = {}
        self.rng = np.random.default_rng()
        self.reset()

    def reset(self) -> None:
        self.step = 0
        self.samples_seen = 0
        self.epoch = 0
        self.order = np.empty(0, dtype=np.int64)
        self.cursor = 0
        self.loss_ema: float | None = None
        self.history: list[dict[str, float | None]] = []
        self._val: tuple[float, float] | None = None

    def require(self) -> tuple[TinyGPT, datasets.TextData]:
        if self.net is None or self.data is None:
            raise ApiError("no network built yet", 409)
        return self.net, self.data

    def build(self, cfg: dict[str, Any]) -> None:
        if datasets.status("names")["state"] != "ready":
            raise ApiError("dataset 'names' is not downloaded yet", 409)
        d = as_int(cfg, "d", 32, 8, 128)
        heads = as_int(cfg, "heads", 4, 1, 8)
        layers = as_int(cfg, "layers", 2, 1, LIMITS["max_layers"])
        if d not in LIMITS["widths"] or heads not in LIMITS["heads"] or d % heads:
            raise ApiError("unsupported width / head combination")
        seed = as_int(cfg, "seed", int(self.rng.integers(1_000_000)), 0, 2**31 - 1)
        if self.data is None:
            self.data = datasets.prepare_text(CONTEXT)
        self.net = TinyGPT(len(datasets.CHARS), CONTEXT, d, heads, layers, seed=seed)
        self.cfg = {"dataset": "names", "d": d, "heads": heads, "layers": layers, "seed": seed}
        self.set_hyper(cfg)
        self.reset()
        self.record()

    def set_hyper(self, cfg: dict[str, Any]) -> None:
        self.cfg["lr"] = as_float(cfg, "lr", self.cfg.get("lr", 3e-3), 1e-5, 0.1)
        self.cfg["batch_size"] = as_int(cfg, "batch_size", self.cfg.get("batch_size", 32), 1, 512)

    # ------------------------------------------------------------- data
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

    def pick(self, split: str, word: str | None) -> tuple[np.ndarray, np.ndarray, str]:
        _, data = self.require()
        if word:
            w = encode(word)
            x, y = datasets.encode_word(w, CONTEXT)
            return x, y, w
        words, xs, ys = (
            (data.words_val, data.x_val, data.y_val) if split == "val" else (data.words_train, data.x_train, data.y_train)
        )
        i = int(self.rng.integers(len(words)))
        return xs[i], ys[i], words[i]

    # ------------------------------------------------------------- metrics
    def val_loss(self, max_age: float = 0.0) -> float:
        now = time.monotonic()
        if self._val is not None and now - self._val[0] < max_age:
            return self._val[1]
        net, data = self.require()
        tot = cnt = 0.0
        for i in range(0, len(data.x_val), 512):
            probs = net.forward(data.x_val[i : i + 512]).probs
            assert probs is not None
            y = data.y_val[i : i + 512]
            v = y >= 0
            pt = np.take_along_axis(probs, np.where(v, y, 0)[..., None], -1)[..., 0]
            tot += float((-np.log(np.clip(pt, 1e-12, None)) * v).sum())
            cnt += float(v.sum())
        self._val = (now, tot / max(cnt, 1))
        return self._val[1]

    def track(self, tr: GptTrace, n: int) -> None:
        assert tr.loss is not None
        a = 1 - 0.98**n
        self.loss_ema = tr.loss if self.loss_ema is None else (1 - a) * self.loss_ema + a * tr.loss
        self.step += 1
        self.samples_seen += n

    def record(self, max_age: float = 0.0) -> None:
        self.history.append(
            {"step": self.step, "samples": self.samples_seen, "loss": self.loss_ema, "val_loss": self.val_loss(max_age)}
        )
        if len(self.history) > 3000:
            self.history = self.history[:1] + self.history[1:-500:2] + self.history[-500:]

    # ------------------------------------------------------------- serialisation
    def weights_json(self) -> dict[str, Any]:
        net, _ = self.require()
        return {k: nr(v) for k, v in net.p.items() if k.split(".")[-1] in SHOWN_WEIGHTS}

    def state(self, max_age: float = 0.0) -> dict[str, Any]:
        net, data = self.require()
        return {
            "kind": "gpt",
            "config": self.cfg,
            "chars": datasets.CHARS,
            "context": CONTEXT,
            "n_params": net.n_params(),
            "weights": self.weights_json(),
            "val_loss": self.val_loss(max_age),
            "counters": {"step": self.step, "samples": self.samples_seen, "epoch": self.epoch,
                         "train_size": len(data.x_train)},
        }  # fmt: skip


def trace_json(tr: GptTrace, targets: np.ndarray | None = None, row: int = 0) -> dict[str, Any]:
    """One sequence of a trace, cut to its real length (no padding)."""
    assert tr.probs is not None
    T = tr.idx.shape[1]
    n = int((targets[row] >= 0).sum()) if targets is not None else T
    out: dict[str, Any] = {
        "tokens": tr.idx[row, :n].tolist(),
        "x0": nr(tr.x0[row, :n]),
        "x_att": [nr(x[row, :n]) for x in tr.x_att],
        "x_mlp": [nr(x[row, :n]) for x in tr.x_mlp],
        "att": [r(a[row, :, :n, :n], 3) for a in tr.att],
        "probs": r(tr.probs[row, :n], 4),
    }
    if targets is not None:
        out["targets"] = targets[row, :n].tolist()
    if tr.loss_pos is not None and tr.g_x0 is not None and tr.g_att_res is not None and tr.g_mlp_res is not None:
        assert tr.g_att is not None
        out["loss_pos"] = r(tr.loss_pos[row, :n], 4)
        out["loss"] = float(tr.loss_pos[row, :n].mean())
        out["g_x0"] = nr(tr.g_x0[row, :n])
        out["g_att_res"] = [nr(g[row, :n]) for g in tr.g_att_res]
        out["g_mlp_res"] = [nr(g[row, :n]) for g in tr.g_mlp_res]
        out["g_att"] = [nr(g[row, :, :n, :n]) for g in tr.g_att]
    return out


def grads_json(tr: GptTrace) -> dict[str, Any]:
    assert tr.grads is not None
    return {k: nr(v)["v"] for k, v in tr.grads.items() if k.split(".")[-1] in SHOWN_WEIGHTS}


def create_blueprint() -> Blueprint:
    bp = Blueprint("text", __name__, url_prefix="/api/text")
    sess = TextSession()

    @bp.get("/limits")
    def limits():
        return jsonify({"limits": LIMITS, "status": datasets.status("names")})

    @bp.post("/build")
    def build():
        with sess.lock:
            sess.build(request.get_json(force=True) or {})
            return jsonify({**sess.state(), "history": sess.history})

    @bp.get("/state")
    def current_state():
        with sess.lock:
            if sess.net is None:
                return jsonify({"built": False})
            return jsonify({**sess.state(), "history": sess.history, "built": True})

    @bp.post("/hyper")
    def hyper():
        with sess.lock:
            sess.require()
            sess.set_hyper(request.get_json(force=True) or {})
            return jsonify({"config": sess.cfg})

    @bp.post("/sample")
    def sample():
        """Forward + backward of one name (from the data or typed by the user) - no learning."""
        body = request.get_json(force=True) or {}
        with sess.lock:
            net, _ = sess.require()
            x, y, word = sess.pick(body.get("split", "val"), body.get("word"))
            tr = net.backward(x[None], y[None])
            return jsonify({"word": word, "trace": trace_json(tr, y[None])})

    @bp.post("/step")
    def step():
        """One Adam step on a single name, with everything needed for the animation."""
        body = request.get_json(force=True) or {}
        with sess.lock:
            net, _ = sess.require()
            x, y, word = sess.pick("train", body.get("word"))
            tr = net.backward(x[None], y[None])
            assert tr.grads is not None
            net.adam_step(tr.grads, sess.cfg["lr"])
            after = net.backward(x[None], y[None])
            sess.track(tr, 1)
            sess.record()
            return jsonify({
                **sess.state(),
                "word": word,
                "trace": trace_json(tr, y[None]),
                "grads": grads_json(tr),
                "after": {"trace": trace_json(after, y[None]), "loss_before": tr.loss, "loss_after": after.loss},
                "history_tail": sess.history[-1:],
            })

    @bp.post("/train")
    def train():
        body = request.get_json(force=True) or {}
        steps = as_int(body, "steps", 10, 1, 2000)
        with sess.lock:
            net, data = sess.require()
            bs, lr = sess.cfg["batch_size"], sess.cfg["lr"]
            tr: GptTrace | None = None
            for _ in range(steps):
                idx = sess.next_indices(bs)
                tr = net.train_batch(data.x_train[idx], data.y_train[idx], lr)
                sess.track(tr, bs)
            assert tr is not None
            sess.record(max_age=1.0)
            x, y, word = sess.pick("train", None)
            show = net.backward(x[None], y[None])
            return jsonify({
                **sess.state(max_age=1.0),
                "grads": grads_json(tr),
                "showcase": {"word": word, "trace": trace_json(show, y[None])},
                "history_tail": sess.history[-1:],
            })

    @bp.post("/generate")
    def generate():
        """Invent names. With `trace`, also return the forward pass of the first one."""
        body = request.get_json(force=True) or {}
        n = as_int(body, "n", 1, 1, 50)
        temperature = as_float(body, "temperature", 1.0, 0.05, 3.0)
        prefix = body.get("prefix") or ""
        with sess.lock:
            net, data = sess.require()
            start = [0] + ([datasets.CHARS.index(c) for c in encode(prefix)] if prefix else [])
            names, first = [], None
            for i in range(n):
                seq = net.generate(start, sess.rng, temperature)
                name = decode(seq[1:]).rstrip(".")
                names.append({"name": name, "known": name in data.known})
                if i == 0 and body.get("trace"):
                    first = {"tokens": seq, "prefix_len": len(start), "trace": trace_json(net.forward(np.array([seq])))}
            return jsonify({"names": names, "temperature": temperature, "first": first})

    return bp
