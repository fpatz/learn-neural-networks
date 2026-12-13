"""JSON API for the drawing / RNN mode (a Flask blueprint under /api/drawing).

Inspired by Sougwen Chung's "Drawing Operations Unit: Generation 2 – MEMORY" (2017): a
recurrent network learns the *gestures* of an archive of drawings and then draws with you.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
from flask import Blueprint, jsonify, request

from . import drawings as D
from .app_util import ApiError, as_float, as_int, nr, r
from .rnn import JUMP, UNIT, DrawingRNN, Mixture, RnnTrace

LIMITS = {"hidden": [8, 16, 32, 64, 96, 128], "mixtures": [1, 2, 3, 5, 8], "cells": ["rnn", "lstm"],
          "window": [16, 128], "unit": UNIT, "jump": JUMP}  # fmt: skip
MAX_DRAW = 1500


def mix_json(mix: Mixture, digits: int = 3) -> dict[str, Any]:
    return {k: r(getattr(mix, k), digits) for k in ("pi", "mx", "my", "sx", "sy", "rho", "lift")}


class DrawingSession:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.net: DrawingRNN | None = None
        self.cfg: dict[str, Any] = {}
        self.train: list[D.Sequence] = []
        self.val: list[D.Sequence] = []
        self.rng = np.random.default_rng()
        self.reset()

    def reset(self) -> None:
        self.step = 0
        self.points_seen = 0
        self.loss_ema: float | None = None
        self.history: list[dict[str, float | None]] = []
        self._val: tuple[float, float] | None = None

    def require(self) -> DrawingRNN:
        if self.net is None:
            raise ApiError("no network built yet", 409)
        return self.net

    def build(self, cfg: dict[str, Any]) -> None:
        cell = str(cfg.get("cell", "lstm"))
        if cell not in LIMITS["cells"]:
            raise ApiError("cell must be 'rnn' or 'lstm'")
        hidden = as_int(cfg, "hidden", 64, 4, 128)
        mixtures = as_int(cfg, "mixtures", 5, 1, 8)
        keys = cfg.get("archives") or ["loops"]
        if not isinstance(keys, list) or any(k not in D.STYLES and k != "mine" for k in keys):
            raise ApiError("unknown archive")
        seqs = D.sequences([str(k) for k in keys])
        if not seqs:
            raise ApiError("the chosen archive is empty – draw something first", 409)
        # every 10th drawing is kept aside: the network never trains on it (= "validation")
        val = [s for j, s in enumerate(seqs) if j % 10 == 9 and len(seqs) >= 5]
        self.train = [s for s in seqs if s not in val]
        self.val = val
        seed = as_int(cfg, "seed", int(self.rng.integers(1_000_000)), 0, 2**31 - 1)
        lift_weight = as_float(cfg, "lift_weight", 10.0, 1.0, 50.0)
        self.net = DrawingRNN(cell, hidden, mixtures, seed=seed, lift_weight=lift_weight)
        self.cfg = {"cell": cell, "hidden": hidden, "mixtures": mixtures, "archives": list(keys), "seed": seed,
                    "lift_weight": lift_weight}  # fmt: skip
        self.set_hyper(cfg)
        self.reset()
        self.record()

    def set_hyper(self, cfg: dict[str, Any]) -> None:
        self.cfg["lr"] = as_float(cfg, "lr", self.cfg.get("lr", 3e-3), 1e-5, 0.1)
        self.cfg["batch_size"] = as_int(cfg, "batch_size", self.cfg.get("batch_size", 16), 1, 64)
        self.cfg["window"] = as_int(cfg, "window", self.cfg.get("window", 64), *LIMITS["window"])

    # ------------------------------------------------------------- metrics
    def val_loss(self, max_age: float = 0.0) -> float | None:
        if not self.val:
            return None
        now = time.monotonic()
        if self._val is not None and now - self._val[0] < max_age:
            return self._val[1]
        net = self.require()
        tot = cnt = 0.0
        for s in self.val:
            n = min(len(s.x), MAX_DRAW)
            tr = net.backward(s.x[None, :n], s.y[None, :n])
            assert tr.loss_pos is not None
            tot += float(tr.loss_pos.sum())
            cnt += n
        self._val = (now, tot / max(cnt, 1.0))
        return self._val[1]

    def track(self, tr: RnnTrace, points: int) -> None:
        assert tr.loss is not None
        a = 1 - 0.98 ** max(1, points // 64)
        self.loss_ema = tr.loss if self.loss_ema is None else (1 - a) * self.loss_ema + a * tr.loss
        self.step += 1
        self.points_seen += points

    def record(self, max_age: float = 0.0) -> None:
        self.history.append(
            {"step": self.step, "points": self.points_seen, "loss": self.loss_ema, "val_loss": self.val_loss(max_age)}
        )
        if len(self.history) > 3000:
            self.history = self.history[:1] + self.history[1:-500:2] + self.history[-500:]

    def state(self, max_age: float = 0.0) -> dict[str, Any]:
        net = self.require()
        return {
            "config": self.cfg,
            "n_params": net.n_params(),
            "val_loss": self.val_loss(max_age),
            "counters": {"step": self.step, "points": self.points_seen, "train_drawings": len(self.train),
                         "val_drawings": len(self.val), "train_points": int(sum(len(s.x) for s in self.train))},
            "weights": {"Wh": nr(net.p["Wh"])},
        }  # fmt: skip

    def pick_window(self, body: dict[str, Any]) -> tuple[D.Sequence, int, int]:
        """A stretch of one training drawing: (sequence, start, length)."""
        if not self.train:
            raise ApiError("nothing to train on", 409)
        T = self.cfg["window"]
        lens = np.array([len(s.x) for s in self.train], dtype=np.float64)
        s = self.train[int(self.rng.choice(len(self.train), p=lens / lens.sum()))]
        a = int(self.rng.integers(0, max(1, len(s.x) - T + 1)))
        if body.get("from_start"):
            a = 0
        return s, a, min(T, len(s.x) - a)


def trace_json(net: DrawingRNN, tr: RnnTrace, n: int, row: int = 0) -> dict[str, Any]:
    """Everything the browser shows about one (unrolled) pass over n steps."""
    assert tr.mix is not None
    mix = Mixture(*(np.asarray(getattr(tr.mix, k))[row, :n] for k in ("pi", "mx", "my", "sx", "sy", "rho", "lift", "pen")))
    out: dict[str, Any] = {
        "x": r(tr.x[row, :n], 3),
        "h": nr(tr.h[row, :n]),
        "mix": mix_json(mix),
    }
    if tr.c is not None:
        out["c"] = nr(tr.c[row, :n])
        out["gates"] = {k: r(tr.gates[k][row, :n], 2) for k in "ifo"}
    if tr.loss_pos is not None and tr.loss_xy is not None and tr.loss_pen is not None and tr.g_h is not None:
        out["loss_pos"] = r(tr.loss_pos[row, :n], 3)
        out["loss_xy"] = r(tr.loss_xy[row, :n], 3)
        out["loss_pen"] = r(tr.loss_pen[row, :n], 3)
        out["loss"] = float(tr.loss_pos[row, :n].mean())
        out["g_h"] = nr(tr.g_h[row, :n])
        out["g_h_norm"] = r(np.linalg.norm(tr.g_h[row, :n], axis=-1), 5)
    return out


def grads_json(tr: RnnTrace) -> dict[str, Any]:
    assert tr.grads is not None
    return {
        "norms": {k: float(np.linalg.norm(g)) for k, g in tr.grads.items()},
        "total": tr.grad_norm,
        "Wh": nr(tr.grads["Wh"])["v"],
    }


def window_json(s: D.Sequence, a: int, n: int) -> dict[str, Any]:
    """Points a … a+n of the drawing (n inputs and the point each one should predict next)."""
    return {
        "source": s.source,
        "index": s.index,
        "start": a,
        "pos": r(s.pos[a : a + n + 1], 4),
        "lifted": s.up[a : a + n + 1].astype(int).tolist(),
        "target": r(s.y[a : a + n], 3),
        "drawing": D.to_strokes(s.pos, s.up),
    }


def draw_json(res: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "pos": r(np.array(res["pos"]).reshape(-1, 2), 4),
        "lifted": [int(v) for v in res["lifted"]],
        "comp": [int(v) for v in res["comp"]],
        "h": nr(np.array(res["h"]).reshape(len(res["pos"]), -1)),
    }
    if res["mix"]:
        mixes = res["mix"]
        out["mix"] = {k: r(np.stack([getattr(m, k) for m in mixes]), 3) for k in ("pi", "mx", "my", "sx", "sy", "rho", "lift")}
    else:
        out["mix"] = None
    if res["gates"]:
        g = np.stack(res["gates"])  # (n, 3, H)
        out["gates"] = {k: r(g[:, j], 2) for j, k in enumerate("ifo")}
    out["next_mix"] = mix_json(res["next_mix"])
    return out


def parse_prime(raw: Any) -> tuple[np.ndarray, np.ndarray] | None:
    if raw is None:
        return None
    strokes = D.parse_strokes(raw)
    pos, up = D.to_sequence(strokes)
    if not len(pos):
        return None
    return pos[-MAX_DRAW:], up[-MAX_DRAW:]


def create_blueprint() -> Blueprint:
    bp = Blueprint("drawing", __name__, url_prefix="/api/drawing")
    sess = DrawingSession()

    @bp.get("/limits")
    def limits():
        return jsonify({"limits": LIMITS})

    @bp.get("/archives")
    def archives():
        out = []
        for key, info in D.STYLES.items():
            ds = D.synthetic(key)
            out.append({"key": key, "name": info["name"], "about": info["about"], "count": len(ds),
                        "thumbs": [D.thumbnail(d) for d in ds[:12]]})  # fmt: skip
        mine = D.load_mine()
        out.append({"key": "mine", "name": "My drawings", "about": "drawings you made here yourself",
                    "count": len(mine), "thumbs": [D.thumbnail(d) for d in mine]})  # fmt: skip
        return jsonify({"archives": out})

    @bp.get("/archive/<key>/<int:index>")
    def drawing(key: str, index: int):
        try:
            ds = D.archive(key)
        except KeyError as exc:
            raise ApiError("unknown archive", 404) from exc
        if not 0 <= index < len(ds):
            raise ApiError("no such drawing", 404)
        return jsonify({"strokes": [r(s, 4) for s in ds[index]]})

    @bp.post("/mine")
    def add_mine():
        body = request.get_json(force=True) or {}
        strokes = D.parse_strokes(body.get("strokes"))
        if sum(len(D.resample(s)) for s in strokes) < 5:
            raise ApiError("the drawing is too small")
        return jsonify({"count": D.add_mine(strokes)})

    @bp.post("/mine/delete")
    def delete_mine():
        body = request.get_json(force=True) or {}
        return jsonify({"count": D.delete_mine(as_int(body, "index", -1, -1, 10_000))})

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

    @bp.post("/step")
    def step():
        """One Adam step on a single stretch of drawing, with everything needed for the animation."""
        body = request.get_json(force=True) or {}
        learn = body.get("learn", True)
        with sess.lock:
            net = sess.require()
            s, a, n = sess.pick_window(body)
            x, y = s.x[None, a : a + n], s.y[None, a : a + n]
            tr = net.backward(x, y)
            reach = net.memory_reach(tr, y, n - 1)
            res: dict[str, Any] = {"window": window_json(s, a, n), "trace": trace_json(net, tr, n),
                                   "grads": grads_json(tr), "reach": r(reach, 6)}  # fmt: skip
            if learn:
                assert tr.grads is not None
                net.adam_step(tr.grads, sess.cfg["lr"])
                after = net.backward(x, y)
                sess.track(tr, n)
                sess.record()
                res["after"] = {"trace": trace_json(net, after, n), "loss_before": tr.loss, "loss_after": after.loss}
                res["history_tail"] = sess.history[-1:]
            return jsonify({**sess.state(), **res})

    @bp.post("/train")
    def train():
        body = request.get_json(force=True) or {}
        steps = as_int(body, "steps", 10, 1, 500)
        with sess.lock:
            net = sess.require()
            bs, lr, T = sess.cfg["batch_size"], sess.cfg["lr"], sess.cfg["window"]
            tr: RnnTrace | None = None
            for _ in range(steps):
                X, Y, mask, _ = D.batch(sess.train, bs, T, sess.rng)
                tr = net.train_batch(X, Y, mask, lr)
                sess.track(tr, int(mask.sum()))
            assert tr is not None
            sess.record(max_age=2.0)
            return jsonify({**sess.state(max_age=2.0), "grads": grads_json(tr), "history_tail": sess.history[-1:]})

    @bp.post("/generate")
    def generate():
        """Let the network draw – on its own, or continuing the strokes in `prime` (a duet)."""
        body = request.get_json(force=True) or {}
        steps = as_int(body, "steps", 300, 1, MAX_DRAW)
        temperature = as_float(body, "temperature", 0.6, 0.05, 2.0)
        until_lift = bool(body.get("until_lift", False))
        prime = parse_prime(body.get("prime"))
        start = body.get("start") or [float(v) for v in np.random.default_rng().uniform(0.25, 0.75, 2)]
        try:
            sx, sy = (float(np.clip(float(v), 0.02, 0.98)) for v in start)
        except (TypeError, ValueError) as exc:
            raise ApiError("start must be [x, y]") from exc
        with sess.lock:
            net = sess.require()
            rng = np.random.default_rng(body["seed"]) if isinstance(body.get("seed"), int) else sess.rng
            res = net.draw(steps, rng, temperature, prime=prime, start=(sx, sy), until_lift=until_lift)
            return jsonify({"temperature": temperature, "start": [sx, sy] if prime is None else None, **draw_json(res)})

    @bp.post("/inspect")
    def inspect():
        """Read a whole drawing (from an archive or sent by the browser) and report the surprise at every step."""
        body = request.get_json(force=True) or {}
        with sess.lock:
            net = sess.require()
            if body.get("strokes") is not None:
                strokes = D.parse_strokes(body["strokes"])
            else:
                try:
                    strokes = D.archive(str(body.get("source")))[as_int(body, "index", 0, 0, 10_000)]
                except (KeyError, IndexError) as exc:
                    raise ApiError("no such drawing", 404) from exc
            pos, up = D.to_sequence(strokes)
            pos, up = pos[:MAX_DRAW], up[:MAX_DRAW]
            if len(pos) < 3:
                raise ApiError("the drawing is too small")
            x, y = D.io_pairs(pos, up)
            tr = net.backward(x[None], y[None])
            return jsonify({"pos": r(pos, 4), "lifted": up.astype(int).tolist(), "trace": trace_json(net, tr, len(x))})

    return bp

