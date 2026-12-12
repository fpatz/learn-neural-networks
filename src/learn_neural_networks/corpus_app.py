"""JSON API of the "your text" mode (/api/corpus): prepare data, run training jobs, generate."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from flask import Blueprint, jsonify, request

from .app_util import ApiError, as_float, as_int
from .datasets import DATA_DIR

CORPUS = DATA_DIR / "corpus"
RUNS = DATA_DIR / "corpus_runs"
_RUN_ID = re.compile(r"^[\w-]{1,64}$")


def _mlx_available() -> bool:
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return False
    return True


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _read_lines(path: Path, since: int) -> tuple[list[dict[str, Any]], int]:
    """JSON lines from line `since` on, plus the line number to continue from next time.
    A line still being written is left for later; a corrupt line is skipped."""
    out: list[dict[str, Any]] = []
    nxt = since
    try:
        with open(path) as f:
            for i, line in enumerate(f):
                if i < since:
                    continue
                if not line.endswith("\n"):
                    break
                nxt = i + 1
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return [], since
    return out, nxt


class CorpusSession:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.prep_proc: subprocess.Popen | None = None
        self.train_proc: subprocess.Popen | None = None
        self.active: str | None = None
        self._tok = None
        self._models: dict[str, tuple[float, Any]] = {}

    # ------------------------------------------------------------- helpers
    def tokenizer(self):
        from tokenizers import Tokenizer

        path = CORPUS / "tokenizer.json"
        if not path.exists():
            raise ApiError("the corpus has not been prepared yet", 409)
        if self._tok is None or self._tok[0] != path.stat().st_mtime:
            self._tok = (path.stat().st_mtime, Tokenizer.from_file(str(path)))
        return self._tok[1]

    def run_dir(self, run_id: str) -> Path:
        if not _RUN_ID.match(run_id or "") or not (RUNS / run_id).is_dir():
            raise ApiError("unknown run", 404)
        return RUNS / run_id

    def model(self, run_id: str):
        """Latest checkpoint of a run (reloaded whenever training writes a newer one)."""
        from .corpus import model as M

        path = self.run_dir(run_id) / "model"
        weights = path / "weights.safetensors"
        if not weights.exists():
            raise ApiError("this run has no checkpoint yet", 409)
        mtime = weights.stat().st_mtime
        cached = self._models.get(run_id)
        if cached is None or cached[0] != mtime:
            self._models = {run_id: (mtime, M.load(path))}  # keep one model in memory
        return self._models[run_id][1]

    def run_state(self, run_id: str) -> dict[str, Any]:
        d = RUNS / run_id
        st = _read_json(d / "status.json") or {"state": "starting"}
        pid = _read_json(d / "pid.json")
        if st.get("state") in ("running", "starting") and pid and not _alive(pid["pid"]):
            st["state"] = "interrupted"
        return st

    def runs(self) -> list[dict[str, Any]]:
        if not RUNS.exists():
            return []
        out = []
        for d in sorted(RUNS.iterdir(), reverse=True):
            s = _read_json(d / "settings.json")
            if not d.is_dir() or s is None:
                continue
            evals, _ = _read_lines(d / "evals.jsonl", 0)
            out.append({
                "id": d.name, "size": s["size"], "minutes": s["minutes"], "params": s["params"],
                "status": self.run_state(d.name),
                "val_loss": evals[-1]["val_loss"] if evals else None,
            })  # fmt: skip
        return out

    def decode_tokens(self, ids: list[int]) -> list[str]:
        tok = self.tokenizer()
        return [tok.decode([i]) for i in ids]


def create_blueprint() -> Blueprint:
    bp = Blueprint("corpus", __name__, url_prefix="/api/corpus")
    sess = CorpusSession()

    def py_module(module: str, *args: str) -> subprocess.Popen:
        try:
            log = open(DATA_DIR / f"{module.rsplit('.', 1)[-1]}.log", "w")  # noqa: SIM115 - owned by the child
        except OSError as exc:
            raise ApiError(f"cannot write log file: {exc}", 500) from exc
        return subprocess.Popen(  # noqa: S603 - fixed module, arguments built by us
            [sys.executable, "-m", f"learn_neural_networks.corpus.{module}", *args],
            stdout=log, stderr=subprocess.STDOUT,
        )

    @bp.get("/status")
    def status():
        with sess.lock:
            meta = _read_json(CORPUS / "meta.json")
            prep = None
            if sess.prep_proc is not None:
                prep = _read_json(DATA_DIR / "prepare_status.json") or {"stage": "starting"}
                if sess.prep_proc.poll() is not None:
                    prep["finished"] = True
                    prep["exit_code"] = sess.prep_proc.returncode
            from .corpus.prepare import DEFAULT_SOURCE

            return jsonify({
                "mlx": _mlx_available(),
                "prepared": meta is not None and (CORPUS / "train.bin").exists(),
                "meta": meta,
                "source": str(DEFAULT_SOURCE),
                "source_exists": DEFAULT_SOURCE.exists(),
                "prepare": prep,
                "runs": sess.runs(),
                "active": sess.active if sess.train_proc and sess.train_proc.poll() is None else None,
            })  # fmt: skip

    @bp.post("/prepare")
    def prepare():
        with sess.lock:
            if sess.prep_proc is not None and sess.prep_proc.poll() is None:
                raise ApiError("already preparing", 409)
            sess.prep_proc = py_module("prepare", "--status", str(DATA_DIR / "prepare_status.json"))
            return jsonify({"started": True})

    @bp.post("/train")
    def train():
        from .corpus.model import PRESETS

        body = request.get_json(force=True) or {}
        size = body.get("size", "tiny")
        if size not in PRESETS:
            raise ApiError(f"size must be one of {list(PRESETS)}")
        minutes = as_float(body, "minutes", 5.0, 0.5, 60.0)
        with sess.lock:
            if not _mlx_available():
                raise ApiError("MLX is not available (needs a Mac with Apple silicon)", 409)
            if not (CORPUS / "train.bin").exists():
                raise ApiError("prepare the corpus first", 409)
            if sess.train_proc is not None and sess.train_proc.poll() is None:
                raise ApiError("a training run is already in progress", 409)
            run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{size}"
            run = RUNS / run_id
            run.mkdir(parents=True)
            sess.train_proc = py_module("train", "--run", str(run), "--size", size, "--minutes", str(minutes))
            (run / "pid.json").write_text(json.dumps({"pid": sess.train_proc.pid}))
            sess.active = run_id
            return jsonify({"id": run_id})

    @bp.post("/stop")
    def stop():
        with sess.lock:
            if sess.train_proc is not None and sess.train_proc.poll() is None:
                sess.train_proc.terminate()  # the trainer finishes its step, evaluates and saves
                return jsonify({"stopping": True})
            return jsonify({"stopping": False})

    @bp.get("/runs/<run_id>")
    def run_info(run_id: str):
        d = sess.run_dir(run_id)
        metrics, metrics_next = _read_lines(d / "metrics.jsonl", as_int(request.args, "metrics_since", 0, 0, 10**9))
        evals, evals_next = _read_lines(d / "evals.jsonl", as_int(request.args, "evals_since", 0, 0, 10**9))
        return jsonify({
            "id": run_id,
            "settings": _read_json(d / "settings.json"),
            "status": sess.run_state(run_id),
            "metrics": metrics, "metrics_next": metrics_next,
            "evals": evals, "evals_next": evals_next,
        })  # fmt: skip

    @bp.post("/tokenize")
    def tokenize():
        text = str((request.get_json(force=True) or {}).get("text", ""))[:5000]
        with sess.lock:
            ids = sess.tokenizer().encode(text).ids
            return jsonify({"tokens": [{"id": i, "text": t} for i, t in zip(ids, sess.decode_tokens(ids), strict=True)]})

    @bp.get("/vocab")
    def vocab():
        """Text of every token id, so the browser can decode ids stored in the evaluations."""
        with sess.lock:
            tok = sess.tokenizer()
            return jsonify({"tokens": sess.decode_tokens(list(range(tok.get_vocab_size())))})

    @bp.post("/passages")
    def passages():
        """Token texts of the held-out passages (the heat-map colours come from the run's evals)."""
        with sess.lock:
            meta = _read_json(CORPUS / "meta.json") or {}
            tok = sess.tokenizer()
            out = []
            for p in meta.get("passages", []):
                ids = tok.encode(p).ids[:257]
                out.append({"ids": ids, "texts": sess.decode_tokens(ids)})
            return jsonify({"passages": out, "prompts": meta.get("prompts", [])})

    @bp.post("/generate")
    def generate():
        """Continue a prompt (text) or a token sequence (ids, used for branching)."""
        from .corpus import model as M

        body = request.get_json(force=True) or {}
        n = as_int(body, "n", 40, 1, 300)
        temperature = as_float(body, "temperature", 0.8, 0.05, 2.0)
        seed = as_int(body, "seed", int(time.time() * 1000) % 2**31, 0, 2**31 - 1)
        with sess.lock:
            tok = sess.tokenizer()
            model = sess.model(str(body.get("run", "")))
            raw_ids = body.get("ids")
            if raw_ids is None:
                raw_ids = tok.encode(str(body.get("prompt", ""))[:2000]).ids
            ids: list[int] = [int(i) for i in raw_ids][-2000:]
            if not ids:
                doc = tok.token_to_id("<|doc|>")
                ids = [int(doc) if doc is not None else 0]
            gen = M.sample(model, ids, n, temperature, np.random.default_rng(seed))
            texts = sess.decode_tokens([g["id"] for g in gen])
            alt_ids = sorted({a for g in gen for a, _ in g["alts"]})
            alt_text = dict(zip(alt_ids, sess.decode_tokens(alt_ids), strict=True))
            return jsonify({
                "prompt": [{"id": i, "text": t} for i, t in zip(ids, sess.decode_tokens(ids), strict=True)],
                "tokens": [
                    {"id": g["id"], "text": t, "p": g["p"], "entropy": g["entropy"],
                     "alts": [{"id": a, "text": alt_text[a], "p": p} for a, p in g["alts"]]}
                    for g, t in zip(gen, texts, strict=True)
                ],
            })  # fmt: skip

    @bp.post("/score")
    def score():
        """How surprised is the model by every token of a text?"""
        from .corpus import model as M

        body = request.get_json(force=True) or {}
        with sess.lock:
            tok = sess.tokenizer()
            model = sess.model(str(body.get("run", "")))
            ids = tok.encode(str(body.get("text", ""))[:3000]).ids[: model.config.context + 1]
            if len(ids) < 2:
                raise ApiError("text is too short")
            loss, top = M.score(model, ids)
            texts = sess.decode_tokens(ids)
            top_texts = sess.decode_tokens(top.tolist())
            return jsonify({
                "tokens": [{"text": texts[0], "loss": None, "top": None}] + [
                    {"text": texts[i + 1], "loss": float(loss[i]), "top": top_texts[i]} for i in range(len(loss))
                ],
                "mean": float(loss.mean()),
            })  # fmt: skip

    return bp
