"""Train the small GPT on the prepared corpus within a fixed time budget.

Everything the web UI shows is written to the run folder while training:

    status.json     state, step, elapsed time, tokens seen
    metrics.jsonl   training loss every ~0.5 s
    evals.jsonl     every `--eval-every` seconds: validation loss, a sample continuation for
                    each fixed prompt (same random seed each time, so you see the model change,
                    not the dice) and the per-token surprise on the held-out passages
    model/          the latest weights (for interactive generation)

    uv run python -m learn_neural_networks.corpus.train --minutes 5 --size small
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from tokenizers import Tokenizer

from . import model as M
from .prepare import OUT_DIR as DATA

STOP = False


def _stop(*_):
    global STOP
    STOP = True


def write_status(run: Path, **kw) -> None:
    tmp = run / "status.tmp"
    tmp.write_text(json.dumps(kw))
    tmp.replace(run / "status.json")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the small GPT on the prepared corpus")
    ap.add_argument("--run", type=Path, required=True, help="output folder")
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--size", choices=list(M.PRESETS), default="tiny")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--eval-every", type=float, default=15.0, help="seconds")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    run: Path = a.run
    run.mkdir(parents=True, exist_ok=True)
    try:
        meta = json.loads((DATA / "meta.json").read_text())
        tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        write_status(run, state="error", error=f"corpus not prepared: {exc}")
        raise SystemExit(f"prepare the corpus first (python -m learn_neural_networks.corpus.prepare): {exc}") from exc
    train = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")
    val = np.memmap(DATA / "val.bin", dtype=np.uint16, mode="r")

    d, layers, heads, context = M.PRESETS[a.size]
    cfg = M.GPTConfig(vocab=meta["vocab_size"], context=context, d=d, layers=layers, heads=heads)
    mx.random.seed(a.seed)
    model = M.GPT(cfg)
    n_params = model.n_params()
    budget = a.minutes * 60
    settings = {**vars(a), "run": str(run), "params": n_params, "config": cfg.__dict__, "budget_s": budget}
    (run / "settings.json").write_text(json.dumps(settings, indent=1))

    # learning rate: short warm-up, then cosine decay to 10% – scheduled by *time*, so the run
    # always ends exactly at the budget with a fully decayed learning rate
    clock = {"t": 0.0}

    def lr_schedule(_step):
        f = clock["t"] / budget
        warm = min(1.0, clock["t"] / max(0.03 * budget, 3.0))
        return mx.array(a.lr * warm * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(f, 1.0)))))

    opt = optim.AdamW(learning_rate=lr_schedule, weight_decay=0.1, betas=[0.9, 0.95])

    def loss_fn(m, x, y):
        return nn.losses.cross_entropy(m(x), y, reduction="mean")

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    rng = np.random.default_rng(a.seed)

    def batch(data, n):
        starts = rng.integers(0, len(data) - context - 1, size=n)
        xy = np.stack([data[s : s + context + 1] for s in starts]).astype(np.int32)
        return mx.array(xy[:, :-1]), mx.array(xy[:, 1:])

    def step(x, y):
        loss, grads = loss_and_grad(model, x, y)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return loss

    # fixed evaluation material
    vrng = np.random.default_rng(123)
    val_starts = vrng.integers(0, len(val) - context - 1, size=48)
    val_x = np.stack([val[s : s + context] for s in val_starts]).astype(np.int32)
    val_y = np.stack([val[s + 1 : s + context + 1] for s in val_starts]).astype(np.int32)
    passages = [tok.encode(p).ids[: context + 1] for p in meta["passages"]]
    prompts = [tok.encode(p).ids for p in meta["prompts"]]

    def evaluate(step_no: int, tokens: int, elapsed: float) -> None:
        model.eval()
        vl = float(np.mean([
            loss_fn(model, mx.array(val_x[i : i + 16]), mx.array(val_y[i : i + 16])).item()
            for i in range(0, len(val_x), 16)
        ]))  # fmt: skip
        samples = []
        for p in prompts:
            gen = M.sample(model, p, 40, temperature=0.8, rng=np.random.default_rng(7))
            samples.append(tok.decode([g["id"] for g in gen]))
        surprise = []
        for ids in passages:
            s, top = M.score(model, ids)
            surprise.append({"loss": np.round(s, 3).tolist(), "top": top.tolist()})
        rec = {"step": step_no, "tokens": tokens, "elapsed": round(elapsed, 1), "val_loss": vl,
               "samples": samples, "surprise": surprise}  # fmt: skip
        try:
            with open(run / "evals.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError as exc:
            print(f"warning: could not write evaluation: {exc}", flush=True)
        M.save(model, run / "model")
        model.train()

    print(f"{n_params / 1e6:.1f}M parameters, {a.minutes} min budget, run → {run}", flush=True)
    try:
        metrics = open(run / "metrics.jsonl", "a")  # noqa: SIM115 - kept open for the whole run
    except OSError as exc:
        raise SystemExit(f"cannot write to the run folder {run}: {exc}") from exc
    t0 = time.time()
    step_no = tokens = 0
    last_metric = last_eval = -1e9
    losses: list[float] = []
    write_status(run, state="running", step=0, elapsed=0, tokens=0, budget=budget, params=n_params)
    evaluate(0, 0, 0.0)
    last_eval = 0.0
    try:
        while not STOP:
            clock["t"] = time.time() - t0
            if clock["t"] >= budget:
                break
            x, y = batch(train, a.batch)
            loss = step(x, y)
            mx.eval(loss, model.parameters(), opt.state)
            step_no += 1
            tokens += a.batch * context
            losses.append(loss.item())
            now = time.time() - t0
            if now - last_metric >= 0.5:
                last_metric = now
                rec = {"step": step_no, "tokens": tokens, "elapsed": round(now, 2),
                       "loss": float(np.mean(losses)), "lr": lr_schedule(0).item()}  # fmt: skip
                metrics.write(json.dumps(rec) + "\n")
                metrics.flush()
                losses.clear()
                write_status(run, state="running", step=step_no, elapsed=now, tokens=tokens, budget=budget,
                             params=n_params)  # fmt: skip
            if now - last_eval >= a.eval_every:
                last_eval = now
                evaluate(step_no, tokens, now)
        elapsed = time.time() - t0
        evaluate(step_no, tokens, elapsed)
        write_status(run, state="stopped" if STOP else "done", step=step_no, elapsed=elapsed, tokens=tokens,
                     budget=budget, params=n_params)  # fmt: skip
        print(f"done: {step_no} steps, {tokens / 1e6:.1f}M tokens in {elapsed:.0f}s", flush=True)
    except Exception as exc:
        write_status(run, state="error", error=f"{type(exc).__name__}: {exc}", step=step_no, tokens=tokens,
                     elapsed=time.time() - t0, budget=budget, params=n_params)  # fmt: skip
        raise
    finally:
        metrics.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
