"""A small GPT in MLX (Apple GPU) plus helpers for scoring and sampling text."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

PRESETS = {  # name: (width, layers, heads, context)
    "tiny": (192, 4, 4, 256),
    "small": (256, 6, 4, 256),
    "medium": (384, 6, 6, 256),
}


@dataclass
class GPTConfig:
    vocab: int
    context: int = 256
    d: int = 256
    layers: int = 6
    heads: int = 4


class Block(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.heads = c.heads
        self.ln1 = nn.LayerNorm(c.d)
        self.qkv = nn.Linear(c.d, 3 * c.d)
        self.proj = nn.Linear(c.d, c.d)
        self.ln2 = nn.LayerNorm(c.d)
        self.fc1 = nn.Linear(c.d, 4 * c.d)
        self.fc2 = nn.Linear(4 * c.d, c.d)

    def __call__(self, x, mask):
        B, T, D = x.shape
        q, k, v = mx.split(self.qkv(self.ln1(x)), 3, axis=-1)
        q, k, v = (t.reshape(B, T, self.heads, -1).transpose(0, 2, 1, 3) for t in (q, k, v))
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=(D // self.heads) ** -0.5, mask=mask)
        x = x + self.proj(a.transpose(0, 2, 1, 3).reshape(B, T, D))
        return x + self.fc2(nn.gelu(self.fc1(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.config = c
        self.tok = nn.Embedding(c.vocab, c.d)
        self.pos = nn.Embedding(c.context, c.d)
        self.blocks = [Block(c) for _ in range(c.layers)]
        self.lnf = nn.LayerNorm(c.d)

    def __call__(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(mx.arange(T))
        mask = nn.MultiHeadAttention.create_additive_causal_mask(T).astype(x.dtype)
        for b in self.blocks:
            x = b(x, mask)
        return self.tok.as_linear(self.lnf(x))  # output layer shares the embedding table

    def n_params(self) -> int:
        from mlx.utils import tree_flatten

        return sum(v.size for _, v in tree_flatten(self.parameters()) if isinstance(v, mx.array))


def save(model: GPT, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    tmp = path / "weights.tmp.safetensors"
    model.save_weights(str(tmp))
    tmp.replace(path / "weights.safetensors")  # atomic: readers never see half a file
    (path / "config.json").write_text(json.dumps(asdict(model.config)))


def load(path: Path) -> GPT:
    model = GPT(GPTConfig(**json.loads((path / "config.json").read_text())))
    model.load_weights(str(path / "weights.safetensors"))
    model.eval()
    return model


# ----------------------------------------------------------------------------- inference helpers


def log_probs(model: GPT, ids: list[int]) -> np.ndarray:
    """log p(next token) for every position of `ids` (last `context` tokens)."""
    ctx = ids[-model.config.context :]
    out = nn.log_softmax(model(mx.array([ctx]))[0].astype(mx.float32), axis=-1)
    return np.array(out)


def score(model: GPT, ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Per-token surprise (−ln p) of ids[1:] given what came before, and the model's top guess."""
    lp = log_probs(model, ids[: model.config.context + 1])[:-1]
    target = np.array(ids[1 : len(lp) + 1])
    return -lp[np.arange(len(target)), target], lp.argmax(-1)


def top_next(model: GPT, ids: list[int], k: int = 8, temperature: float = 1.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Top-k next tokens and their probabilities (after temperature) + entropy in nats."""
    lp = log_probs(model, ids)[-1] / max(temperature, 1e-3)
    p = np.exp(lp - lp.max())
    p /= p.sum()
    order = np.argsort(-p)[:k]
    entropy = float(-(p * np.log(p + 1e-12)).sum())
    return order, p[order], entropy


def sample(model: GPT, ids: list[int], n: int, temperature: float, rng: np.random.Generator,
           k_alt: int = 5, stop: int | None = None) -> list[dict]:
    """Generate n tokens. For each: the chosen id, its probability, entropy and the alternatives."""
    ids = list(ids)
    out = []
    for _ in range(n):
        lp = log_probs(model, ids)[-1] / max(temperature, 1e-3)
        p = np.exp(lp - lp.max())
        p /= p.sum()
        tok = int(rng.choice(len(p), p=p))
        alt = np.argsort(-p)[:k_alt]
        out.append({
            "id": tok,
            "p": float(p[tok]),
            "entropy": float(-(p * np.log(p + 1e-12)).sum()),
            "alts": [[int(a), float(p[a])] for a in alt],
        })
        ids.append(tok)
        if stop is not None and tok == stop:
            break
    return out
