"""A tiny character-level GPT (decoder-only transformer) in plain NumPy.

    tokens → token embedding E[tok] + position embedding P[pos]                (residual stream x)
    for every layer:
        x = x + Attention(LayerNorm(x))      causal self-attention, H heads
        x = x + MLP(LayerNorm(x))            d → 4d (ReLU) → d
    logits = LayerNorm(x) @ W_out + b_out → softmax → next-character distribution

Every position predicts the *next* character at the same time; the causal mask makes sure
position i can only look at positions ≤ i. Backpropagation is written out by hand and
all intermediate values are kept so the browser can show them. Training uses Adam.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LN_EPS = 1e-5


def _ln_fwd(x, g, b):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + LN_EPS)
    xhat = (x - mu) * rstd
    return xhat * g + b, (xhat, rstd)


def _ln_bwd(dy, g, cache):
    xhat, rstd = cache
    dg = (dy * xhat).reshape(-1, xhat.shape[-1]).sum(0)
    db = dy.reshape(-1, dy.shape[-1]).sum(0)
    dxhat = dy * g
    dx = rstd * (dxhat - dxhat.mean(-1, keepdims=True) - xhat * (dxhat * xhat).mean(-1, keepdims=True))
    return dx, dg, db


def _softmax(z, axis=-1):
    e = np.exp(z - z.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


@dataclass
class GptTrace:
    idx: np.ndarray  # (B, T) input tokens
    x0: np.ndarray  # embeddings (residual stream before layer 0)
    x_att: list[np.ndarray] = field(default_factory=list)  # residual after attention, per layer
    x_mlp: list[np.ndarray] = field(default_factory=list)  # residual after MLP, per layer
    att: list[np.ndarray] = field(default_factory=list)  # attention probabilities (B, H, T, T)
    probs: np.ndarray | None = None  # (B, T, V)
    cache: list = field(default_factory=list, repr=False)
    # backward
    loss: float | None = None
    loss_pos: np.ndarray | None = None  # (B, T) per position (0 where masked)
    g_x0: np.ndarray | None = None
    g_att_res: list[np.ndarray] | None = None  # dL/d residual after attention
    g_mlp_res: list[np.ndarray] | None = None  # dL/d residual after MLP
    g_att: list[np.ndarray] | None = None  # dL/d attention probabilities
    grads: dict[str, np.ndarray] | None = None


class TinyGPT:
    kind = "gpt"

    def __init__(self, vocab: int, context: int, d: int, heads: int, layers: int, seed: int = 0):
        if d % heads:
            raise ValueError("width must be divisible by the number of heads")
        self.V, self.T, self.d, self.H, self.L = vocab, context, d, heads, layers
        rng = np.random.default_rng(seed)
        n = lambda *s, std: rng.normal(0.0, std, s)  # noqa: E731
        p: dict[str, np.ndarray] = {"E": n(vocab, d, std=0.3), "P": n(context, d, std=0.1)}
        s = 1.0 / np.sqrt(d)
        for i in range(layers):
            p |= {
                f"{i}.ln1_g": np.ones(d), f"{i}.ln1_b": np.zeros(d),
                f"{i}.Wqkv": n(d, 3 * d, std=s), f"{i}.bqkv": np.zeros(3 * d),
                f"{i}.Wo": n(d, d, std=s / np.sqrt(2 * layers)), f"{i}.bo": np.zeros(d),
                f"{i}.ln2_g": np.ones(d), f"{i}.ln2_b": np.zeros(d),
                f"{i}.W1": n(d, 4 * d, std=s), f"{i}.b1": np.zeros(4 * d),
                f"{i}.W2": n(4 * d, d, std=1 / np.sqrt(4 * d) / np.sqrt(2 * layers)), f"{i}.b2": np.zeros(d),
            }  # fmt: skip
        p |= {"lnf_g": np.ones(d), "lnf_b": np.zeros(d), "Wout": n(d, vocab, std=0.02), "bout": np.zeros(vocab)}
        self.p = p
        self.m = {k: np.zeros_like(v) for k, v in p.items()}
        self.v = {k: np.zeros_like(v) for k, v in p.items()}
        self.t = 0

    def n_params(self) -> int:
        return sum(v.size for v in self.p.values())

    # ------------------------------------------------------------------ forward
    def forward(self, idx: np.ndarray) -> GptTrace:
        p, H = self.p, self.H
        idx = np.atleast_2d(idx)
        B, T = idx.shape
        hd = self.d // H
        x = p["E"][idx] + p["P"][:T]
        tr = GptTrace(idx=idx, x0=x)
        mask = np.triu(np.full((T, T), -1e9), 1)
        for i in range(self.L):
            h, c1 = _ln_fwd(x, p[f"{i}.ln1_g"], p[f"{i}.ln1_b"])
            qkv = h @ p[f"{i}.Wqkv"] + p[f"{i}.bqkv"]
            q, k, v = (t.reshape(B, T, H, hd).transpose(0, 2, 1, 3) for t in np.split(qkv, 3, axis=-1))
            a = _softmax(q @ k.transpose(0, 1, 3, 2) / np.sqrt(hd) + mask)
            o = (a @ v).transpose(0, 2, 1, 3).reshape(B, T, self.d)
            x = x + o @ p[f"{i}.Wo"] + p[f"{i}.bo"]
            tr.x_att.append(x)
            h2, c2 = _ln_fwd(x, p[f"{i}.ln2_g"], p[f"{i}.ln2_b"])
            u = h2 @ p[f"{i}.W1"] + p[f"{i}.b1"]
            r = np.maximum(u, 0.0)
            x = x + r @ p[f"{i}.W2"] + p[f"{i}.b2"]
            tr.x_mlp.append(x)
            tr.att.append(a)
            tr.cache.append((h, c1, q, k, v, a, o, h2, c2, u, r))
        hf, cf = _ln_fwd(x, p["lnf_g"], p["lnf_b"])
        tr.probs = _softmax(hf @ p["Wout"] + p["bout"])
        tr.cache.append((hf, cf))
        return tr

    # ------------------------------------------------------------------ backward
    def backward(self, idx: np.ndarray, targets: np.ndarray) -> GptTrace:
        """targets: (B, T) next tokens, -1 = ignore (padding). Loss = mean over valid positions."""
        p, H = self.p, self.H
        tr = self.forward(idx)
        assert tr.probs is not None
        targets = np.atleast_2d(targets)
        B, T = tr.idx.shape
        hd = self.d // H
        valid = targets >= 0
        count = max(int(valid.sum()), 1)
        tt = np.where(valid, targets, 0)
        pt = np.take_along_axis(tr.probs, tt[..., None], axis=-1)[..., 0]
        tr.loss_pos = np.where(valid, -np.log(np.clip(pt, 1e-12, None)), 0.0)
        tr.loss = float(tr.loss_pos.sum() / count)

        g: dict[str, np.ndarray] = {}
        dlog = tr.probs.copy()
        dlog[np.arange(B)[:, None], np.arange(T)[None, :], tt] -= 1.0
        dlog *= valid[..., None] / count
        hf, cf = tr.cache[-1]
        g["Wout"] = hf.reshape(-1, self.d).T @ dlog.reshape(-1, self.V)
        g["bout"] = dlog.reshape(-1, self.V).sum(0)
        dx, g["lnf_g"], g["lnf_b"] = _ln_bwd(dlog @ p["Wout"].T, p["lnf_g"], cf)

        g_att_res: list[np.ndarray] = [np.empty(0)] * self.L
        g_mlp_res: list[np.ndarray] = [np.empty(0)] * self.L
        g_att: list[np.ndarray] = [np.empty(0)] * self.L
        flat = lambda a: a.reshape(-1, a.shape[-1])  # noqa: E731
        for i in reversed(range(self.L)):
            h, c1, q, k, v, a, o, h2, c2, u, r = tr.cache[i]
            g_mlp_res[i] = dx
            # MLP branch
            g[f"{i}.W2"] = flat(r).T @ flat(dx)
            g[f"{i}.b2"] = flat(dx).sum(0)
            du = (dx @ p[f"{i}.W2"].T) * (u > 0)
            g[f"{i}.W1"] = flat(h2).T @ flat(du)
            g[f"{i}.b1"] = flat(du).sum(0)
            dh2, g[f"{i}.ln2_g"], g[f"{i}.ln2_b"] = _ln_bwd(du @ p[f"{i}.W1"].T, p[f"{i}.ln2_g"], c2)
            dx = dx + dh2
            g_att_res[i] = dx
            # attention branch
            g[f"{i}.Wo"] = flat(o).T @ flat(dx)
            g[f"{i}.bo"] = flat(dx).sum(0)
            do = (dx @ p[f"{i}.Wo"].T).reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            da = do @ v.transpose(0, 1, 3, 2)
            g_att[i] = da
            dv = a.transpose(0, 1, 3, 2) @ do
            ds = a * (da - (da * a).sum(-1, keepdims=True)) / np.sqrt(hd)
            dq = ds @ k
            dk = ds.transpose(0, 1, 3, 2) @ q
            dqkv = np.concatenate([t.transpose(0, 2, 1, 3).reshape(B, T, self.d) for t in (dq, dk, dv)], axis=-1)
            g[f"{i}.Wqkv"] = flat(h).T @ flat(dqkv)
            g[f"{i}.bqkv"] = flat(dqkv).sum(0)
            dh, g[f"{i}.ln1_g"], g[f"{i}.ln1_b"] = _ln_bwd(dqkv @ p[f"{i}.Wqkv"].T, p[f"{i}.ln1_g"], c1)
            dx = dx + dh
        tr.g_x0 = dx
        g["E"] = np.zeros_like(p["E"])
        np.add.at(g["E"], tr.idx.ravel(), flat(dx))
        g["P"] = np.zeros_like(p["P"])
        g["P"][:T] = dx.sum(0)
        tr.g_att_res, tr.g_mlp_res, tr.g_att, tr.grads = g_att_res, g_mlp_res, g_att, g
        return tr

    # ------------------------------------------------------------------ update (Adam)
    def adam_step(self, grads: dict[str, np.ndarray], lr: float, b1: float = 0.9, b2: float = 0.99) -> None:
        self.t += 1
        for k, gk in grads.items():
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk * gk
            mh = self.m[k] / (1 - b1**self.t)
            vh = self.v[k] / (1 - b2**self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)

    def train_batch(self, idx, targets, lr: float) -> GptTrace:
        tr = self.backward(idx, targets)
        assert tr.grads is not None
        self.adam_step(tr.grads, lr)
        return tr

    # ------------------------------------------------------------------ generation
    def generate(self, prefix: list[int], rng: np.random.Generator, temperature: float = 1.0,
                 stop: int = 0) -> list[int]:
        """Sample characters until `stop` is produced or the context is full."""
        seq = list(prefix)
        while len(seq) < self.T:
            probs = self.forward(np.array([seq])).probs
            assert probs is not None
            logits = np.log(np.clip(probs[0, -1], 1e-12, None)) / max(temperature, 1e-3)
            nxt = int(rng.choice(self.V, p=_softmax(logits)))
            seq.append(nxt)
            if nxt == stop:
                break
        return seq
