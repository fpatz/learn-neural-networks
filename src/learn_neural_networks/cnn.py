"""A small convolutional network in plain NumPy.

Architecture:  input (1×R×R)
               → [conv k×k, F filters, 'same' padding → ReLU → 2×2 max-pool] × n
               → flatten → dense hidden layers (ReLU) → softmax output

Like `network.MLP`, every intermediate value is kept so the browser can show it:

conv forward   z[f,y,x] = Σ_c Σ_ij K[f,c,i,j] · a[c, y+i, x+j] + b[f]       a = ReLU(z)
pool forward   p[f,y,x] = max of the 2×2 block
conv backward  ∂L/∂K[f,c,i,j] = Σ_y,x  δ[f,y,x] · a_in[c, y+i, x+j]   (blame collected
                                                                       from every position)
               δ_in = "full" convolution of δ with the flipped kernels, × ReLU'
pool backward  the gradient goes only to the position that was the maximum
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .network import softmax


@dataclass
class CnnTrace:
    x: np.ndarray  # (N, 1, R, R)
    conv_in: list[np.ndarray] = field(default_factory=list)  # padded input of each conv
    conv_z: list[np.ndarray] = field(default_factory=list)  # (N, F, H, W)
    conv_a: list[np.ndarray] = field(default_factory=list)  # ReLU(z)
    pool: list[np.ndarray] = field(default_factory=list)  # (N, F, H/2, W/2)
    zs: list[np.ndarray] = field(default_factory=list)  # dense pre-activations
    acts: list[np.ndarray] = field(default_factory=list)  # dense activations; acts[0] = flatten
    # backward
    conv_delta: list[np.ndarray] | None = None  # δ = ∂L/∂z of every conv layer
    pool_grad: list[np.ndarray] | None = None  # ∂L/∂(pooled output)
    deltas: list[np.ndarray] | None = None  # dense δ
    grad_k: list[np.ndarray] | None = None
    grad_kb: list[np.ndarray] | None = None
    grad_w: list[np.ndarray] | None = None
    grad_b: list[np.ndarray] | None = None
    loss: float | None = None


class CNN:
    kind = "cnn"

    def __init__(
        self,
        res: int,
        filters: list[int],
        hidden: list[int],
        n_classes: int,
        kernel: int = 3,
        seed: int = 0,
    ):
        if res % (2 ** len(filters)):
            raise ValueError(f"resolution {res} must be divisible by 2^{len(filters)}")
        rng = np.random.default_rng(seed)
        self.res, self.k, self.filters = res, kernel, list(filters)
        self.activation = "relu"
        self.K: list[np.ndarray] = []
        self.kb: list[np.ndarray] = []
        c, r = 1, res
        self.map_res: list[tuple[int, int]] = []  # (conv output res, pooled res)
        for f in filters:
            std = np.sqrt(2.0 / (c * kernel * kernel))
            self.K.append(rng.normal(0, std, (f, c, kernel, kernel)))
            self.kb.append(np.zeros(f))
            self.map_res.append((r, r // 2))
            c, r = f, r // 2
        self.flat = c * r * r
        self.sizes = [self.flat, *hidden, n_classes]  # dense part
        self.W: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        for n_in, n_out in zip(self.sizes[:-1], self.sizes[1:], strict=True):
            self.W.append(rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_out)))
            self.b.append(np.zeros(n_out))
        self.v = [np.zeros_like(p) for p in self.params()]

    def params(self) -> list[np.ndarray]:
        return [*self.K, *self.kb, *self.W, *self.b]

    @property
    def n_conv(self) -> int:
        return len(self.K)

    # ------------------------------------------------------------------ forward
    def forward(self, x: np.ndarray) -> CnnTrace:
        # inputs arrive in [0, 1]; centring them around 0 makes training much easier
        a = np.asarray(x, dtype=np.float64).reshape(-1, 1, self.res, self.res) - 0.5
        tr = CnnTrace(x=a)
        p = self.k // 2
        for K, kb in zip(self.K, self.kb, strict=True):
            ap = np.pad(a, ((0, 0), (0, 0), (p, p), (p, p)))
            win = sliding_window_view(ap, (self.k, self.k), axis=(2, 3))  # N,C,H,W,k,k
            z = np.einsum("nchwij,fcij->nfhw", win, K, optimize=True) + kb[None, :, None, None]
            act = np.maximum(z, 0.0)
            n, f, h, w = act.shape
            pooled = act.reshape(n, f, h // 2, 2, w // 2, 2).max(axis=(3, 5))
            tr.conv_in.append(ap)
            tr.conv_z.append(z)
            tr.conv_a.append(act)
            tr.pool.append(pooled)
            a = pooled
        h = a.reshape(len(a), -1)
        tr.acts.append(h)
        for i, (w, b) in enumerate(zip(self.W, self.b, strict=True)):
            z = h @ w + b
            h = softmax(z) if i == len(self.W) - 1 else np.maximum(z, 0.0)
            tr.zs.append(z)
            tr.acts.append(h)
        return tr

    def predict_proba(self, x: np.ndarray, batch: int = 1000) -> np.ndarray:
        x = np.asarray(x)
        return np.concatenate([self.forward(x[i : i + batch]).acts[-1] for i in range(0, len(x), batch)])

    # ------------------------------------------------------------------ backward
    def backward(self, x: np.ndarray, y: np.ndarray) -> CnnTrace:
        tr = self.forward(x)
        n = tr.x.shape[0]
        probs = tr.acts[-1]
        onehot = np.zeros_like(probs)
        onehot[np.arange(n), y] = 1.0
        tr.loss = float(-np.log(np.clip(probs[np.arange(n), y], 1e-12, None)).mean())

        # dense part (identical to the MLP)
        L = len(self.W)
        deltas: list[np.ndarray] = [np.empty(0)] * L
        grad_w: list[np.ndarray] = [np.empty(0)] * L
        grad_b: list[np.ndarray] = [np.empty(0)] * L
        delta = (probs - onehot) / n
        back = delta
        for layer in reversed(range(L)):
            deltas[layer] = delta
            grad_w[layer] = tr.acts[layer].T @ delta
            grad_b[layer] = delta.sum(axis=0)
            back = delta @ self.W[layer].T
            if layer > 0:
                delta = back * (tr.zs[layer - 1] > 0)
        g = back.reshape(tr.pool[-1].shape)  # ∂L/∂(last pooled maps)

        # conv part
        p = self.k // 2
        conv_delta: list[np.ndarray] = [np.empty(0)] * self.n_conv
        pool_grad: list[np.ndarray] = [np.empty(0)] * self.n_conv
        grad_k: list[np.ndarray] = [np.empty(0)] * self.n_conv
        grad_kb: list[np.ndarray] = [np.empty(0)] * self.n_conv
        for i in reversed(range(self.n_conv)):
            pool_grad[i] = g
            act = tr.conv_a[i]
            nn, f, h, w = act.shape
            # un-pool: route the gradient to the max position of every 2×2 block
            blocks = act.reshape(nn, f, h // 2, 2, w // 2, 2)
            mask = blocks == tr.pool[i][:, :, :, None, :, None]
            mask = mask / np.maximum(mask.sum(axis=(3, 5), keepdims=True), 1)  # ties: split
            d_act = (mask * g[:, :, :, None, :, None]).reshape(nn, f, h, w)
            d_z = d_act * (tr.conv_z[i] > 0)
            conv_delta[i] = d_z
            win = sliding_window_view(tr.conv_in[i], (self.k, self.k), axis=(2, 3))
            grad_k[i] = np.einsum("nfhw,nchwij->fcij", d_z, win, optimize=True)
            grad_kb[i] = d_z.sum(axis=(0, 2, 3))
            if i > 0:
                # ∂L/∂input = full correlation of δ with the 180°-rotated kernels
                dp = np.pad(d_z, ((0, 0), (0, 0), (p, p), (p, p)))
                dwin = sliding_window_view(dp, (self.k, self.k), axis=(2, 3))
                g = np.einsum("nfhwij,fcij->nchw", dwin, self.K[i][:, :, ::-1, ::-1], optimize=True)
        tr.conv_delta, tr.pool_grad, tr.deltas = conv_delta, pool_grad, deltas
        tr.grad_k, tr.grad_kb, tr.grad_w, tr.grad_b = grad_k, grad_kb, grad_w, grad_b
        return tr

    # ------------------------------------------------------------------ update
    def apply_trace(self, tr: CnnTrace, lr: float, momentum: float = 0.0) -> None:
        if tr.grad_k is None or tr.grad_kb is None or tr.grad_w is None or tr.grad_b is None:
            raise ValueError("trace has no gradients - call backward() first")
        grads = [*tr.grad_k, *tr.grad_kb, *tr.grad_w, *tr.grad_b]
        for i, (p, g) in enumerate(zip(self.params(), grads, strict=True)):
            if momentum:
                self.v[i] = momentum * self.v[i] - lr * g
                p += self.v[i]
            else:
                p -= lr * g

    def train_batch(self, x, y, lr: float, momentum: float = 0.0) -> CnnTrace:
        tr = self.backward(x, y)
        self.apply_trace(tr, lr, momentum)
        return tr
