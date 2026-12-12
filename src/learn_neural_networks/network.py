"""A tiny fully-connected neural network written with plain NumPy.

Everything is explicit on purpose so that every intermediate quantity of the
forward and backward pass can be sent to the browser and visualised:

forward   z[l] = a[l-1] @ W[l] + b[l]          a[l] = f(z[l])   (softmax at the output)
loss      L = -log p[correct class]           (cross-entropy)
backward  δ[L] = p - y                          (softmax + cross-entropy)
          δ[l] = (δ[l+1] @ W[l+1].T) * f'(z[l])
gradients dL/dW[l] = a[l-1].T @ δ[l]           dL/db[l] = Σ δ[l]
update    W ← W - η · dL/dW   (optionally with momentum)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ACTIVATIONS = ("sigmoid", "tanh", "relu", "leaky_relu")


def activate(name: str, z: np.ndarray) -> np.ndarray:
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
    if name == "tanh":
        return np.tanh(z)
    if name == "relu":
        return np.maximum(z, 0.0)
    if name == "leaky_relu":
        return np.where(z > 0, z, 0.05 * z)
    raise ValueError(f"unknown activation {name}")


def activate_grad(name: str, z: np.ndarray, a: np.ndarray) -> np.ndarray:
    """f'(z), using the already computed activation a = f(z) where convenient."""
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a * a
    if name == "relu":
        return (z > 0).astype(z.dtype)
    if name == "leaky_relu":
        return np.where(z > 0, 1.0, 0.05).astype(z.dtype)
    raise ValueError(f"unknown activation {name}")


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


@dataclass
class Trace:
    """All intermediate values of one forward (+ optional backward) pass."""

    zs: list[np.ndarray]  # pre-activations, one per non-input layer
    acts: list[np.ndarray]  # activations, acts[0] is the input
    deltas: list[np.ndarray] | None = None  # δ = dL/dz, one per non-input layer
    grad_w: list[np.ndarray] | None = None
    grad_b: list[np.ndarray] | None = None
    loss: float | None = None


class MLP:
    kind = "mlp"

    def __init__(self, sizes: list[int], activation: str = "sigmoid", seed: int = 0):
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}")
        self.sizes = list(sizes)
        self.activation = activation
        rng = np.random.default_rng(seed)
        relu_like = activation in ("relu", "leaky_relu")
        self.W: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:], strict=True):
            std = np.sqrt((2.0 if relu_like else 1.0) / n_in)  # He / Xavier-ish
            self.W.append(rng.normal(0.0, std, (n_in, n_out)).astype(np.float64))
            self.b.append(np.zeros(n_out))
        self.vW = [np.zeros_like(w) for w in self.W]
        self.vb = [np.zeros_like(b) for b in self.b]

    @property
    def n_layers(self) -> int:
        return len(self.W)

    # ------------------------------------------------------------------ forward
    def forward(self, x: np.ndarray) -> Trace:
        a = np.atleast_2d(x).astype(np.float64)
        zs, acts = [], [a]
        for i, (w, b) in enumerate(zip(self.W, self.b, strict=True)):
            z = a @ w + b
            a = softmax(z) if i == self.n_layers - 1 else activate(self.activation, z)
            zs.append(z)
            acts.append(a)
        return Trace(zs=zs, acts=acts)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x).acts[-1]

    # ------------------------------------------------------------------ backward
    def backward(self, x: np.ndarray, y: np.ndarray) -> Trace:
        """Forward + backward pass. Loss is the mean cross-entropy over the batch."""
        tr = self.forward(x)
        n = tr.acts[0].shape[0]
        probs = tr.acts[-1]
        onehot = np.zeros_like(probs)
        onehot[np.arange(n), y] = 1.0
        tr.loss = float(-np.log(np.clip(probs[np.arange(n), y], 1e-12, None)).mean())

        deltas: list[np.ndarray] = [np.empty(0)] * self.n_layers
        grad_w: list[np.ndarray] = [np.empty(0)] * self.n_layers
        grad_b: list[np.ndarray] = [np.empty(0)] * self.n_layers
        delta = (probs - onehot) / n  # dL/dz at the softmax output
        for layer in reversed(range(self.n_layers)):
            deltas[layer] = delta
            grad_w[layer] = tr.acts[layer].T @ delta
            grad_b[layer] = delta.sum(axis=0)
            if layer > 0:
                back = delta @ self.W[layer].T  # error flowing back through the weights
                delta = back * activate_grad(self.activation, tr.zs[layer - 1], tr.acts[layer])
        tr.deltas, tr.grad_w, tr.grad_b = deltas, grad_w, grad_b
        return tr

    # ------------------------------------------------------------------ update
    def apply_gradients(
        self,
        grad_w: list[np.ndarray],
        grad_b: list[np.ndarray],
        lr: float,
        momentum: float = 0.0,
    ) -> None:
        for i in range(self.n_layers):
            if momentum:
                self.vW[i] = momentum * self.vW[i] - lr * grad_w[i]
                self.vb[i] = momentum * self.vb[i] - lr * grad_b[i]
                self.W[i] += self.vW[i]
                self.b[i] += self.vb[i]
            else:
                self.W[i] -= lr * grad_w[i]
                self.b[i] -= lr * grad_b[i]

    def apply_trace(self, tr: Trace, lr: float, momentum: float = 0.0) -> None:
        if tr.grad_w is None or tr.grad_b is None:
            raise ValueError("trace has no gradients - call backward() first")
        self.apply_gradients(tr.grad_w, tr.grad_b, lr, momentum)

    def train_batch(self, x, y, lr: float, momentum: float = 0.0) -> Trace:
        tr = self.backward(x, y)
        self.apply_trace(tr, lr, momentum)
        return tr
