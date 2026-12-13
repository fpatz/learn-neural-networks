"""A recurrent neural network that learns to *draw*, in plain NumPy.

A drawing is a sequence of small pen movements. At every step t the network reads one
movement and updates its memory (the hidden state h):

    x_t = [dx, dy, lifted, x, y]          the move that was just made (+ where the pen is now)
    h_t = tanh(x_t·Wx + h_{t-1}·Wh + b)   simple RNN  – or –
    LSTM: gates i, f, o and a cell state c that can carry information over long stretches

and then predicts the *next* movement as a probability distribution (a "mixture density
network", Bishop 1994; Graves 2013 for handwriting; Ha & Eck 2017 "sketch-rnn"):

    out_t = h_t·Wy + by  →  M weighted 2-D Gaussians for (dx, dy)  +  P(lift the pen)

Training minimises the surprise −log p(actual next move). Gradients flow backwards
through time (BPTT) and are written out by hand; all intermediate values are kept so the
browser can show them. Generation = repeatedly sampling a move and feeding it back in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

UNIT = 0.012  # one pen step = 1.2% of the paper width; offsets are measured in these units
N_IN = 5  # dx, dy, lifted, x, y
RHO_MAX = 0.95  # keeps the Gaussians from becoming infinitely thin lines
JUMP = 2.5  # a move longer than this many UNITs cannot be drawn in one step – the pen must be lifted
LOG2PI = float(np.log(2 * np.pi))


def features(d: np.ndarray, up: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Network input for moves `d` (…, 2, in UNITs) that arrived at page positions `pos` (…, 2)."""
    return np.concatenate([np.clip(d / 2.0, -3.0, 3.0), up[..., None].astype(float), (pos - 0.5) * 2.0], axis=-1)


def _sig(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def _softmax(z, axis=-1):
    e = np.exp(z - z.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


@dataclass
class Mixture:
    pi: np.ndarray  # (..., M) component weights
    mx: np.ndarray  # (..., M) means of dx
    my: np.ndarray
    sx: np.ndarray  # standard deviations
    sy: np.ndarray
    rho: np.ndarray  # correlation
    lift: np.ndarray  # (...,) probability that the pen is lifted for the next move
    pen: np.ndarray = field(repr=False)  # (..., 2) [down, up]


@dataclass
class RnnTrace:
    x: np.ndarray  # (B, T, N_IN) inputs
    h: np.ndarray  # (B, T, H) hidden state after each step
    h_prev: np.ndarray  # (B, T, H) hidden state before each step
    c: np.ndarray | None = None  # LSTM cell state after each step
    c_prev: np.ndarray | None = None
    gates: dict[str, np.ndarray] = field(default_factory=dict)  # LSTM: i, f, o, g  (B, T, H)
    out: np.ndarray | None = None  # (B, T, 6M+2) raw outputs
    mix: Mixture | None = None
    # backward
    loss: float | None = None
    loss_pos: np.ndarray | None = None  # (B, T) surprise per step (0 where masked)
    loss_xy: np.ndarray | None = None
    loss_pen: np.ndarray | None = None
    g_h: np.ndarray | None = None  # (B, T, H) dL/dh_t, everything that flows into h_t
    grads: dict[str, np.ndarray] | None = None
    grad_norm: float | None = None


class DrawingRNN:
    def __init__(self, cell: str = "lstm", hidden: int = 64, mixtures: int = 5, seed: int = 0, lift_weight: float = 1.0):
        if cell not in ("rnn", "lstm"):
            raise ValueError("cell must be 'rnn' or 'lstm'")
        self.cell, self.H, self.M = cell, hidden, mixtures
        # lifting the pen is rare (a few times per drawing) but shapes everything: a mistake about
        # a pen lift (whether it happens, and where the pen lands) can be made to count `lift_weight` times.
        self.lift_weight = float(lift_weight)
        G = 4 if cell == "lstm" else 1
        rng = np.random.default_rng(seed)
        H, n_out = hidden, 6 * mixtures + 2
        b = np.zeros(G * H)
        if cell == "lstm":
            b[H : 2 * H] = 1.0  # forget gate starts "open": remember by default
        Wh = np.concatenate([np.linalg.qr(rng.normal(0, 1, (H, H)))[0] for _ in range(G)], axis=1)
        self.p: dict[str, np.ndarray] = {
            "Wx": rng.normal(0, 1 / np.sqrt(N_IN), (N_IN, G * H)),
            "Wh": Wh * (1.0 if cell == "lstm" else 0.9),
            "b": b,
            "Wy": rng.normal(0, 0.5 / np.sqrt(H), (H, n_out)),
            "by": np.zeros(n_out),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def n_params(self) -> int:
        return sum(v.size for v in self.p.values())

    # ------------------------------------------------------------------ one time step
    def step(self, x: np.ndarray, h: np.ndarray, c: np.ndarray | None):
        """x (B, N_IN), h (B, H) → new h, new c, gates (i, f, o, g) or None."""
        p, H = self.p, self.H
        z = x @ p["Wx"] + h @ p["Wh"] + p["b"]
        if self.cell == "rnn":
            return np.tanh(z), None, None
        assert c is not None
        i, f, o = _sig(z[:, :H]), _sig(z[:, H : 2 * H]), _sig(z[:, 2 * H : 3 * H])
        g = np.tanh(z[:, 3 * H :])
        c_new: np.ndarray = f * c + i * g
        return o * np.tanh(c_new), c_new, (i, f, o, g)

    def mixture(self, out: np.ndarray, temperature: float = 1.0) -> Mixture:
        M = self.M
        tau = max(temperature, 1e-3)
        pen = _softmax(out[..., 6 * M :] / max(tau, 1.0))  # a cool temperature must not suppress pen lifts
        return Mixture(
            pi=_softmax(out[..., :M] / tau),
            mx=out[..., M : 2 * M], my=out[..., 2 * M : 3 * M],
            sx=np.exp(out[..., 3 * M : 4 * M]) * np.sqrt(tau), sy=np.exp(out[..., 4 * M : 5 * M]) * np.sqrt(tau),
            rho=RHO_MAX * np.tanh(out[..., 5 * M : 6 * M]),
            lift=pen[..., 1], pen=pen,
        )  # fmt: skip

    # ------------------------------------------------------------------ forward
    def forward(self, x: np.ndarray, h0: np.ndarray | None = None, c0: np.ndarray | None = None) -> RnnTrace:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 2:
            x = x[None]
        B, T, _ = x.shape
        H = self.H
        h = np.zeros((B, H)) if h0 is None else np.asarray(h0, dtype=np.float64).reshape(B, H)
        c = None
        if self.cell == "lstm":
            c = np.zeros((B, H)) if c0 is None else np.asarray(c0, dtype=np.float64).reshape(B, H)
        hs, hp = np.empty((B, T, H)), np.empty((B, T, H))
        tr = RnnTrace(x=x, h=hs, h_prev=hp)
        if self.cell == "lstm":
            tr.c, tr.c_prev = np.empty((B, T, H)), np.empty((B, T, H))
            tr.gates = {k: np.empty((B, T, H)) for k in "ifog"}
        for t in range(T):
            hp[:, t] = h
            if tr.c_prev is not None:
                tr.c_prev[:, t] = c
            h, c, gates = self.step(x[:, t], h, c)
            hs[:, t] = h
            if gates is not None and tr.c is not None:
                tr.c[:, t] = c
                for k, gv in zip("ifog", gates, strict=True):
                    tr.gates[k][:, t] = gv
        tr.out = hs @ self.p["Wy"] + self.p["by"]
        tr.mix = self.mixture(tr.out)
        return tr

    # ------------------------------------------------------------------ loss
    def _loss(self, tr: RnnTrace, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Fills the losses into the trace, returns dL/dout (B, T, 6M+2)."""
        mx = tr.mix
        assert mx is not None and tr.out is not None
        M = self.M
        dx, dy, lift = y[..., 0:1], y[..., 1:2], y[..., 2].astype(int)
        zx, zy = (dx - mx.mx) / mx.sx, (dy - mx.my) / mx.sy
        q = 1.0 - mx.rho**2
        Z = zx * zx + zy * zy - 2.0 * mx.rho * zx * zy
        log_n = -LOG2PI - np.log(mx.sx) - np.log(mx.sy) - 0.5 * np.log(q) - Z / (2.0 * q)
        a = np.log(mx.pi) + log_n
        amax = a.max(-1, keepdims=True)
        lse = amax[..., 0] + np.log(np.exp(a - amax).sum(-1))
        gamma = np.exp(a - lse[..., None])  # responsibility of each component for the actual move
        p_lift = np.take_along_axis(mx.pen, lift[..., None], -1)[..., 0]
        count = max(float(mask.sum()), 1.0)
        pw = mask * np.where(lift == 1, self.lift_weight, 1.0)
        tr.loss_xy = -lse * pw
        tr.loss_pen = -np.log(np.clip(p_lift, 1e-12, None)) * pw
        tr.loss_pos = tr.loss_xy + tr.loss_pen
        tr.loss = float(tr.loss_pos.sum() / count)

        w = (pw / count)[..., None]
        dout = np.empty_like(tr.out)
        dout[..., :M] = (mx.pi - gamma) * w
        g = gamma * w  # dL/dlogN_k = -gamma_k
        dout[..., M : 2 * M] = -g * (zx - mx.rho * zy) / (mx.sx * q)
        dout[..., 2 * M : 3 * M] = -g * (zy - mx.rho * zx) / (mx.sy * q)
        dout[..., 3 * M : 4 * M] = -g * (zx * (zx - mx.rho * zy) / q - 1.0)
        dout[..., 4 * M : 5 * M] = -g * (zy * (zy - mx.rho * zx) / q - 1.0)
        dlog_drho = (mx.rho + zx * zy - mx.rho * Z / q) / q
        dout[..., 5 * M : 6 * M] = -g * dlog_drho * RHO_MAX * (1.0 - (mx.rho / RHO_MAX) ** 2)
        dpen = mx.pen.copy()
        np.put_along_axis(dpen, lift[..., None], np.take_along_axis(dpen, lift[..., None], -1) - 1.0, -1)
        dout[..., 6 * M :] = dpen * w
        return dout

    # ------------------------------------------------------------------ backward through time
    def _bptt(self, tr: RnnTrace, dout: np.ndarray, want_grads: bool = True):
        """Returns (grads | None, dL/dh_t for every t)."""
        p, H = self.p, self.H
        B, T, _ = tr.x.shape
        dh_out = dout @ p["Wy"].T
        g_h = np.empty((B, T, H))
        dz_all = np.empty((B, T, p["Wh"].shape[1]))
        dh_next = np.zeros((B, H))
        dc_next = np.zeros((B, H))
        for t in reversed(range(T)):
            dh = dh_out[:, t] + dh_next
            g_h[:, t] = dh
            if self.cell == "rnn":
                dz = dh * (1.0 - tr.h[:, t] ** 2)
            else:
                assert tr.c is not None and tr.c_prev is not None
                i, f, o, g = (tr.gates[k][:, t] for k in "ifog")
                tc = np.tanh(tr.c[:, t])
                dc = dc_next + dh * o * (1.0 - tc**2)
                dz = np.concatenate(
                    [dc * g * i * (1 - i), dc * tr.c_prev[:, t] * f * (1 - f), dh * tc * o * (1 - o), dc * i * (1 - g * g)],
                    axis=-1,
                )
                dc_next = dc * f
            dz_all[:, t] = dz
            dh_next = dz @ p["Wh"].T
        if not want_grads:
            return None, g_h
        flat = lambda a: a.reshape(-1, a.shape[-1])  # noqa: E731
        grads = {
            "Wx": flat(tr.x).T @ flat(dz_all),
            "Wh": flat(tr.h_prev).T @ flat(dz_all),
            "b": flat(dz_all).sum(0),
            "Wy": flat(tr.h).T @ flat(dout),
            "by": flat(dout).sum(0),
        }
        return grads, g_h

    def backward(self, x, y, mask=None, h0=None, c0=None) -> RnnTrace:
        """y (B, T, 3): next move [dx, dy, lifted]; mask (B, T): 1 = real step, 0 = padding."""
        tr = self.forward(x, h0, c0)
        y = np.asarray(y, dtype=np.float64).reshape(*tr.x.shape[:2], 3)
        mask = np.ones(tr.x.shape[:2]) if mask is None else np.asarray(mask, dtype=np.float64).reshape(tr.x.shape[:2])
        dout = self._loss(tr, y, mask)
        tr.grads, tr.g_h = self._bptt(tr, dout)
        assert tr.grads is not None
        tr.grad_norm = float(np.sqrt(sum((g * g).sum() for g in tr.grads.values())))
        return tr

    def memory_reach(self, tr: RnnTrace, y: np.ndarray, t_last: int, row: int = 0) -> np.ndarray:
        """‖∂ loss(t_last) / ∂h_t‖ for t ≤ t_last: how far back one prediction's error reaches."""
        mask = np.zeros(tr.x.shape[:2])
        mask[row, t_last] = 1.0
        dout = self._loss(
            RnnTrace(x=tr.x, h=tr.h, h_prev=tr.h_prev, c=tr.c, c_prev=tr.c_prev, gates=tr.gates, out=tr.out, mix=tr.mix),
            np.asarray(y, dtype=np.float64).reshape(*tr.x.shape[:2], 3),
            mask,
        )
        _, g_h = self._bptt(tr, dout, want_grads=False)
        return np.linalg.norm(g_h[row, : t_last + 1], axis=-1)

    # ------------------------------------------------------------------ update (Adam + clipping)
    def adam_step(self, grads: dict[str, np.ndarray], lr: float, clip: float = 1.0, b1=0.9, b2=0.999) -> None:
        norm = float(np.sqrt(sum((g * g).sum() for g in grads.values())))
        scale = min(1.0, clip / (norm + 1e-12))  # gradient clipping against "exploding gradients"
        self.t += 1
        for k, gk in grads.items():
            gk = gk * scale
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk * gk
            mh = self.m[k] / (1 - b1**self.t)
            vh = self.v[k] / (1 - b2**self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)

    def train_batch(self, x, y, mask, lr: float) -> RnnTrace:
        tr = self.backward(x, y, mask)
        assert tr.grads is not None
        self.adam_step(tr.grads, lr)
        return tr

    # ------------------------------------------------------------------ drawing
    def sample_move(self, mix: Mixture, rng: np.random.Generator) -> tuple[np.ndarray, int, int]:
        """One move from a single-step mixture → (dx, dy) in UNITs, lifted (0/1), chosen component."""
        # First the pen: up or down? Then the move, from the bumps of the cloud that fit that choice:
        # with the pen down only the "next step" bumps (about one unit away), with the pen up the
        # "jump" bumps that lie further away. (If no bump fits, all of them are allowed.)
        lifted = int(rng.random() < mix.lift)
        far = np.hypot(mix.mx, mix.my) > JUMP
        fits = far if lifted else ~far
        w = mix.pi * fits if fits.any() else mix.pi
        k = int(rng.choice(self.M, p=w / w.sum()))
        sx, sy, r = mix.sx[k], mix.sy[k], mix.rho[k]
        cov = np.array([[sx * sx, r * sx * sy], [r * sx * sy, sy * sy]])
        d = rng.multivariate_normal([mix.mx[k], mix.my[k]], cov)
        return d, lifted, k

    def draw(
        self,
        steps: int,
        rng: np.random.Generator,
        temperature: float = 1.0,
        prime: tuple[np.ndarray, np.ndarray] | None = None,
        start: tuple[float, float] = (0.5, 0.5),
        until_lift: bool = False,
        margin: float = 0.02,
    ) -> dict:
        """Let the network draw. `prime` = (positions (N, 2), lifted (N,)) of a drawing it first listens to.

        Returns the listening trace and, per generated step: position, lifted flag, the
        distribution it was sampled from, the chosen component and the hidden state.
        """
        H = self.H
        h, c = np.zeros((1, H)), (np.zeros((1, H)) if self.cell == "lstm" else None)
        if prime is not None and len(prime[0]):
            pos, up = np.asarray(prime[0], dtype=np.float64), np.asarray(prime[1], dtype=np.float64)
        else:
            pos, up = np.array([start], dtype=np.float64), np.ones(1)
        d = np.diff(pos, axis=0, prepend=pos[:1]) / UNIT
        heard = self.forward(features(d, up, pos)[None])
        h = heard.h[:, -1]
        if heard.c is not None:
            c = heard.c[:, -1]
        cur = pos[-1].copy()
        out: dict[str, Any] = {"pos": [], "lifted": [], "comp": [], "h": [], "mix": [], "gates": []}
        mix = self.mixture(heard.out[0, -1], temperature)  # type: ignore[index]
        drawn = 0
        for _ in range(steps):
            # the arm cannot reach beyond the paper: re-sample moves that would leave it,
            # and if the pen keeps pushing against the edge, lift it.
            mv, lifted, k = self.sample_move(mix, rng)
            nxt = cur + mv * UNIT
            for _attempt in range(16):
                if np.all((nxt >= margin) & (nxt <= 1 - margin)):
                    break
                mv, lifted, k = self.sample_move(mix, rng)
                nxt = cur + mv * UNIT
            else:  # stuck at the edge: lift the pen and take the network's own longest jump that stays on paper
                lifted = 1
                dest = cur + np.stack([mix.mx, mix.my], axis=1) * UNIT
                ok = np.all((dest >= margin) & (dest <= 1 - margin), axis=1)
                if ok.any():
                    k = int(np.argmax(np.where(ok, np.hypot(mix.mx, mix.my), -1.0)))
                    nxt = dest[k]
                else:
                    nxt = np.clip(nxt, margin, 1 - margin)
            if np.hypot(*(nxt - cur)) > JUMP * UNIT:  # a pen on paper moves one unit per step; a long move is a jump
                lifted = 1
            if until_lift and lifted and drawn >= 30:  # answer with a gesture, not a dot
                break
            out["mix"].append(mix)
            mv = (nxt - cur) / UNIT
            cur = nxt
            drawn += 1 - lifted
            h, c, gates = self.step(features(mv, np.array(lifted), cur)[None], h, c)
            out["pos"].append(cur.copy())
            out["lifted"].append(lifted)
            out["comp"].append(k)
            out["h"].append(h[0].copy())
            if gates is not None:
                out["gates"].append(np.stack([gv[0] for gv in gates[:3]]))
            mix = self.mixture((h @ self.p["Wy"] + self.p["by"])[0], temperature)
        out["next_mix"] = mix
        out["heard"] = heard
        return out
