"""Drawing archives for the RNN mode: synthetic "artists" and the user's own drawings.

A drawing is a list of strokes, each stroke a list of [x, y] points on a square paper
(0..1, y pointing down). For the network every stroke is re-sampled to points exactly one
UNIT apart, and the drawing becomes one long sequence of points with a flag that says
whether the pen was lifted to get there:

    positions (N, 2)   lifted (N,)   – lifted[0] = 1, and 1 at the start of every stroke

The synthetic archives are generated deterministically, so they need no download and look
the same every time. Each one has a distinct "hand" (loops, hatching, spirals, waves).
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

from .datasets import DATA_DIR
from .rnn import UNIT, features

MINE_FILE = DATA_DIR / "drawings" / "mine.json"
_lock = threading.Lock()

Stroke = np.ndarray  # (n, 2)
Drawing = list[Stroke]


# ---------------------------------------------------------------- synthetic hands
def _rot(pts: np.ndarray, ang: float, centre: np.ndarray) -> np.ndarray:
    c, s = np.cos(ang), np.sin(ang)
    return (pts - centre) @ np.array([[c, s], [-s, c]]) + centre


def _wobble(rng: np.random.Generator, n: int, amount: float) -> np.ndarray:
    """Smooth random tremor of the hand (low-frequency noise), shape (n, 2)."""
    k = max(2, n // 60)
    knots = rng.normal(0, amount, (k + 1, 2))
    t = np.linspace(0, k, n)
    return np.stack([np.interp(t, np.arange(k + 1), knots[:, j]) for j in range(2)], axis=1)


def _loops(rng: np.random.Generator) -> Drawing:
    """Cursive, calligraphic loops travelling across the paper."""
    strokes = []
    for _ in range(int(rng.integers(2, 4))):
        n = 900
        t = np.linspace(0, 1, n)
        x0, x1 = rng.uniform(0.08, 0.22), rng.uniform(0.72, 0.92)
        y0 = rng.uniform(0.18, 0.82)
        loops = rng.uniform(5, 9)
        r = rng.uniform(0.035, 0.06) * (1 + 0.35 * np.sin(2 * np.pi * rng.uniform(0.5, 1.5) * t + rng.uniform(0, 6)))
        ang = 2 * np.pi * loops * t
        squash = rng.uniform(0.9, 1.6)
        pts = np.stack([x0 + (x1 - x0) * t - r * np.sin(ang), y0 - squash * r * np.cos(ang) + r[0] * squash], axis=1)
        pts = _rot(pts, rng.uniform(-0.25, 0.25), pts.mean(0)) + _wobble(rng, n, 0.006)
        strokes.append(pts)
    return strokes


def _hatching(rng: np.random.Generator) -> Drawing:
    """Clusters of short, parallel, slightly curved strokes."""
    strokes = []
    for _ in range(int(rng.integers(3, 6))):
        centre = rng.uniform(0.2, 0.8, 2)
        ang = rng.uniform(0, np.pi)
        length = rng.uniform(0.08, 0.18)
        gap = rng.uniform(0.014, 0.024)
        bend = rng.uniform(-0.25, 0.25)
        k = int(rng.integers(5, 11))
        d = np.array([np.cos(ang), np.sin(ang)])
        nrm = np.array([-d[1], d[0]])
        for j in range(k):
            s = np.linspace(-0.5, 0.5, 60)
            ln = length * rng.uniform(0.8, 1.15)
            off = (j - k / 2) * gap
            pts = centre + np.outer(s * ln, d) + np.outer(off + bend * ln * (s**2 - 0.25), nrm)
            strokes.append(pts + _wobble(rng, len(s), 0.002))
    return strokes


def _spirals(rng: np.random.Generator) -> Drawing:
    """Spirals winding outwards, each in one continuous movement."""
    strokes = []
    for _ in range(int(rng.integers(1, 4))):
        turns = rng.uniform(2.5, 4.0)
        radius = rng.uniform(0.08, 0.17)
        centre = rng.uniform(0.25, 0.75, 2)
        n = 800
        th = np.linspace(0, 2 * np.pi * turns, n)
        r0 = 0.018  # even the tightest turn is wide enough for a pen step
        r = r0 + (radius - r0) * th / th[-1]
        sgn = rng.choice([-1, 1])
        pts = centre + np.stack([r * np.cos(sgn * th), r * np.sin(sgn * th) * rng.uniform(0.75, 1.0)], axis=1)
        strokes.append(_rot(pts, rng.uniform(0, np.pi), centre) + _wobble(rng, n, 0.004))
    return strokes


def _waves(rng: np.random.Generator) -> Drawing:
    """Bundles of parallel flowing lines – every line repeats the shape of the one before."""
    strokes = []
    for _ in range(int(rng.integers(1, 3))):
        k = int(rng.integers(3, 7))
        x0, x1 = rng.uniform(0.06, 0.25), rng.uniform(0.7, 0.94)
        y0 = rng.uniform(0.15, 0.6)
        gap = rng.uniform(0.025, 0.045)
        f1, f2 = rng.uniform(0.8, 2.2), rng.uniform(2.5, 4.5)
        p1, p2 = rng.uniform(0, 6, 2)
        a1, a2 = rng.uniform(0.04, 0.09), rng.uniform(0.0, 0.025)
        for j in range(k):
            t = np.linspace(0, 1, 500)
            y = y0 + j * gap + a1 * np.sin(2 * np.pi * f1 * t + p1) + a2 * np.sin(2 * np.pi * f2 * t + p2)
            pts = np.stack([x0 + (x1 - x0) * t, y], axis=1)
            strokes.append(pts + _wobble(rng, len(t), 0.003))
    return strokes


STYLES: dict[str, dict[str, Any]] = {
    "loops": {"name": "Loops", "fn": _loops, "seed": 11,
              "about": "cursive, calligraphic loops travelling across the paper"},
    "hatching": {"name": "Hatching", "fn": _hatching, "seed": 22,
                 "about": "clusters of short parallel strokes – many pen lifts, a steady rhythm"},
    "spirals": {"name": "Spirals", "fn": _spirals, "seed": 33,
                "about": "spirals winding outwards in one continuous movement – the hardest hand: the network has to remember where the centre is"},
    "waves": {"name": "Waves", "fn": _waves, "seed": 44,
              "about": "bundles of parallel flowing lines – each line echoes the one before"},
}  # fmt: skip
N_SYNTH = 60


def _fit(drawing: Drawing, margin: float = 0.04) -> Drawing:
    """Keep everything on the paper."""
    allp = np.concatenate(drawing)
    lo, hi = allp.min(0), allp.max(0)
    span = float(max(hi[0] - lo[0], hi[1] - lo[1]))
    if lo.min() >= margin and hi.max() <= 1 - margin:
        return drawing
    s = min(1.0, (1 - 2 * margin) / max(span, 1e-9))
    centre = (lo + hi) / 2
    return [np.clip((st - centre) * s + 0.5, margin, 1 - margin) for st in drawing]


_synth_cache: dict[str, list[Drawing]] = {}


def synthetic(style: str) -> list[Drawing]:
    if style not in _synth_cache:
        info = STYLES[style]
        rng = np.random.default_rng(info["seed"])
        _synth_cache[style] = [_fit(info["fn"](rng)) for _ in range(N_SYNTH)]
    return _synth_cache[style]


# ---------------------------------------------------------------- the user's own archive
def _read_raw() -> list[dict[str, Any]]:
    """The stored archive; a missing or unreadable file counts as an empty archive."""
    try:
        raw = json.loads(MINE_FILE.read_text())
    except (OSError, ValueError):
        return []
    return [d for d in raw if isinstance(d, dict) and isinstance(d.get("strokes"), list)] if isinstance(raw, list) else []


def _as_drawings(raw: list[dict[str, Any]]) -> list[Drawing]:
    return [[np.asarray(s, dtype=np.float64).reshape(-1, 2) for s in d["strokes"]] for d in raw]


def load_mine() -> list[Drawing]:
    with _lock:
        return _as_drawings(_read_raw())


def _save_mine(drawings: list[Drawing]) -> None:
    MINE_FILE.parent.mkdir(parents=True, exist_ok=True)
    data = [{"strokes": [np.round(s, 4).tolist() for s in d]} for d in drawings]
    tmp = MINE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(MINE_FILE)


def parse_strokes(raw: Any, max_strokes: int = 400, max_points: int = 20000) -> Drawing:
    """Validate strokes coming from the browser."""
    if not isinstance(raw, list):
        raise ValueError("strokes must be a list")
    out, total = [], 0
    for s in raw[:max_strokes]:
        a = np.asarray(s, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != 2 or not len(a) or not np.all(np.isfinite(a)):
            raise ValueError("every stroke must be a list of [x, y] points")
        total += len(a)
        if total > max_points:
            raise ValueError("drawing too large")
        out.append(np.clip(a, 0.0, 1.0))
    return out


def add_mine(drawing: Drawing) -> int:
    if not drawing:
        raise ValueError("empty drawing")
    with _lock:
        mine = _as_drawings(_read_raw()) + [drawing]
        _save_mine(mine)
        return len(mine)


def delete_mine(index: int) -> int:
    with _lock:
        cur = _as_drawings(_read_raw())
        if 0 <= index < len(cur):
            cur.pop(index)
            _save_mine(cur)
        return len(cur)


def archive(key: str) -> list[Drawing]:
    if key == "mine":
        return load_mine()
    if key in STYLES:
        return synthetic(key)
    raise KeyError(key)


# ---------------------------------------------------------------- drawing → sequence
def resample(stroke: np.ndarray, step: float = UNIT) -> np.ndarray:
    """Points exactly `step` apart along the stroke (the last point is kept)."""
    if len(stroke) < 2:
        return stroke[:1]
    seg = np.linalg.norm(np.diff(stroke, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total < step * 0.5:
        return stroke[:1]
    s = np.arange(0.0, total, step)
    if total - s[-1] > step * 0.4:
        s = np.append(s, total)
    return np.stack([np.interp(s, cum, stroke[:, 0]), np.interp(s, cum, stroke[:, 1])], axis=1)


def to_sequence(drawing: Drawing) -> tuple[np.ndarray, np.ndarray]:
    """→ positions (N, 2), lifted (N,) (1 = the pen was lifted to get to this point)."""
    pos, up = [], []
    for s in drawing:
        r = resample(np.asarray(s, dtype=np.float64))
        if not len(r):
            continue
        pos.append(r)
        u = np.zeros(len(r))
        u[0] = 1
        up.append(u)
    if not pos:
        return np.zeros((0, 2)), np.zeros(0)
    return np.concatenate(pos), np.concatenate(up)


def to_strokes(pos: np.ndarray, up: np.ndarray) -> list[list[list[float]]]:
    strokes: list[list[list[float]]] = []
    for p, u in zip(pos, up, strict=True):
        if u or not strokes:
            strokes.append([])
        strokes[-1].append([round(float(p[0]), 4), round(float(p[1]), 4)])
    return strokes


def io_pairs(pos: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inputs X (N-1, 5) for points 0..N-2 and targets Y (N-1, 3) = the move to the following point."""
    d = np.diff(pos, axis=0, prepend=pos[:1]) / UNIT
    x = features(d, up, pos)
    y = np.concatenate([d, up[:, None]], axis=1)
    return x[:-1], y[1:]


@dataclass
class Sequence:
    source: str  # archive key
    index: int  # drawing number in that archive
    pos: np.ndarray
    up: np.ndarray
    x: np.ndarray
    y: np.ndarray


def sequences(keys: list[str]) -> list[Sequence]:
    out = []
    for key in keys:
        for i, d in enumerate(archive(key)):
            pos, up = to_sequence(d)
            if len(pos) < 3:
                continue
            x, y = io_pairs(pos, up)
            out.append(Sequence(key, i, pos, up, x, y))
    return out


def batch(seqs: list[Sequence], n: int, T: int, rng: np.random.Generator):
    """n random windows of length T → X (n, T, 5), Y (n, T, 3), mask (n, T), [(seq, start)]."""
    lens = np.array([len(s.x) for s in seqs], dtype=np.float64)
    pick = rng.choice(len(seqs), size=n, p=lens / lens.sum())
    X, Y, mask = np.zeros((n, T, 5)), np.zeros((n, T, 3)), np.zeros((n, T))
    where = []
    for b, i in enumerate(pick):
        s = seqs[i]
        a = int(rng.integers(0, max(1, len(s.x) - T + 1)))
        m = min(T, len(s.x) - a)
        X[b, :m], Y[b, :m], mask[b, :m] = s.x[a : a + m], s.y[a : a + m], 1
        where.append((int(i), a))
    return X, Y, mask, where


def thumbnail(drawing: Drawing, max_points: int = 160) -> list[list[list[float]]]:
    """Light version of a drawing for previews."""
    total = sum(len(s) for s in drawing)
    k = max(1, int(np.ceil(total / max_points)))
    out = []
    for s in drawing:
        s = np.asarray(s)
        t = s[::k]
        if len(s) > 1 and not np.array_equal(t[-1], s[-1]):
            t = np.vstack([t, s[-1:]])
        out.append(np.round(t, 3).tolist())
    return out
