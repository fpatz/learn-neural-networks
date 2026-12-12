"""Small helpers shared by the image and text APIs."""

from __future__ import annotations

from typing import Any

import numpy as np


def r(a: Any, digits: int = 5) -> Any:
    """numpy -> JSON friendly nested lists with limited precision."""
    return np.round(np.asarray(a, dtype=np.float64), digits).tolist()


def nr(a: Any, digits: int = 3) -> dict[str, Any]:
    """Compact encoding for big maps: values divided by max |value| plus the scale."""
    a = np.asarray(a, dtype=np.float64)
    s = float(np.abs(a).max()) if a.size else 0.0
    return {"s": s, "v": r(a / s if s > 0 else a, digits)}


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message, self.status = message, status


def as_int(cfg: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    try:
        return int(np.clip(int(cfg.get(key, default)), lo, hi))
    except (TypeError, ValueError) as exc:
        raise ApiError(f"'{key}' must be an integer") from exc


def as_float(cfg: dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    try:
        return float(np.clip(float(cfg.get(key, default)), lo, hi))
    except (TypeError, ValueError) as exc:
        raise ApiError(f"'{key}' must be a number") from exc


def as_int_list(values: Any, lo: int, hi: int, max_len: int) -> list[int]:
    try:
        return [int(np.clip(int(v), lo, hi)) for v in list(values)[:max_len]]
    except (TypeError, ValueError) as exc:
        raise ApiError("layer sizes must be integers") from exc
