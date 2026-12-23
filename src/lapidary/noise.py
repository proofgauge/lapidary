"""Deterministic procedural noise used for stone, clay, and paper."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, zoom


def _grid(rng: np.random.Generator, h: int, w: int, scale: float) -> np.ndarray:
    gh = max(2, int(np.ceil(h / scale)) + 2)
    gw = max(2, int(np.ceil(w / scale)) + 2)
    coarse = rng.random((gh, gw), dtype=np.float32)
    field = zoom(coarse, (h / gh, w / gw), order=3)
    return field[:h, :w].astype(np.float32)


def fbm(
    h: int,
    w: int,
    seed: int,
    octaves: int = 5,
    scale: float = 64.0,
    persistence: float = 0.5,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    total = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    s = scale
    for _ in range(octaves):
        total += amp * _grid(rng, h, w, max(s, 1.5))
        norm += amp
        amp *= persistence
        s *= 0.5
    total /= max(norm, 1e-6)
    total -= total.min()
    peak = float(total.max())
    if peak > 0:
        total /= peak
    return total


def cracks(h: int, w: int, seed: int, count: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    field = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(count):
        x0 = rng.uniform(0, w)
        y0 = rng.uniform(0, h)
        angle = rng.uniform(0, np.pi)
        length = rng.uniform(0.35, 0.95) * max(h, w)
        width = rng.uniform(0.35, 0.9)
        dx = np.cos(angle)
        dy = np.sin(angle)
        # Distance to a finite segment.
        px = xx - x0
        py = yy - y0
        t = np.clip(px * dx + py * dy, 0, length)
        dist = np.hypot(px - t * dx, py - t * dy)
        field = np.maximum(field, np.clip(1.0 - dist / width, 0, 1))
    return gaussian_filter(field, sigma=0.6)


def normalize(field: np.ndarray) -> np.ndarray:
    field = field.astype(np.float32)
    lo = float(field.min())
    hi = float(field.max())
    if hi - lo < 1e-8:
        return np.zeros_like(field)
    return (field - lo) / (hi - lo)
