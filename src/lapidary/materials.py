"""Procedural physical surfaces: stone, clay, papyrus, parchment, paper, wood."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from lapidary.noise import cracks, fbm, normalize


@dataclass
class Surface:
    name: str
    albedo: np.ndarray
    height: np.ndarray
    roughness: np.ndarray
    kind: str


def _rgb(h: int, w: int, color: tuple[float, float, float]) -> np.ndarray:
    albedo = np.zeros((h, w, 3), dtype=np.float32)
    albedo[..., 0] = color[0]
    albedo[..., 1] = color[1]
    albedo[..., 2] = color[2]
    return albedo


def make_surface(name: str, width: int, height: int, seed: int = 7) -> Surface:
    makers = {
        "sandstone": _sandstone,
        "limestone": _limestone,
        "marble": _marble,
        "granite": _granite,
        "clay": _clay,
        "minoan_clay": _minoan_clay,
        "terracotta": _terracotta,
        "papyrus": _papyrus,
        "parchment": _parchment,
        "notebook": _notebook,
        "wood": _wood,
        "steatite": _steatite,
        "granodiorite": _granodiorite,
        "basalt": _basalt,
    }
    if name not in makers:
        known = ", ".join(makers)
        raise KeyError(f"Unknown surface {name!r}. Known: {known}")
    return makers[name](width, height, seed)


def _sandstone(w: int, h: int, seed: int) -> Surface:
    grain = fbm(h, w, seed, octaves=6, scale=48)
    strata = fbm(h, w, seed + 1, octaves=3, scale=90)
    pits = fbm(h, w, seed + 2, octaves=4, scale=12)
    crack = cracks(h, w, seed + 3, count=3)
    height = 0.55 * grain + 0.25 * strata + 0.12 * pits - 0.015 * crack
    albedo = _rgb(h, w, (0.78, 0.64, 0.46))
    albedo[..., 0] *= 0.88 + 0.18 * grain
    albedo[..., 1] *= 0.86 + 0.16 * strata
    albedo[..., 2] *= 0.82 + 0.14 * pits
    albedo *= (1.0 - 0.04 * crack)[..., None]
    rough = 0.55 + 0.35 * grain
    return Surface("sandstone", np.clip(albedo, 0, 1), height.astype(np.float32), rough, "stone")


def _limestone(w: int, h: int, seed: int) -> Surface:
    grain = fbm(h, w, seed, octaves=5, scale=40)
    crack = cracks(h, w, seed + 4, count=3)
    height = 0.6 * grain - 0.06 * crack
    albedo = _rgb(h, w, (0.82, 0.78, 0.70))
    albedo *= (0.90 + 0.14 * grain)[..., None]
    albedo *= (1.0 - 0.08 * crack)[..., None]
    return Surface("limestone", np.clip(albedo, 0, 1), height.astype(np.float32), 0.5 + 0.3 * grain, "stone")


def _marble(w: int, h: int, seed: int) -> Surface:
    base = fbm(h, w, seed, octaves=4, scale=90)
    veins = fbm(h, w, seed + 9, octaves=3, scale=48)
    vein_mask = np.clip((veins - 0.68) * 3.2, 0, 1)
    height = 0.18 * base - 0.04 * vein_mask
    albedo = _rgb(h, w, (0.90, 0.89, 0.86))
    albedo[..., 0] -= 0.18 * vein_mask
    albedo[..., 1] -= 0.16 * vein_mask
    albedo[..., 2] -= 0.12 * vein_mask
    albedo *= (0.92 + 0.1 * base)[..., None]
    return Surface("marble", np.clip(albedo, 0, 1), height.astype(np.float32), 0.28 + 0.2 * base, "stone")


def _granite(w: int, h: int, seed: int) -> Surface:
    rng = np.random.default_rng(seed)
    speck = rng.random((h, w), dtype=np.float32)
    blotch = fbm(h, w, seed + 2, octaves=4, scale=22)
    height = 0.25 * blotch + 0.08 * speck
    albedo = _rgb(h, w, (0.34, 0.34, 0.35))
    albedo[..., 0] += 0.16 * speck + 0.08 * blotch
    albedo[..., 1] += 0.15 * speck + 0.07 * blotch
    albedo[..., 2] += 0.14 * speck + 0.06 * blotch
    # Occasional feldspar flecks.
    fleck = speck > 0.92
    albedo[fleck] = np.array([0.62, 0.58, 0.54], dtype=np.float32)
    return Surface("granite", np.clip(albedo, 0, 1), height.astype(np.float32), 0.45 + 0.2 * blotch, "stone")


def _clay_base(w: int, h: int, seed: int, color: tuple[float, float, float], name: str) -> Surface:
    body = fbm(h, w, seed, octaves=5, scale=36)
    finger = fbm(h, w, seed + 5, octaves=3, scale=80)
    grit = fbm(h, w, seed + 6, octaves=4, scale=8)
    height = 0.45 * body + 0.25 * finger + 0.08 * grit
    albedo = _rgb(h, w, color)
    albedo *= (0.84 + 0.22 * body)[..., None]
    albedo[..., 0] *= 0.95 + 0.08 * finger
    rough = 0.62 + 0.25 * grit
    return Surface(name, np.clip(albedo, 0, 1), height.astype(np.float32), rough, "clay")


def _clay(w: int, h: int, seed: int) -> Surface:
    return _clay_base(w, h, seed, (0.72, 0.48, 0.32), "clay")


def _minoan_clay(w: int, h: int, seed: int) -> Surface:
    return _clay_base(w, h, seed, (0.76, 0.54, 0.34), "minoan_clay")


def _terracotta(w: int, h: int, seed: int) -> Surface:
    surf = _clay_base(w, h, seed, (0.86, 0.54, 0.36), "terracotta")
    # Fired disc: warm body, gently darkened rim, darker surround outside the medallion.
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = h / 2.0, w / 2.0
    r = np.hypot((yy - cy) / (min(h, w) * 0.48), (xx - cx) / (min(h, w) * 0.48))
    edge = np.clip((r - 0.88) / 0.12, 0, 1)
    outside = np.clip((r - 1.02) / 0.08, 0, 1)
    surf.albedo *= (1.0 - 0.16 * edge)[..., None]
    surf.albedo = surf.albedo * (1.0 - outside)[..., None] + np.array([0.22, 0.14, 0.10], dtype=np.float32) * outside[
        ..., None
    ]
    surf.height -= 0.08 * edge + 0.22 * outside
    return surf


def _papyrus(w: int, h: int, seed: int) -> Surface:
    fiber = fbm(h, w, seed, octaves=4, scale=18)
    strips = 0.5 + 0.5 * np.sin(np.linspace(0, h / 7.5, h, dtype=np.float32))[:, None]
    stain = fbm(h, w, seed + 3, octaves=3, scale=90)
    height = 0.25 * fiber + 0.15 * strips
    albedo = _rgb(h, w, (0.78, 0.68, 0.42))
    albedo[..., 0] *= 0.9 + 0.12 * strips
    albedo[..., 1] *= 0.88 + 0.1 * fiber
    albedo *= (0.92 + 0.1 * stain)[..., None]
    # Horizontal reed joins.
    albedo *= (0.94 + 0.06 * strips)[..., None]
    return Surface("papyrus", np.clip(albedo, 0, 1), height.astype(np.float32), 0.7 + 0.2 * fiber, "paper")


def _parchment(w: int, h: int, seed: int) -> Surface:
    mottling = fbm(h, w, seed, octaves=5, scale=50)
    follicles = fbm(h, w, seed + 2, octaves=3, scale=10)
    height = 0.2 * mottling + 0.08 * follicles
    albedo = _rgb(h, w, (0.80, 0.72, 0.55))
    albedo *= (0.88 + 0.16 * mottling)[..., None]
    albedo[..., 2] *= 0.92 + 0.08 * follicles
    return Surface("parchment", np.clip(albedo, 0, 1), height.astype(np.float32), 0.66 + 0.2 * mottling, "paper")


def _notebook(w: int, h: int, seed: int) -> Surface:
    grain = fbm(h, w, seed, octaves=4, scale=14)
    albedo = _rgb(h, w, (0.93, 0.92, 0.88))
    albedo *= (0.96 + 0.05 * grain)[..., None]
    # Ruled lines and a red margin.
    spacing = max(18, h // 16)
    for y in range(spacing, h - 8, spacing):
        albedo[y : y + 1, :, 2] *= 0.72
        albedo[y : y + 1, :, 0] *= 0.86
        albedo[y : y + 1, :, 1] *= 0.90
    margin = max(24, w // 12)
    albedo[:, margin : margin + 2, 0] = 0.72
    albedo[:, margin : margin + 2, 1] = 0.28
    albedo[:, margin : margin + 2, 2] = 0.28
    height = 0.08 * grain
    return Surface("notebook", np.clip(albedo, 0, 1), height.astype(np.float32), 0.55 + 0.15 * grain, "paper")


def _wood(w: int, h: int, seed: int) -> Surface:
    grain = fbm(h, w, seed, octaves=5, scale=20)
    rings = 0.5 + 0.5 * np.sin(np.linspace(0, 28, w, dtype=np.float32) + 3 * grain[0])
    rings = np.broadcast_to(rings, (h, w))
    height = 0.3 * grain + 0.12 * rings
    albedo = _rgb(h, w, (0.42, 0.28, 0.16))
    albedo *= (0.8 + 0.28 * grain)[..., None]
    albedo[..., 0] *= 0.9 + 0.15 * rings
    return Surface("wood", np.clip(albedo, 0, 1), height.astype(np.float32), 0.5 + 0.2 * grain, "wood")


def _steatite(w: int, h: int, seed: int) -> Surface:
    grain = fbm(h, w, seed, octaves=4, scale=30)
    height = 0.3 * grain
    albedo = _rgb(h, w, (0.55, 0.56, 0.50))
    albedo *= (0.88 + 0.16 * grain)[..., None]
    return Surface("steatite", np.clip(albedo, 0, 1), height.astype(np.float32), 0.4 + 0.2 * grain, "stone")


def _granodiorite(w: int, h: int, seed: int) -> Surface:
    grain = fbm(h, w, seed, octaves=5, scale=34)
    speck = fbm(h, w, seed + 4, octaves=3, scale=11)
    crystal = fbm(h, w, seed + 7, octaves=2, scale=7)
    height = 0.22 * grain + 0.08 * speck
    albedo = _rgb(h, w, (0.46, 0.45, 0.43))
    albedo[..., 0] *= 0.90 + 0.16 * grain
    albedo[..., 1] *= 0.90 + 0.14 * speck
    albedo[..., 2] *= 0.88 + 0.12 * crystal
    # Sparse feldspar and hornblende crystals, kept small so carving stays legible.
    rng = np.random.default_rng(seed + 11)
    fleck = rng.random((h, w)) > 0.985
    albedo[fleck] = np.array([0.72, 0.66, 0.58], dtype=np.float32)
    dark = rng.random((h, w)) > 0.988
    albedo[dark] = np.array([0.22, 0.22, 0.23], dtype=np.float32)
    return Surface("granodiorite", np.clip(albedo, 0, 1), height.astype(np.float32), 0.46 + 0.18 * grain, "stone")


def _basalt(w: int, h: int, seed: int) -> Surface:
    grain = fbm(h, w, seed, octaves=4, scale=18)
    height = 0.22 * grain
    albedo = _rgb(h, w, (0.16, 0.16, 0.17))
    albedo *= (0.85 + 0.25 * grain)[..., None]
    return Surface("basalt", np.clip(albedo, 0, 1), height.astype(np.float32), 0.4 + 0.15 * grain, "stone")


def paper_fiber(surface: Surface) -> np.ndarray:
    return normalize(gaussian_filter(surface.height, sigma=0.8) + 0.35 * surface.roughness)
