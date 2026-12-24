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
        "qumran-scroll": _qumran_scroll,
        "qumran_scroll": _qumran_scroll,
        "dead-sea-parchment": _qumran_scroll,
        "bronze": _bronze,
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
    """Cyperus papyrus: horizontal recto bundles, faint vertical verso, pith speckles, splits."""
    rng = np.random.default_rng(seed)
    pith = fbm(h, w, seed, octaves=4, scale=16)
    stain = fbm(h, w, seed + 3, octaves=4, scale=70)
    moisture = fbm(h, w, seed + 8, octaves=3, scale=110)
    # Strong horizontal recto strips.
    strip_h = max(6, h // 18)
    recto = np.zeros((h, w), dtype=np.float32)
    for y in range(0, h, strip_h):
        wobble = int(2 * np.sin(y / 17.0 + seed))
        y0 = min(h - 1, max(0, y + wobble))
        recto[y0 : min(h, y0 + max(2, strip_h - 2)), :] = 0.55 + 0.45 * pith[y0 : min(h, y0 + max(2, strip_h - 2)), :]
        if y0 + strip_h - 1 < h:
            recto[y0 + strip_h - 1, :] = 0.15
    # Subtle vertical verso fibres.
    verso = 0.5 + 0.5 * np.sin(np.linspace(0, w / 3.4, w, dtype=np.float32) + 2.0 * pith[0])
    verso = np.broadcast_to(verso, (h, w))
    splits = cracks(h, w, seed + 12, count=5)
    height = 0.22 * pith + 0.28 * recto + 0.08 * verso - 0.05 * splits
    albedo = _rgb(h, w, (0.76, 0.64, 0.38))
    albedo[..., 0] *= 0.86 + 0.18 * recto
    albedo[..., 1] *= 0.84 + 0.14 * pith
    albedo[..., 2] *= 0.80 + 0.10 * verso
    albedo *= (0.90 + 0.12 * stain)[..., None]
    albedo *= (0.94 + 0.08 * moisture)[..., None]
    # Dark vascular pith speckles.
    speck = rng.random((h, w)) > 0.982
    albedo[speck] *= 0.55
    # Frayed left and right edges.
    edge = np.clip((np.minimum(np.arange(w), w - 1 - np.arange(w)) / max(8, w // 28)), 0, 1)
    albedo *= (0.72 + 0.28 * edge)[None, :, None]
    height *= 0.85 + 0.15 * edge[None, :]
    return Surface("papyrus", np.clip(albedo, 0, 1), height.astype(np.float32), 0.68 + 0.22 * pith, "paper")


def _follicle_field(h: int, w: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    field = np.zeros((h, w), dtype=np.float32)
    clusters = max(18, (h * w) // 1800)
    for _ in range(clusters):
        cy = int(rng.integers(0, h))
        cx = int(rng.integers(0, w))
        n = int(rng.integers(4, 11))
        for _k in range(n):
            y = int(np.clip(cy + rng.integers(-3, 4), 0, h - 1))
            x = int(np.clip(cx + rng.integers(-3, 4), 0, w - 1))
            field[y, x] = 1.0
    return gaussian_filter(field, sigma=0.45)


def _stain_rings(h: int, w: int, seed: int, count: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    rings = np.zeros((h, w), dtype=np.float32)
    for _ in range(count):
        cy = rng.uniform(0.1 * h, 0.9 * h)
        cx = rng.uniform(0.1 * w, 0.9 * w)
        radius = rng.uniform(0.08, 0.22) * min(h, w)
        dist = np.hypot(yy - cy, xx - cx)
        ring = np.exp(-0.5 * ((dist - radius) / max(2.0, radius * 0.08)) ** 2)
        rings = np.maximum(rings, ring.astype(np.float32))
    return rings


def _torn_edges(h: int, w: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    jag = fbm(h, w, seed, octaves=4, scale=18)
    margin = 0.045 + 0.04 * jag
    dist = np.minimum.reduce(
        [
            yy / max(h - 1, 1),
            1.0 - yy / max(h - 1, 1),
            xx / max(w - 1, 1),
            1.0 - xx / max(w - 1, 1),
        ]
    )
    torn = np.clip((margin - dist) / 0.04, 0, 1)
    # Occasional deeper bites.
    bite = rng.random()
    if bite > 0.2:
        torn = np.maximum(torn, np.clip((0.08 - dist) * (jag > 0.72), 0, 1))
    return torn.astype(np.float32)


def _parchment_body(w: int, h: int, seed: int, name: str, aged: bool) -> Surface:
    mottling = fbm(h, w, seed, octaves=5, scale=48)
    foxing = fbm(h, w, seed + 4, octaves=4, scale=22)
    follicles = _follicle_field(h, w, seed + 2)
    rings = _stain_rings(h, w, seed + 6, count=5 if aged else 3)
    crease = cracks(h, w, seed + 9, count=4 if aged else 2)
    seam = np.zeros((h, w), dtype=np.float32)
    seam_x = w // 2
    seam[:, max(0, seam_x - 1) : min(w, seam_x + 2)] = 1.0
    stitch = np.zeros((h, w), dtype=np.float32)
    for y in range(8, h - 8, 11):
        stitch[y : y + 2, max(0, seam_x - 3) : min(w, seam_x + 4)] = 1.0
    holes = np.zeros((h, w), dtype=np.float32)
    rng = np.random.default_rng(seed + 15)
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(5 if aged else 2):
        cy = int(rng.integers(h // 8, 7 * h // 8))
        cx = int(rng.integers(w // 8, 7 * w // 8))
        rad = float(rng.uniform(2.2, 5.5))
        holes = np.maximum(holes, np.clip(1.0 - np.hypot(yy - cy, xx - cx) / rad, 0, 1))
    torn = _torn_edges(h, w, seed + 18) if aged else np.zeros((h, w), dtype=np.float32)
    height = (
        0.16 * mottling
        + 0.05 * follicles
        - 0.07 * crease
        - 0.04 * seam
        + 0.03 * stitch
        - 0.18 * holes
        - 0.10 * torn
    )
    base = (0.74, 0.60, 0.40) if aged else (0.80, 0.72, 0.55)
    albedo = _rgb(h, w, base)
    albedo *= (0.86 + 0.16 * mottling)[..., None]
    albedo[..., 0] *= 0.94 + 0.08 * foxing
    albedo[..., 1] *= 0.90 + 0.06 * foxing
    # Foxing spots and water-tide rings.
    fox = np.clip((foxing - 0.62) * 2.4, 0, 1)
    albedo[..., 0] *= 1.0 - 0.10 * fox
    albedo[..., 1] *= 1.0 - 0.16 * fox
    albedo[..., 2] *= 1.0 - 0.22 * fox
    albedo *= (1.0 - 0.18 * rings)[..., None]
    albedo[follicles > 0.35] *= 0.62
    albedo *= (1.0 - 0.12 * crease)[..., None]
    albedo *= (1.0 - 0.10 * seam)[..., None]
    # Worm holes with darkened oxidized rims.
    rim = np.clip(holes * 1.6, 0, 1) * (1.0 - holes)
    albedo *= (1.0 - 0.55 * holes)[..., None]
    albedo[..., 0] *= 1.0 - 0.25 * rim
    albedo[..., 1] *= 1.0 - 0.35 * rim
    albedo *= (1.0 - 0.45 * torn)[..., None]
    return Surface(name, np.clip(albedo, 0, 1), height.astype(np.float32), 0.62 + 0.22 * mottling, "paper")


def _parchment(w: int, h: int, seed: int) -> Surface:
    return _parchment_body(w, h, seed, "parchment", aged=True)


def _qumran_scroll(w: int, h: int, seed: int) -> Surface:
    surf = _parchment_body(w, h, seed, "qumran-scroll", aged=True)
    # Faint dry-point sirtut: horizontal ruling and a right-hand column guide.
    spacing = max(16, h // 14)
    for y in range(spacing, h - 8, spacing):
        surf.albedo[y : y + 1, :, :] *= 0.93
        surf.height[y : y + 1, :] -= 0.012
    guide = max(10, w // 12)
    surf.albedo[:, w - guide : w - guide + 1, :] *= 0.94
    surf.height[:, w - guide : w - guide + 1] -= 0.01
    # Warm ochre-tan cave staining.
    surf.albedo[..., 0] = np.clip(surf.albedo[..., 0] * 1.04, 0, 1)
    surf.albedo[..., 2] = np.clip(surf.albedo[..., 2] * 0.92, 0, 1)
    return surf


def _bronze(w: int, h: int, seed: int) -> Surface:
    grain = fbm(h, w, seed, octaves=5, scale=28)
    patina = fbm(h, w, seed + 3, octaves=4, scale=40)
    height = 0.18 * grain + 0.06 * patina
    albedo = _rgb(h, w, (0.42, 0.34, 0.18))
    albedo[..., 0] *= 0.88 + 0.16 * grain
    albedo[..., 1] *= 0.86 + 0.18 * patina
    albedo[..., 2] *= 0.70 + 0.12 * grain
    # Verdigris bloom.
    bloom = np.clip((patina - 0.58) * 2.0, 0, 1)
    albedo[..., 1] = np.clip(albedo[..., 1] + 0.18 * bloom, 0, 1)
    albedo[..., 2] = np.clip(albedo[..., 2] + 0.08 * bloom, 0, 1)
    return Surface("bronze", np.clip(albedo, 0, 1), height.astype(np.float32), 0.38 + 0.2 * grain, "metal")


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
