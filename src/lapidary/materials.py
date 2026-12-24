"""Procedural physical surfaces: stone, clay, papyrus, parchment, paper, wood."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from lapidary.noise import cracks, fbm, normalize


@dataclass
class Surface:
    name: str
    albedo: np.ndarray
    height: np.ndarray
    roughness: np.ndarray
    kind: str


def _warped_fbm(
    h: int,
    w: int,
    seed: int,
    octaves: int = 5,
    scale: float = 32.0,
    warp: float = 12.0,
) -> np.ndarray:
    """fBm with domain warp so cubic zoom does not leave a clover lattice."""
    field = fbm(h, w, seed, octaves=octaves, scale=scale)
    dx = (fbm(h, w, seed + 17, octaves=3, scale=scale * 1.3) - 0.5) * warp
    dy = (fbm(h, w, seed + 29, octaves=3, scale=scale * 1.3) - 0.5) * warp
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sampled = map_coordinates(field, [yy + dy, xx + dx], order=1, mode="reflect")
    sampled -= sampled.min()
    peak = float(sampled.max())
    if peak > 0:
        sampled /= peak
    return sampled.astype(np.float32)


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
        "bone": _bone,
        "steatite": _steatite,
        "granodiorite": _granodiorite,
        "basalt": _basalt,
        "qumran-scroll": _qumran_scroll,
        "qumran-scroll-crop": _qumran_scroll_crop,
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
    """Organic Cyperus papyrus: overlapping recto strips and faint verso fibres."""
    rng = np.random.default_rng(seed)
    pith = _warped_fbm(h, w, seed, octaves=5, scale=14, warp=6)
    fibre = _warped_fbm(h, w, seed + 2, octaves=4, scale=5, warp=3)
    stain = _warped_fbm(h, w, seed + 3, octaves=4, scale=80, warp=10)
    moisture = _warped_fbm(h, w, seed + 8, octaves=3, scale=120, warp=12)
    pitch = max(18.0, h / 8.0)
    wander = (_warped_fbm(h, w, seed + 5, octaves=2, scale=56, warp=8) - 0.5) * (pitch * 0.18)
    yy = np.arange(h, dtype=np.float32)[:, None]
    coord = (yy + wander) / pitch
    strip = np.floor(coord)
    frac = coord - strip
    tone = np.sin(strip * 12.9898 + seed * 0.17) * 43758.5453
    tone = (tone - np.floor(tone)).astype(np.float32)
    pith_band = (0.5 + 0.5 * np.cos(frac * 2.0 * np.pi)).astype(np.float32)
    edge = np.minimum(frac, 1.0 - frac)
    seam = np.clip(1.0 - edge / 0.10, 0, 1).astype(np.float32)
    seam = gaussian_filter(seam, sigma=(1.2, 0.5))
    # Verso fibres run vertically and show through the recto pith.
    verso = gaussian_filter(_warped_fbm(h, w, seed + 11, octaves=4, scale=6, warp=3), sigma=(4.6, 0.4))
    height = gaussian_filter(0.006 * pith + 0.004 * seam + 0.003 * verso, sigma=3.4)
    albedo = _rgb(h, w, (0.80, 0.70, 0.46))
    albedo *= (0.84 + 0.22 * tone)[..., None]
    albedo *= (0.93 + 0.10 * pith_band)[..., None]
    albedo[..., 0] *= 0.96 + 0.06 * pith
    albedo *= (1.0 - 0.07 * seam)[..., None]
    albedo *= (0.93 + 0.11 * verso)[..., None]
    albedo *= (0.97 + 0.04 * fibre)[..., None]
    albedo *= (0.95 + 0.07 * stain)[..., None]
    albedo *= (0.97 + 0.04 * moisture)[..., None]
    speck = rng.random((h, w)) > 0.9975
    albedo[speck] *= 0.92
    edge_x = np.clip(np.minimum(np.arange(w), w - 1 - np.arange(w)) / max(10, w // 24), 0, 1)
    albedo *= (0.88 + 0.12 * edge_x)[None, :, None]
    return Surface("papyrus", np.clip(albedo, 0, 1), height.astype(np.float32), 0.64 + 0.16 * pith, "paper")


def _follicle_field(h: int, w: int, seed: int) -> np.ndarray:
    """Soft clustered pore field. No hard black dots."""
    pores = _warped_fbm(h, w, seed, octaves=4, scale=5.0, warp=3.0)
    clusters = _warped_fbm(h, w, seed + 1, octaves=2, scale=22.0, warp=6.0)
    field = np.clip((pores - 0.72) * 2.2, 0, 1) * np.clip((clusters - 0.55) * 1.6, 0, 1)
    return gaussian_filter(field.astype(np.float32), sigma=0.9)


def _soft_folds(h: int, w: int, seed: int) -> np.ndarray:
    """Gentle organic fold shading, not straight scratch lines."""
    horiz = _warped_fbm(h, w, seed, octaves=3, scale=max(22.0, h / 5.0), warp=8)
    vert = _warped_fbm(h, w, seed + 3, octaves=3, scale=max(26.0, w / 4.0), warp=8)
    folds = np.clip((horiz - 0.62) * 1.6, 0, 1) * 0.65 + np.clip((vert - 0.68) * 1.4, 0, 1) * 0.35
    return gaussian_filter(folds.astype(np.float32), sigma=2.2)


def _torn_edges(h: int, w: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    jag = _warped_fbm(h, w, seed, octaves=4, scale=22, warp=6)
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


def _parchment_body(
    w: int, h: int, seed: int, name: str, aged: bool, *, physical_edges: bool = True
) -> Surface:
    """Generate leather; only a view of physical edges receives edge aging."""
    leather = _warped_fbm(h, w, seed, octaves=6, scale=28, warp=10)
    fine = _warped_fbm(h, w, seed + 1, octaves=4, scale=7, warp=3)
    mottling = _warped_fbm(h, w, seed + 4, octaves=3, scale=72, warp=14)
    follicles = _follicle_field(h, w, seed + 2)
    folds = _soft_folds(h, w, seed + 9)
    torn = _torn_edges(h, w, seed + 18) if aged and physical_edges else np.zeros((h, w), dtype=np.float32)
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    xx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    edge = (
        np.clip(np.minimum(np.minimum(yy, 1 - yy), np.minimum(xx, 1 - xx)) / 0.11, 0, 1)
        if physical_edges
        else np.ones((h, w), dtype=np.float32)
    )
    # Keep the heightfield smooth so raking light shows leather, not speckles.
    height = gaussian_filter(0.018 * leather - 0.022 * folds - 0.020 * torn, sigma=4.6)
    base = (0.74, 0.61, 0.40) if aged else (0.82, 0.74, 0.58)
    albedo = _rgb(h, w, base)
    albedo *= (0.89 + 0.14 * leather)[..., None]
    albedo *= (0.95 + 0.07 * fine)[..., None]
    albedo[..., 0] *= 0.95 + 0.07 * mottling
    albedo[..., 1] *= 0.94 + 0.06 * mottling
    # Warm amber / ochre / dark-brown edge darkening.
    albedo[..., 0] *= 0.84 + 0.16 * edge
    albedo[..., 1] *= 0.76 + 0.24 * edge
    albedo[..., 2] *= 0.62 + 0.38 * edge
    albedo *= (1.0 - 0.018 * follicles)[..., None]
    albedo *= (1.0 - 0.09 * folds)[..., None]
    albedo *= (1.0 - 0.30 * torn)[..., None]
    return Surface(name, np.clip(albedo, 0, 1), height.astype(np.float32), 0.56 + 0.18 * leather, "paper")


def _parchment(w: int, h: int, seed: int) -> Surface:
    return _parchment_body(w, h, seed, "parchment", aged=True)


def qumran_ruling_lines(h: int) -> list[int]:
    """Dry-point blind-ruled sirtut groove y-positions for a Qumran scroll plate."""
    spacing = max(18, h // 12)
    return list(range(spacing, max(spacing + 1, h - 10), spacing))


def _apply_blind_ruling(surf: Surface, seed: int) -> None:
    """Score subtle dry-point blind-ruled grooves (bone stylus, no ink)."""
    h, w = surf.height.shape
    lines = qumran_ruling_lines(h)
    rng = np.random.default_rng(seed + 71)
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)
    # Fade grooves gently near torn/aged left & right margins.
    margin_fade = np.clip(np.minimum(xx, 1.0 - xx) / 0.07, 0.0, 1.0)
    skin_grain = 0.72 + 0.28 * gaussian_filter(rng.random(w).astype(np.float32), sigma=6.0)
    profile = margin_fade * skin_grain
    for y in lines:
        if y < 2 or y + 2 >= h:
            continue
        # Upper edge: very soft shadow inside the scored groove (~alpha 16/255).
        surf.albedo[y, :, :] *= (1.0 - 0.055 * profile)[:, None]
        # Lower edge: faint pale highlight catching raking light (~alpha 12/255).
        hi = (0.042 * profile)[:, None]
        surf.albedo[y + 1, :, :] += hi * (1.0 - surf.albedo[y + 1, :, :])
        # Subtle physical indentation in the heightfield (smooth, never ink-black).
        surf.height[y, :] -= 0.0014 * profile
        surf.height[y + 1, :] += 0.0005 * profile


def _qumran_scroll(w: int, h: int, seed: int, *, crop: bool = False) -> Surface:
    name = "qumran-scroll-crop" if crop else "qumran-scroll"
    surf = _parchment_body(w, h, seed, name, aged=True, physical_edges=not crop)
    _apply_blind_ruling(surf, seed)
    # Warm ochre-tan cave staining.
    surf.albedo[..., 0] = np.clip(surf.albedo[..., 0] * 1.04, 0, 1)
    surf.albedo[..., 2] = np.clip(surf.albedo[..., 2] * 0.92, 0, 1)
    return surf


def _qumran_scroll_crop(w: int, h: int, seed: int) -> Surface:
    """An interior view, where the image boundary is not a physical scroll edge."""
    return _qumran_scroll(w, h, seed, crop=True)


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
    height = 0.22 * grain + 0.08 * rings
    albedo = _rgb(h, w, (0.58, 0.42, 0.26))
    albedo *= (0.86 + 0.20 * grain)[..., None]
    albedo[..., 0] *= 0.92 + 0.12 * rings
    return Surface("wood", np.clip(albedo, 0, 1), height.astype(np.float32), 0.5 + 0.2 * grain, "wood")


def _bone(w: int, h: int, seed: int) -> Surface:
    """Pale oracle-bone / scapula: ivory body, faint vascular grain, readable carving."""
    grain = fbm(h, w, seed, octaves=6, scale=18)
    vessels = gaussian_filter(fbm(h, w, seed + 4, octaves=3, scale=26), sigma=1.4)
    pits = fbm(h, w, seed + 7, octaves=3, scale=9)
    height = gaussian_filter(0.10 * grain + 0.04 * vessels, sigma=1.6)
    albedo = _rgb(h, w, (0.86, 0.80, 0.66))
    albedo *= (0.92 + 0.10 * grain)[..., None]
    albedo *= (1.0 - 0.06 * vessels)[..., None]
    albedo[..., 2] *= 0.96 + 0.04 * pits
    return Surface("bone", np.clip(albedo, 0, 1), height.astype(np.float32), 0.48 + 0.16 * grain, "stone")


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
