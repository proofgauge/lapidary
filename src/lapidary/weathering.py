"""Polychromy settled in carved grooves, and physical stone weathering."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from lapidary.noise import cracks, fbm, normalize

PIGMENTS = {
    "none": None,
    "cinnabar": np.array([0.72, 0.12, 0.08], dtype=np.float32),
    "egyptian-blue": np.array([0.12, 0.28, 0.62], dtype=np.float32),
    "gold-leaf": np.array([0.92, 0.74, 0.22], dtype=np.float32),
    "ochre": np.array([0.70, 0.46, 0.16], dtype=np.float32),
}


def apply_pigment(
    rgb: np.ndarray,
    height: np.ndarray,
    mask: np.ndarray,
    pigment: str = "none",
    wear: float = 0.35,
    seed: int = 11,
) -> np.ndarray:
    """Settle pigment in the deepest grooves and wear it off the raised stone."""
    if pigment not in PIGMENTS:
        raise ValueError(f"Unknown pigment {pigment!r}")
    color = PIGMENTS[pigment]
    if color is None:
        return rgb
    wear = float(np.clip(wear, 0.0, 1.0))
    baseline = gaussian_filter(height, sigma=6.0)
    depth = np.clip((baseline - height) / 0.06, 0, 1)
    groove = np.clip(mask, 0, 1) * depth
    # Raised lips lose pigment first; deep floors keep it.
    retained = groove * (1.0 - wear * (1.0 - depth))
    flake = fbm(height.shape[0], height.shape[1], seed + 41, octaves=4, scale=14)
    retained *= 0.55 + 0.45 * flake
    retained = gaussian_filter(np.clip(retained, 0, 1), sigma=0.45)
    out = rgb.copy()
    if pigment == "gold-leaf":
        metal = color * (0.75 + 0.35 * flake)[..., None]
        out = out * (1.0 - 0.88 * retained)[..., None] + metal * (0.88 * retained)[..., None]
    else:
        out = out * (1.0 - 0.82 * retained)[..., None] + color * (0.82 * retained)[..., None]
    return np.clip(out, 0, 1).astype(np.float32)


def apply_weathering(
    rgb: np.ndarray,
    height: np.ndarray,
    cracks_amt: float = 0.0,
    chips_amt: float = 0.0,
    lichen_amt: float = 0.0,
    streaks_amt: float = 0.0,
    seed: int = 11,
) -> tuple[np.ndarray, np.ndarray]:
    """Add cracks, chipped edges, lichen, and vertical rain streaks."""
    rgb = rgb.copy()
    height = height.copy()
    h, w = height.shape
    cracks_amt = float(np.clip(cracks_amt, 0, 1))
    chips_amt = float(np.clip(chips_amt, 0, 1))
    lichen_amt = float(np.clip(lichen_amt, 0, 1))
    streaks_amt = float(np.clip(streaks_amt, 0, 1))

    if cracks_amt > 0:
        field = cracks(h, w, seed + 3, count=max(2, int(3 + 8 * cracks_amt)))
        rgb *= (1.0 - 0.62 * cracks_amt * field)[..., None]
        height -= 0.07 * cracks_amt * field

    if chips_amt > 0:
        yy, xx = np.mgrid[0:h, 0:w]
        edge = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)).astype(np.float32)
        rim = np.clip(1.0 - edge / max(8.0, min(h, w) * 0.08), 0, 1)
        chip_noise = fbm(h, w, seed + 9, octaves=4, scale=16)
        chip = rim * np.clip((chip_noise - (0.62 - 0.25 * chips_amt)) * 3.0, 0, 1)
        chip = gaussian_filter(chip, sigma=0.7)
        broken = np.array([0.30, 0.28, 0.26], dtype=np.float32)
        rgb = rgb * (1.0 - 0.88 * chips_amt * chip)[..., None] + broken * (0.88 * chips_amt * chip)[..., None]
        height -= 0.16 * chips_amt * chip

    if lichen_amt > 0:
        colonies = fbm(h, w, seed + 15, octaves=5, scale=28)
        patches = np.clip((colonies - (0.62 - 0.2 * lichen_amt)) * 3.2, 0, 1)
        patches = gaussian_filter(patches, sigma=1.1)
        lichen = np.array([0.42, 0.48, 0.28], dtype=np.float32)
        rgb = rgb * (1.0 - 0.7 * lichen_amt * patches)[..., None] + lichen * (0.7 * lichen_amt * patches)[..., None]
        height += 0.015 * lichen_amt * patches

    if streaks_amt > 0:
        cols = fbm(h, w, seed + 21, octaves=3, scale=40)
        # Stretch noise vertically so runoff reads as rain streaks.
        streak = np.repeat(cols[:1, :], h, axis=0)
        streak = 0.55 * streak + 0.45 * gaussian_filter(cols, sigma=(8.0, 0.6))
        streak = normalize(streak)
        streak = np.clip((streak - 0.45) * 2.0, 0, 1) * streaks_amt
        mineral = np.array([0.55, 0.50, 0.42], dtype=np.float32)
        rgb = rgb * (1.0 - 0.35 * streak)[..., None] + mineral * (0.22 * streak)[..., None]
        height -= 0.01 * streak

    return np.clip(rgb, 0, 1).astype(np.float32), height.astype(np.float32)
