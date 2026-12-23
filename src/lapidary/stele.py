"""Rosetta-style multilingual stele layout."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from lapidary.glyphs import embolden_mask, raster_lines
from lapidary.inscribe import render_inscribed
from lapidary.materials import make_surface
from lapidary.noise import fbm


def render_stele(
    width: int = 720,
    height: int = 1080,
    seed: int = 19,
    light_azimuth: float = 138.0,
    surface_name: str = "granodiorite",
    light_elevation: float = 18.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack hieroglyphs, Greek, and a Latin gloss on one weathered stele."""
    surface = make_surface(surface_name, width, height, seed=seed)
    mask = np.zeros((height, width), dtype=np.float32)
    bands = [
        (0.06, 0.34, "𓋹𓍑𓋴", "egyptian"),
        (0.40, 0.62, "ΒΑΣΙΛΕΥΣ ΠΤΟΛΕΜΑΙΟΣ", "serif"),
        (0.68, 0.94, "REX PTOLEMAEVS\nA KING, A GOD", "serif"),
    ]
    for y0f, y1f, text, font_key in bands:
        y0 = int(height * y0f)
        y1 = int(height * y1f)
        band_h = max(8, y1 - y0)
        glyph = raster_lines(text, width, band_h, font_key, margin=0.08)
        piece = glyph.mask
        if font_key == "egyptian":
            piece = embolden_mask(piece, radius=1)
        mask[y0:y1, :] = np.maximum(mask[y0:y1, :], piece[:band_h, :width])

    # Register lines between the three scripts, as on a ruled royal stele.
    for yf in (0.37, 0.65):
        y = int(height * yf)
        mask[y : y + max(2, height // 280), int(width * 0.12) : int(width * 0.88)] = 0.85

    rgb, height_field = render_inscribed(
        surface,
        mask,
        "carve",
        light_azimuth_deg=light_azimuth,
        light_elevation_deg=light_elevation,
    )
    rgb, height_field = _fracture_edges(rgb, height_field, seed)
    return rgb.astype(np.float32), height_field.astype(np.float32), mask


def _fracture_edges(rgb: np.ndarray, height: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    h, w = height.shape
    yy, xx = np.mgrid[0:h, 0:w]
    edge = fbm(h, w, seed + 40, octaves=5, scale=22)
    chip_noise = fbm(h, w, seed + 41, octaves=4, scale=14)
    # Irregular broken margin: deeper bites at the corners, shallower along the sides.
    corner = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)).astype(np.float32)
    margin = 12 + 34 * edge + 20 * chip_noise
    dist = corner
    chip = np.clip((margin - dist) / 16.0, 0, 1)
    chip = gaussian_filter(chip, sigma=1.0)
    # Chipped rim: darker broken stone, with a narrow lighter fracture lip.
    broken = np.array([0.28, 0.27, 0.26], dtype=np.float32)
    lip = np.clip(chip * (1.0 - chip) * 3.2, 0, 1)
    rgb = rgb * (1.0 - 0.55 * chip)[..., None] + broken * (0.55 * chip)[..., None]
    rgb = np.clip(rgb + 0.10 * lip[..., None], 0, 1)
    height = height - 0.18 * chip
    # Missing corner bites reveal a dark museum surround.
    bite = np.clip((margin * 0.62 - dist) / 12.0, 0, 1)
    bite = gaussian_filter(bite, sigma=0.85)
    surround = np.array([0.08, 0.075, 0.07], dtype=np.float32)
    rgb = rgb * (1.0 - bite)[..., None] + surround * bite[..., None]
    height = height - 0.22 * bite
    return np.clip(rgb, 0, 1), height
