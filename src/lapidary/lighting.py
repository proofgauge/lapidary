"""Heightfield normals, cavity occlusion, and raking-light shadows."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def height_normals(height: np.ndarray, strength: float = 8.0) -> np.ndarray:
    dy, dx = np.gradient(height.astype(np.float32))
    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(height, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    normals = np.stack((nx / norm, ny / norm, nz / norm), axis=-1)
    return normals.astype(np.float32)


def cavity_ao(height: np.ndarray, radius: float = 3.0) -> np.ndarray:
    blur = gaussian_filter(height, sigma=radius)
    cavity = np.clip(blur - height, 0, None)
    peak = max(float(np.percentile(cavity, 99.5)), 0.04)
    ao = 1.0 - 0.72 * np.clip(cavity / peak, 0, 1)
    return ao.astype(np.float32)


def raking_shadow(
    height: np.ndarray,
    light_xy: tuple[float, float],
    steps: int = 18,
    step_px: float = 1.15,
) -> np.ndarray:
    """Horizon-style shadow: march toward the light and test occlusion."""
    lx, ly = light_xy
    length = float(np.hypot(lx, ly)) or 1.0
    lx, ly = lx / length, ly / length
    h, w = height.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shadow = np.ones((h, w), dtype=np.float32)
    # Light direction points toward the source; samples walk that way.
    for i in range(1, steps + 1):
        sx = xx + lx * step_px * i
        sy = yy + ly * step_px * i
        sampled = map_coordinates(height, [sy, sx], order=1, mode="nearest")
        # A higher neighbour toward the light casts shade into the groove.
        rise = sampled - height - 0.012 * i
        occluded = rise > 0
        atten = np.clip(1.0 - rise * (2.4 / i), 0.18, 1.0)
        shadow = np.where(occluded, np.minimum(shadow, atten), shadow)
    return gaussian_filter(shadow, sigma=0.6).astype(np.float32)


def shade(
    albedo: np.ndarray,
    height: np.ndarray,
    light_azimuth_deg: float = 135.0,
    light_elevation_deg: float = 28.0,
    ambient: float = 0.28,
    specular: float = 0.12,
    normal_strength: float = 10.0,
) -> np.ndarray:
    az = np.deg2rad(light_azimuth_deg)
    el = np.deg2rad(light_elevation_deg)
    lx = float(np.cos(el) * np.cos(az))
    ly = float(np.cos(el) * np.sin(az))
    lz = float(np.sin(el))
    normals = height_normals(height, strength=normal_strength)
    ndotl = np.clip(normals[..., 0] * lx + normals[..., 1] * ly + normals[..., 2] * lz, 0, 1)
    shadow = raking_shadow(height, (lx, ly))
    ao = cavity_ao(height)
    # Blinn-style highlight from the same normal field.
    half = np.array([lx, ly, lz + 1.0], dtype=np.float32)
    half /= np.linalg.norm(half)
    ndoth = np.clip(
        normals[..., 0] * half[0] + normals[..., 1] * half[1] + normals[..., 2] * half[2],
        0,
        1,
    )
    spec = (ndoth**28) * specular * shadow
    lit = ambient + (1.0 - ambient) * ndotl * shadow
    rgb = albedo * (lit * ao)[..., None] + spec[..., None]
    # Mild exposure lift; keep local shadow contrast from the heightfield.
    rgb = np.clip(rgb * 1.28, 0, 1)
    return rgb.astype(np.float32)
