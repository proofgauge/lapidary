"""Turn glyph masks into carved, impressed, stamped, or inked surfaces."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter

from lapidary.lighting import shade
from lapidary.materials import Surface, paper_fiber


def _soft(mask: np.ndarray) -> np.ndarray:
    return np.clip(mask.astype(np.float32), 0, 1)


def vcut_height(mask: np.ndarray, depth: float = 0.145, groove: float = 5.2) -> np.ndarray:
    solid = mask > 0.35
    dist = distance_transform_edt(solid)
    # V profile: deepest along the stroke centreline.
    profile = np.clip(dist / max(groove, 1.0), 0, 1)
    # Keep a sharp outer lip.
    lip = np.clip(mask, 0, 1)
    carved = -depth * (0.35 + 0.65 * profile) * lip
    return carved.astype(np.float32)


def clay_impression(mask: np.ndarray, depth: float = 0.10, rim: float = 0.04) -> np.ndarray:
    solid = mask > 0.32
    dist = distance_transform_edt(solid)
    bowl = np.clip(dist / 5.5, 0, 1)
    depression = -depth * (0.45 + 0.55 * bowl) * np.clip(mask, 0, 1)
    dilated = binary_dilation(solid, iterations=2)
    lip = dilated & ~solid
    raised = rim * gaussian_filter(lip.astype(np.float32), sigma=0.8)
    return (depression + raised).astype(np.float32)


def stamp_impression(mask: np.ndarray, depth: float = 0.125) -> np.ndarray:
    solid = mask > 0.30
    dist = distance_transform_edt(solid)
    floor = np.clip(dist / 4.0, 0, 1)
    depression = -depth * floor * np.clip(mask * 1.35, 0, 1)
    rim = binary_dilation(solid, iterations=1) & ~solid
    raised = 0.02 * gaussian_filter(rim.astype(np.float32), sigma=0.7)
    return (depression + raised).astype(np.float32)


def apply_relief(
    surface: Surface,
    mask: np.ndarray,
    technique: str,
) -> tuple[np.ndarray, np.ndarray]:
    mask = _soft(mask)
    if technique == "carve":
        delta = vcut_height(mask)
        # Displacement: stone grain modulates groove depth.
        grain = surface.height - gaussian_filter(surface.height, sigma=4.0)
        delta = delta * (1.0 + 0.35 * grain)
    elif technique == "impress":
        delta = clay_impression(mask)
    elif technique == "stamp":
        delta = stamp_impression(mask)
    else:
        delta = np.zeros_like(mask)
    height = surface.height + delta
    albedo = surface.albedo.copy()
    if technique in {"carve", "impress", "stamp"}:
        recess = np.clip(-delta / 0.08, 0, 1)
        # Darken the cut or pressed floor; clay stays warm.
        if surface.kind == "clay":
            albedo[..., 0] *= 1.0 - 0.28 * recess
            albedo[..., 1] *= 1.0 - 0.40 * recess
            albedo[..., 2] *= 1.0 - 0.48 * recess
            # Subsurface warmth on the raised lip.
            lip = np.clip(delta / 0.03, 0, 1)
            albedo[..., 0] = np.clip(albedo[..., 0] + 0.08 * lip, 0, 1)
            albedo[..., 1] = np.clip(albedo[..., 1] + 0.03 * lip, 0, 1)
        else:
            albedo *= (1.0 - 0.62 * recess)[..., None]
            # Fresh cut faces catch a slightly cooler, lighter tone.
            wall = np.clip(np.abs(np.gradient(delta)[0]) + np.abs(np.gradient(delta)[1]), 0, 1)
            albedo = np.clip(albedo + 0.08 * wall[..., None], 0, 1)
    return albedo.astype(np.float32), height.astype(np.float32)


def apply_ink(surface: Surface, mask: np.ndarray, color: tuple[float, float, float] = (0.12, 0.08, 0.05)) -> np.ndarray:
    fiber = paper_fiber(surface)
    bleed = gaussian_filter(mask, sigma=0.85)
    # Variable nib pressure and absorption into fibres.
    pressure = 0.72 + 0.28 * gaussian_filter(mask, sigma=1.6)
    absorb = np.clip(bleed * pressure * (0.70 + 0.30 * fiber), 0, 1)
    ink = np.zeros_like(surface.albedo)
    ink[..., 0] = color[0]
    ink[..., 1] = color[1]
    ink[..., 2] = color[2]
    # Multiply so the mark sits inside the sheet, not on top of it.
    paper = surface.albedo
    stained = paper * (1.0 - 0.90 * absorb[..., None]) + ink * (0.10 * absorb[..., None])
    stained *= (0.92 + 0.08 * fiber)[..., None]
    return np.clip(stained, 0, 1).astype(np.float32)


def render_inscribed(
    surface: Surface,
    mask: np.ndarray,
    technique: str,
    light_azimuth_deg: float,
    light_elevation_deg: float = 26.0,
) -> tuple[np.ndarray, np.ndarray]:
    if technique == "ink":
        albedo = apply_ink(surface, mask)
        height = surface.height - 0.012 * gaussian_filter(mask, sigma=0.7)
        rgb = shade(
            albedo,
            height,
            light_azimuth_deg=light_azimuth_deg,
            light_elevation_deg=max(light_elevation_deg, 40.0),
            ambient=0.46,
            specular=0.04,
            normal_strength=4.0,
        )
        # Re-multiply a little fibre so lighting does not flatten the ink.
        fiber = paper_fiber(surface)
        rgb *= (0.94 + 0.06 * fiber)[..., None]
        return np.clip(rgb, 0, 1), height
    albedo, height = apply_relief(surface, mask, technique)
    rgb = shade(
        albedo,
        height,
        light_azimuth_deg=light_azimuth_deg,
        light_elevation_deg=light_elevation_deg,
        ambient=0.28 if surface.kind != "clay" else 0.38,
        specular=0.10 if surface.kind == "stone" else 0.05,
        normal_strength=18.0 if technique == "carve" else 14.0,
    )
    return rgb, height
